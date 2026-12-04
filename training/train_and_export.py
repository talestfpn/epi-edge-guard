"""Colab/Kaggle training, validation, and ONNX export CLI for EPI Edge Guard."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

# Allow executing `python training/train_and_export.py` from any working directory.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from export_utils import export_model_variants  # noqa: E402
from ppe_config import (  # noqa: E402
    CONSTRUCTION_PPE_CLASSES,
    MEDIUM_PPE_CLASSES,
    MODEL_SPECS,
    PER_CLASS_AP_COLUMNS,
    SMALL_PPE_CLASSES,
    TRAINING_PROFILES,
    TRAINING_SUMMARY_COLUMNS,
    build_onnx_filename,
    recommend_gpu_profile,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _to_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN check
        return None
    return f


def _to_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        converted = value.tolist()
        return converted if isinstance(converted, list) else [converted]
    return list(value)


def extract_per_class_metrics(
    val_results: Any,
    class_names: tuple[str, ...] = CONSTRUCTION_PPE_CLASSES,
) -> dict[str, Any]:
    """
    Extracts global box metrics, per-class AP50 / AP50-95, and medium vs. small PPE
    aggregate averages from an Ultralytics validation result object.
    """
    box = getattr(val_results, "box", None)
    map50 = _to_float_or_none(getattr(box, "map50", None))
    map50_95 = _to_float_or_none(getattr(box, "map", None))
    precision = _to_float_or_none(getattr(box, "mp", None))
    recall = _to_float_or_none(getattr(box, "mr", None))

    ap_indices = _to_list(getattr(box, "ap_class_index", None))
    ap50_arr = _to_list(getattr(box, "ap50", None))
    maps_arr = _to_list(getattr(box, "maps", None))

    per_class: dict[str, dict[str, Any]] = {}
    for pos, raw_cid in enumerate(ap_indices):
        cid = int(raw_cid)
        if cid < 0 or cid >= len(class_names):
            continue
        cname = class_names[cid]
        c_ap50 = _to_float_or_none(ap50_arr[pos]) if pos < len(ap50_arr) else None
        # Ultralytics `box.maps` may be indexed by class_id or position depending on version.
        c_ap50_95 = None
        if len(maps_arr) == len(class_names):
            c_ap50_95 = _to_float_or_none(maps_arr[cid])
        elif pos < len(maps_arr):
            c_ap50_95 = _to_float_or_none(maps_arr[pos])

        per_class[cname] = {
            "class_id": cid,
            "class_name": cname,
            "ap50": c_ap50,
            "ap50_95": c_ap50_95,
        }

    def _mean_group(group: tuple[str, ...]) -> float | None:
        vals = [
            per_class[name]["ap50"]
            for name in group
            if name in per_class and per_class[name]["ap50"] is not None
        ]
        if not vals:
            return None
        return sum(vals) / len(vals)

    return {
        "map50": map50,
        "map50_95": map50_95,
        "precision": precision,
        "recall": recall,
        "medium_ppe_ap50": _mean_group(MEDIUM_PPE_CLASSES),
        "small_ppe_ap50": _mean_group(SMALL_PPE_CLASSES),
        "per_class": per_class,
    }


def _collect_images_under(directory: Path) -> list[Path]:
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def locate_val_images_from_dataset(data_arg: str) -> list[Path]:
    """
    Discovers validation images from a dataset YAML path or Ultralytics dataset name
    (e.g., `construction-ppe.yaml`) to calibrate static INT8 QDQ quantization.
    """
    candidates: list[Path] = []
    data_path = Path(data_arg)
    if data_path.exists() and data_path.is_file():
        candidates.append(data_path)
    else:
        try:
            import ultralytics  # type: ignore

            cfg_yaml = (
                Path(ultralytics.__file__).resolve().parent
                / "cfg"
                / "datasets"
                / data_arg
            )
            if cfg_yaml.exists():
                candidates.append(cfg_yaml)
        except Exception:
            pass

    for yaml_path in candidates:
        try:
            content = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(content, dict):
            continue

        root_val = content.get("path")
        val_rel = content.get("val", "images/val")
        search_roots: list[Path] = []

        if root_val:
            root_path = Path(str(root_val))
            if root_path.is_absolute():
                search_roots.append(root_path)
            else:
                search_roots.append(yaml_path.parent / root_path)
                try:
                    from ultralytics.utils import SETTINGS  # type: ignore

                    datasets_dir = Path(str(SETTINGS.get("datasets_dir", "datasets")))
                    search_roots.append(datasets_dir / root_path)
                except Exception:
                    search_roots.append(Path("datasets") / root_path)
        else:
            search_roots.append(yaml_path.parent)

        val_rel_items = val_rel if isinstance(val_rel, list) else [val_rel]
        for base in search_roots:
            for item in val_rel_items:
                found = _collect_images_under(base / str(item))
                if found:
                    return found

    # Common Ultralytics fallback locations
    stem = Path(data_arg).stem
    for fallback in (
        Path("datasets") / stem / "images" / "val",
        Path("/content/datasets") / stem / "images" / "val",
    ):
        found = _collect_images_under(fallback)
        if found:
            return found

    return []


def resolve_runtime_hardware(
    batch_arg: str,
    workers_arg: str,
    cache_arg: str,
    imgsz: int,
) -> dict[str, Any]:
    """Inspects CUDA GPU availability and resolves batch/workers/cache settings."""
    import torch  # type: ignore

    has_cuda = bool(torch.cuda.is_available())
    gpu_name: str | None = None
    vram_gb: float | None = None

    if has_cuda:
        props = torch.cuda.get_device_properties(0)
        gpu_name = str(props.name)
        vram_gb = float(props.total_memory) / (1024.0 ** 3)

    rec = recommend_gpu_profile(gpu_name, vram_gb, imgsz)
    batch = rec["batch"] if batch_arg == "auto" else int(batch_arg)
    workers = rec["workers"] if workers_arg == "auto" else int(workers_arg)

    if cache_arg == "auto":
        cache: Any = rec["cache"]
    elif cache_arg.lower() in {"false", "none", "0"}:
        cache = False
    elif cache_arg.lower() in {"true", "ram"}:
        cache = "ram"
    else:
        cache = cache_arg

    return {
        "has_cuda": has_cuda,
        "device": 0 if has_cuda else "cpu",
        "gpu_name": rec["gpu_name"],
        "vram_gb": vram_gb,
        "gpu_tier": rec["tier"],
        "batch": batch,
        "workers": workers,
        "cache": cache,
    }


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})


def _append_per_class_rows(
    dest_rows: list[dict[str, Any]],
    metrics: dict[str, Any],
    meta: dict[str, Any],
) -> None:
    per_class = metrics.get("per_class", {})
    for cid, cname in enumerate(CONSTRUCTION_PPE_CLASSES):
        entry = per_class.get(cname, {})
        dest_rows.append(
            {
                "model_key": meta["model_key"],
                "profile": meta["profile"],
                "imgsz": meta["imgsz"],
                "precision": meta["precision"],
                "eval_source": meta["eval_source"],
                "dataset": meta["dataset"],
                "class_id": cid,
                "class_name": cname,
                "ap50": _fmt(entry.get("ap50")),
                "ap50_95": _fmt(entry.get("ap50_95")),
            }
        )


def _fmt(val: float | None, digits: int = 5) -> str:
    if val is None:
        return ""
    return f"{val:.{digits}f}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train YOLOv8n/YOLOv10n/YOLO11n on Construction-PPE in Colab/Kaggle "
            "and export ONNX FP32/FP16/INT8 artifacts for EPI Edge Guard."
        )
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolov8n", "yolov10n", "yolo11n"],
        choices=list(MODEL_SPECS.keys()),
        help="Model architectures to train and export.",
    )
    parser.add_argument(
        "--imgsz",
        nargs="+",
        type=int,
        default=[640],
        help="Square input resolutions (e.g., 640 416).",
    )
    parser.add_argument(
        "--precisions",
        nargs="+",
        default=["fp32", "fp16", "int8"],
        choices=["fp32", "fp16", "int8"],
        help="ONNX export precisions.",
    )
    parser.add_argument(
        "--data",
        default="construction-ppe.yaml",
        help="Dataset YAML name or path.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", default="auto", help="Batch size or 'auto'.")
    parser.add_argument("--workers", default="auto", help="Worker count or 'auto'.")
    parser.add_argument(
        "--cache",
        default="auto",
        help="Ultralytics cache ('auto', 'ram', 'disk', or 'false').",
    )
    parser.add_argument(
        "--profile",
        default="standard",
        choices=list(TRAINING_PROFILES.keys()),
        help="Augmentation/training profile ('standard' or 'tropical').",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--max-calib-images", type=int, default=120)
    parser.add_argument("--output-dir", default="runs_epi_edge_guard")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--eval-onnx",
        action="store_true",
        help="Evaluate each exported .onnx variant on the validation split.",
    )
    parser.add_argument(
        "--cross-data",
        default=None,
        help="Optional secondary dataset YAML for RQ3 cross-dataset domain-shift eval.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from ultralytics import YOLO  # type: ignore

    out_root = Path(args.output_dir).resolve()
    onnx_dir = out_root / "onnx"
    reports_dir = out_root / "reports"
    train_projects_dir = out_root / "checkpoints"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    train_projects_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = reports_dir / "training_benchmark_summary.csv"
    per_class_csv = reports_dir / "per_class_ap50.csv"
    cross_csv = reports_dir / "cross_dataset_summary.csv"
    manifest_json = reports_dir / "run_manifest.json"

    summary_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    cross_rows: list[dict[str, Any]] = []
    export_records: list[dict[str, Any]] = []

    profile_kwargs = dict(TRAINING_PROFILES[args.profile])
    calib_images: list[Path] | None = None

    for imgsz in args.imgsz:
        hw = resolve_runtime_hardware(args.batch, args.workers, args.cache, imgsz)
        print(
            f"[Hardware] GPU={hw['gpu_name']} (tier={hw['gpu_tier']}), "
            f"imgsz={imgsz}, batch={hw['batch']}, workers={hw['workers']}, cache={hw['cache']}"
        )

        for model_key in args.models:
            spec = MODEL_SPECS[model_key]
            run_name = f"{model_key}_{args.profile}_{imgsz}"
            run_dir = train_projects_dir / run_name
            best_pt = run_dir / "weights" / "best.pt"

            expected_onnx = [
                onnx_dir / build_onnx_filename(model_key, imgsz, p, args.profile)
                for p in args.precisions
            ]

            train_time_sec = 0.0
            if args.skip_existing and best_pt.exists():
                print(f"[Skip Train] Reusing existing checkpoint: {best_pt}")
            else:
                print(f"\n=== Training {model_key} ({args.profile}, imgsz={imgsz}) ===")
                t0 = time.perf_counter()
                model = YOLO(spec["weights"])
                model.train(
                    data=args.data,
                    epochs=args.epochs,
                    patience=args.patience,
                    imgsz=imgsz,
                    batch=hw["batch"],
                    workers=hw["workers"],
                    cache=hw["cache"],
                    seed=args.seed,
                    device=hw["device"],
                    project=str(train_projects_dir),
                    name=run_name,
                    exist_ok=True,
                    **profile_kwargs,
                )
                train_time_sec = time.perf_counter() - t0

            if not best_pt.exists():
                raise FileNotFoundError(f"Expected trained checkpoint not found: {best_pt}")

            # Validate PyTorch best.pt on val split
            pt_val = YOLO(str(best_pt)).val(
                data=args.data,
                split="val",
                imgsz=imgsz,
                batch=hw["batch"],
                device=hw["device"],
                verbose=False,
            )
            pt_metrics = extract_per_class_metrics(pt_val)
            pt_size_mb = best_pt.stat().st_size / (1024.0 * 1024.0)

            summary_rows.append(
                {
                    "model_key": model_key,
                    "architecture": spec["architecture"],
                    "profile": args.profile,
                    "imgsz": imgsz,
                    "precision": "pt_amp" if profile_kwargs.get("amp") else "pt_fp32",
                    "eval_source": "pytorch_val",
                    "dataset": args.data,
                    "epochs": args.epochs,
                    "batch": hw["batch"],
                    "gpu_name": hw["gpu_name"],
                    "gpu_tier": hw["gpu_tier"],
                    "train_time_sec": f"{train_time_sec:.2f}",
                    "weights_size_mb": f"{pt_size_mb:.3f}",
                    "map50": _fmt(pt_metrics["map50"]),
                    "map50_95": _fmt(pt_metrics["map50_95"]),
                    "precision_metric": _fmt(pt_metrics["precision"]),
                    "recall_metric": _fmt(pt_metrics["recall"]),
                    "medium_ppe_ap50": _fmt(pt_metrics["medium_ppe_ap50"]),
                    "small_ppe_ap50": _fmt(pt_metrics["small_ppe_ap50"]),
                    "onnx_filename": "",
                    "status": "ok",
                    "notes": "",
                }
            )
            _append_per_class_rows(
                per_class_rows,
                pt_metrics,
                {
                    "model_key": model_key,
                    "profile": args.profile,
                    "imgsz": imgsz,
                    "precision": "pt",
                    "eval_source": "pytorch_val",
                    "dataset": args.data,
                },
            )

            # Locate calibration images after dataset download
            if calib_images is None:
                calib_images = locate_val_images_from_dataset(args.data)
                print(f"[Calibration] Found {len(calib_images)} validation images.")

            if args.skip_existing and all(p.exists() for p in expected_onnx):
                print(f"[Skip Export] All ONNX variants already exist for {run_name}.")
            else:
                exported = export_model_variants(
                    best_pt_path=best_pt,
                    output_dir=onnx_dir,
                    model_key=model_key,
                    imgsz=imgsz,
                    precisions=args.precisions,
                    calibration_image_paths=calib_images,
                    opset=args.opset,
                    profile=args.profile,
                    max_calib_images=args.max_calib_images,
                    has_cuda=hw["has_cuda"],
                )
                export_records.extend(exported)

                for exp in exported:
                    onnx_path = exp.get("onnx_path")
                    size_mb = float(exp.get("file_size_bytes", 0)) / (1024.0 * 1024.0)
                    row = {
                        "model_key": model_key,
                        "architecture": spec["architecture"],
                        "profile": args.profile,
                        "imgsz": imgsz,
                        "precision": exp["precision"],
                        "eval_source": "onnx_val" if args.eval_onnx else "onnx_exported",
                        "dataset": args.data,
                        "epochs": args.epochs,
                        "batch": hw["batch"],
                        "gpu_name": hw["gpu_name"],
                        "gpu_tier": hw["gpu_tier"],
                        "train_time_sec": "",
                        "weights_size_mb": f"{size_mb:.3f}",
                        "map50": "",
                        "map50_95": "",
                        "precision_metric": "",
                        "recall_metric": "",
                        "medium_ppe_ap50": "",
                        "small_ppe_ap50": "",
                        "onnx_filename": exp["onnx_filename"],
                        "status": exp["status"],
                        "notes": exp.get("error") or "",
                    }

                    if args.eval_onnx and exp["status"] == "exported" and onnx_path:
                        try:
                            eval_device = (
                                "cpu" if exp["precision"] == "int8" else hw["device"]
                            )
                            onnx_val = YOLO(onnx_path, task="detect").val(
                                data=args.data,
                                split="val",
                                imgsz=imgsz,
                                batch=1,
                                half=(exp["precision"] == "fp16"),
                                device=eval_device,
                                verbose=False,
                            )
                            om = extract_per_class_metrics(onnx_val)
                            row["map50"] = _fmt(om["map50"])
                            row["map50_95"] = _fmt(om["map50_95"])
                            row["precision_metric"] = _fmt(om["precision"])
                            row["recall_metric"] = _fmt(om["recall"])
                            row["medium_ppe_ap50"] = _fmt(om["medium_ppe_ap50"])
                            row["small_ppe_ap50"] = _fmt(om["small_ppe_ap50"])
                            _append_per_class_rows(
                                per_class_rows,
                                om,
                                {
                                    "model_key": model_key,
                                    "profile": args.profile,
                                    "imgsz": imgsz,
                                    "precision": exp["precision"],
                                    "eval_source": "onnx_val",
                                    "dataset": args.data,
                                },
                            )
                        except Exception as exc:
                            row["notes"] = f"val_error: {exc}"

                    summary_rows.append(row)

            # Optional RQ3 cross-dataset evaluation
            if args.cross_data:
                try:
                    cross_val = YOLO(str(best_pt)).val(
                        data=args.cross_data,
                        split="val",
                        imgsz=imgsz,
                        batch=hw["batch"],
                        device=hw["device"],
                        verbose=False,
                    )
                    cm = extract_per_class_metrics(cross_val)
                    cross_rows.append(
                        {
                            "model_key": model_key,
                            "architecture": spec["architecture"],
                            "profile": args.profile,
                            "imgsz": imgsz,
                            "precision": "pt",
                            "eval_source": "cross_dataset_val",
                            "dataset": args.cross_data,
                            "epochs": args.epochs,
                            "batch": hw["batch"],
                            "gpu_name": hw["gpu_name"],
                            "gpu_tier": hw["gpu_tier"],
                            "train_time_sec": "",
                            "weights_size_mb": f"{pt_size_mb:.3f}",
                            "map50": _fmt(cm["map50"]),
                            "map50_95": _fmt(cm["map50_95"]),
                            "precision_metric": _fmt(cm["precision"]),
                            "recall_metric": _fmt(cm["recall"]),
                            "medium_ppe_ap50": _fmt(cm["medium_ppe_ap50"]),
                            "small_ppe_ap50": _fmt(cm["small_ppe_ap50"]),
                            "onnx_filename": "",
                            "status": "ok",
                            "notes": "",
                        }
                    )
                except Exception as exc:
                    cross_rows.append(
                        {
                            "model_key": model_key,
                            "architecture": spec["architecture"],
                            "profile": args.profile,
                            "imgsz": imgsz,
                            "precision": "pt",
                            "eval_source": "cross_dataset_val",
                            "dataset": args.cross_data,
                            "status": "error",
                            "notes": str(exc),
                        }
                    )

            # Incremental flush after every model to protect against Colab disconnects
            _write_csv(summary_csv, TRAINING_SUMMARY_COLUMNS, summary_rows)
            _write_csv(per_class_csv, PER_CLASS_AP_COLUMNS, per_class_rows)
            if cross_rows:
                _write_csv(cross_csv, TRAINING_SUMMARY_COLUMNS, cross_rows)

            manifest_json.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0.0",
                        "data": args.data,
                        "profile": args.profile,
                        "models": args.models,
                        "imgsz": args.imgsz,
                        "precisions": args.precisions,
                        "epochs": args.epochs,
                        "exports": export_records,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    print(f"\n[Done] Reports saved to {reports_dir}")
    print(f"[Done] ONNX artifacts saved to {onnx_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
