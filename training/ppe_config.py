"""Canonical class definitions, model presets, and Colab GPU profiles for EPI Edge Guard."""

from __future__ import annotations

from typing import Any

# Canonical 12 classes from Ultralytics `construction-ppe` (must match mvp-pwa/src/engine/types.ts).
CONSTRUCTION_PPE_CLASSES: tuple[str, ...] = (
    "helmet",
    "gloves",
    "vest",
    "boots",
    "goggles",
    "Person",
    "no_helmet",
    "no_goggle",
    "no_gloves",
    "no_boots",
    "forklift",
    "no_vest",
)

CONSTRUCTION_PPE_CLASS_IDS: dict[str, int] = {
    name: idx for idx, name in enumerate(CONSTRUCTION_PPE_CLASSES)
}

PPE_ITEM_TYPES: tuple[str, ...] = ("helmet", "vest", "goggles", "gloves", "boots")

DEFAULT_REQUIRED_PPE: tuple[str, ...] = ("helmet", "vest")

PPE_CLASS_MAP: dict[str, dict[str, str]] = {
    "helmet": {"positive": "helmet", "negative": "no_helmet"},
    "vest": {"positive": "vest", "negative": "no_vest"},
    "goggles": {"positive": "goggles", "negative": "no_goggle"},
    "gloves": {"positive": "gloves", "negative": "no_gloves"},
    "boots": {"positive": "boots", "negative": "no_boots"},
}

MEDIUM_PPE_CLASSES: tuple[str, ...] = ("helmet", "vest")
SMALL_PPE_CLASSES: tuple[str, ...] = ("goggles", "gloves", "boots")

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "yolov8n": {
        "weights": "yolov8n.pt",
        "architecture": "yolov8",
        "nms_free": False,
    },
    "yolov10n": {
        "weights": "yolov10n.pt",
        "architecture": "yolov10",
        "nms_free": True,
    },
    "yolo11n": {
        "weights": "yolo11n.pt",
        "architecture": "yolo11",
        "nms_free": False,
    },
}

TRAINING_PROFILES: dict[str, dict[str, Any]] = {
    "standard": {
        "cos_lr": True,
        "amp": True,
        "close_mosaic": 10,
    },
    "tropical": {
        "cos_lr": True,
        "amp": True,
        "hsv_h": 0.02,
        "hsv_s": 0.75,
        "hsv_v": 0.55,
        "degrees": 8.0,
        "translate": 0.12,
        "scale": 0.55,
        "erasing": 0.25,
        "close_mosaic": 15,
    },
}

TRAINING_SUMMARY_COLUMNS: tuple[str, ...] = (
    "model_key",
    "architecture",
    "profile",
    "imgsz",
    "precision",
    "eval_source",
    "dataset",
    "epochs",
    "batch",
    "gpu_name",
    "gpu_tier",
    "train_time_sec",
    "weights_size_mb",
    "map50",
    "map50_95",
    "precision_metric",
    "recall_metric",
    "medium_ppe_ap50",
    "small_ppe_ap50",
    "onnx_filename",
    "status",
    "notes",
)

PER_CLASS_AP_COLUMNS: tuple[str, ...] = (
    "model_key",
    "profile",
    "imgsz",
    "precision",
    "eval_source",
    "dataset",
    "class_id",
    "class_name",
    "ap50",
    "ap50_95",
)


def recommend_gpu_profile(
    gpu_name: str | None,
    vram_gb: float | None,
    imgsz: int = 640,
) -> dict[str, Any]:
    """Selects optimal batch size, DataLoader workers, and RAM caching by GPU VRAM."""
    if vram_gb is not None and vram_gb >= 36.0:
        return {
            "tier": "a100_class",
            "gpu_name": gpu_name or "NVIDIA A100-class",
            "batch": 64 if imgsz >= 640 else 96,
            "workers": 8,
            "cache": "ram",
        }
    if vram_gb is not None and vram_gb >= 20.0:
        return {
            "tier": "l4_class",
            "gpu_name": gpu_name or "NVIDIA L4-class",
            "batch": 32 if imgsz >= 640 else 48,
            "workers": 4,
            "cache": "ram",
        }
    if vram_gb is not None and vram_gb >= 12.0:
        return {
            "tier": "t4_class",
            "gpu_name": gpu_name or "NVIDIA T4/P100-class",
            "batch": 16 if imgsz >= 640 else 32,
            "workers": 2,
            "cache": "ram",
        }
    return {
        "tier": "low_vram_or_cpu",
        "gpu_name": gpu_name or "CPU / Low VRAM",
        "batch": 8,
        "workers": 2,
        "cache": False,
    }


def build_onnx_filename(
    model_key: str,
    imgsz: int,
    precision: str,
    profile: str = "standard",
) -> str:
    """
    Builds a canonical ONNX filename parsed automatically by `inferModelHintsFromFilename`
    in `mvp-pwa/src/engine/modelHints.ts`.
    """
    clean_model = model_key.strip().lower()
    clean_prec = precision.strip().lower()
    clean_profile = profile.strip().lower()
    if clean_profile == "standard":
        return f"{clean_model}_ppe_{imgsz}_{clean_prec}.onnx"
    return f"{clean_model}_ppe_{clean_profile}_{imgsz}_{clean_prec}.onnx"
