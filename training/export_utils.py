"""ONNX preprocessing, inspection, and static INT8 QDQ export helpers."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ppe_config import MODEL_SPECS, build_onnx_filename


def compute_letterbox(src_width: int, src_height: int, input_size: int) -> dict[str, Any]:
    """Computes Ultralytics-compatible square letterbox resize and padding metadata."""
    if src_width <= 0 or src_height <= 0 or input_size <= 0:
        raise ValueError(
            f"Invalid letterbox dimensions: src={src_width}x{src_height}, input_size={input_size}"
        )

    scale = min(input_size / src_width, input_size / src_height)
    resized_width = max(1, round(src_width * scale))
    resized_height = max(1, round(src_height * scale))
    pad_x = (input_size - resized_width) // 2
    pad_y = (input_size - resized_height) // 2

    return {
        "src_width": int(src_width),
        "src_height": int(src_height),
        "input_size": int(input_size),
        "scale": float(scale),
        "resized_width": int(resized_width),
        "resized_height": int(resized_height),
        "pad_x": int(pad_x),
        "pad_y": int(pad_y),
    }


def _resize_rgb_numpy(
    image_rgb: np.ndarray,
    target_w: int,
    target_h: int,
    interpolation: str,
) -> np.ndarray:
    src_h, src_w, _ = image_rgb.shape
    if src_w == target_w and src_h == target_h:
        return image_rgb

    if interpolation == "nearest":
        sy = np.minimum(
            src_h - 1,
            np.floor(((np.arange(target_h) + 0.5) * src_h) / target_h).astype(np.int64),
        )
        sx = np.minimum(
            src_w - 1,
            np.floor(((np.arange(target_w) + 0.5) * src_w) / target_w).astype(np.int64),
        )
        return image_rgb[sy[:, None], sx[None, :], :]

    y_float = np.clip(((np.arange(target_h) + 0.5) * src_h) / target_h - 0.5, 0.0, src_h - 1.0)
    x_float = np.clip(((np.arange(target_w) + 0.5) * src_w) / target_w - 0.5, 0.0, src_w - 1.0)

    y0 = np.floor(y_float).astype(np.int64)
    x0 = np.floor(x_float).astype(np.int64)
    y1 = np.minimum(src_h - 1, y0 + 1)
    x1 = np.minimum(src_w - 1, x0 + 1)

    wy = (y_float - y0)[:, None, None].astype(np.float32)
    wx = (x_float - x0)[None, :, None].astype(np.float32)

    p00 = image_rgb[y0[:, None], x0[None, :], :].astype(np.float32)
    p10 = image_rgb[y0[:, None], x1[None, :], :].astype(np.float32)
    p01 = image_rgb[y1[:, None], x0[None, :], :].astype(np.float32)
    p11 = image_rgb[y1[:, None], x1[None, :], :].astype(np.float32)

    blended = (
        p00 * (1.0 - wx) * (1.0 - wy)
        + p10 * wx * (1.0 - wy)
        + p01 * (1.0 - wx) * wy
        + p11 * wx * wy
    )
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def letterbox_rgb(
    image_rgb: np.ndarray,
    input_size: int,
    pad_value: int = 114,
    interpolation: str = "bilinear",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Resizes and pads an HWC RGB uint8 image into a square `(S, S, 3)` canvas."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image with 3 channels, got shape {image_rgb.shape}")

    src_h, src_w, _ = image_rgb.shape
    lb = compute_letterbox(src_w, src_h, input_size)
    target_w = lb["resized_width"]
    target_h = lb["resized_height"]

    try:
        import cv2  # type: ignore

        cv_interp = cv2.INTER_NEAREST if interpolation == "nearest" else cv2.INTER_LINEAR
        resized = cv2.resize(image_rgb, (target_w, target_h), interpolation=cv_interp)
    except ImportError:
        resized = _resize_rgb_numpy(image_rgb, target_w, target_h, interpolation)

    canvas = np.full((input_size, input_size, 3), pad_value, dtype=np.uint8)
    px, py = lb["pad_x"], lb["pad_y"]
    canvas[py : py + target_h, px : px + target_w, :] = resized
    return canvas, lb


def preprocess_rgb_to_nchw(
    image_rgb: np.ndarray,
    input_size: int,
    pad_value: int = 114,
    interpolation: str = "bilinear",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Converts an HWC uint8 RGB image to normalized `(1, 3, S, S)` float32 NCHW tensor."""
    boxed, lb = letterbox_rgb(
        image_rgb,
        input_size=input_size,
        pad_value=pad_value,
        interpolation=interpolation,
    )
    chw = np.transpose(boxed.astype(np.float32) / 255.0, (2, 0, 1))
    nchw = np.ascontiguousarray(np.expand_dims(chw, axis=0), dtype=np.float32)
    return nchw, lb


def inspect_onnx_io_shapes(onnx_path: str | Path) -> dict[str, Any]:
    """Reads ONNX input/output tensor names, shapes, dtypes, and file size."""
    import onnx  # type: ignore

    path = Path(onnx_path)
    model = onnx.load(str(path), load_external_data=False)

    def _extract_dims(tensor_proto: Any) -> list[int | str]:
        dims: list[int | str] = []
        tensor_type = tensor_proto.type.tensor_type
        for dim in tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(int(dim.dim_value))
            elif dim.HasField("dim_param"):
                dims.append(str(dim.dim_param))
            else:
                dims.append("?")
        return dims

    inp = model.graph.input[0]
    out = model.graph.output[0]

    def _dtype_name(tensor_proto: Any) -> str:
        elem_type = int(tensor_proto.type.tensor_type.elem_type)
        try:
            return str(onnx.TensorProto.DataType.Name(elem_type)).lower()
        except Exception:
            return "unknown"

    return {
        "input_name": str(inp.name),
        "input_shape": _extract_dims(inp),
        "input_dtype": _dtype_name(inp),
        "output_name": str(out.name),
        "output_shape": _extract_dims(out),
        "output_dtype": _dtype_name(out),
        "file_size_bytes": path.stat().st_size,
    }


def quantize_onnx_static_qdq(
    fp32_onnx_path: str | Path,
    output_int8_path: str | Path,
    calibration_image_paths: list[Path] | tuple[Path, ...],
    input_size: int,
    max_images: int = 120,
) -> Path:
    """
    Applies static INT8 QDQ quantization (`Conv`, `MatMul`) calibrated on real
    validation frames for `onnxruntime-web` compatibility.
    """
    if not calibration_image_paths:
        raise ValueError(
            "Static INT8 QDQ quantization requires real calibration images; none were found."
        )

    import cv2  # type: ignore
    import onnx  # type: ignore
    from onnxruntime.quantization import (  # type: ignore
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    src_path = Path(fp32_onnx_path)
    dst_path = Path(output_int8_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    model_proto = onnx.load(str(src_path), load_external_data=False)
    input_name = str(model_proto.graph.input[0].name)

    selected_paths = [Path(p) for p in calibration_image_paths[:max_images]]

    class _YoloCalibrationReader(CalibrationDataReader):
        def __init__(self) -> None:
            self._iter = self._generate()

        def get_next(self) -> dict[str, np.ndarray] | None:
            return next(self._iter, None)

        def _generate(self):
            for img_path in selected_paths:
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                nchw, _ = preprocess_rgb_to_nchw(rgb, input_size=input_size)
                yield {input_name: nchw}

    with tempfile.TemporaryDirectory() as tmpdir:
        preprocessed_path = Path(tmpdir) / "preprocessed_fp32.onnx"
        quant_input = src_path
        try:
            from onnxruntime.quantization.shape_inference import (  # type: ignore
                quant_pre_process,
            )

            quant_pre_process(str(src_path), str(preprocessed_path))
            if preprocessed_path.exists():
                quant_input = preprocessed_path
        except Exception:
            quant_input = src_path

        quantize_static(
            model_input=str(quant_input),
            model_output=str(dst_path),
            calibration_data_reader=_YoloCalibrationReader(),
            quant_format=QuantFormat.QDQ,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
            op_types_to_quantize=["Conv", "MatMul"],
        )

    return dst_path


def _export_ultralytics_onnx(
    pt_path: Path,
    imgsz: int,
    half: bool,
    opset: int,
    device: str | int,
) -> Path:
    from ultralytics import YOLO  # type: ignore

    try:
        model = YOLO(str(pt_path))
        return Path(
            model.export(
                format="onnx",
                imgsz=imgsz,
                half=half,
                dynamic=False,
                simplify=True,
                opset=opset,
                device=device,
            )
        )
    except Exception as exc:
        print(
            f"[Warn] ONNX export simplify=True failed ({exc}); retrying with simplify=False."
        )
        model = YOLO(str(pt_path))
        return Path(
            model.export(
                format="onnx",
                imgsz=imgsz,
                half=half,
                dynamic=False,
                simplify=False,
                opset=opset,
                device=device,
            )
        )


def export_model_variants(
    best_pt_path: str | Path,
    output_dir: str | Path,
    model_key: str,
    imgsz: int,
    precisions: list[str] | tuple[str, ...],
    calibration_image_paths: list[Path] | tuple[Path, ...],
    opset: int = 17,
    profile: str = "standard",
    max_calib_images: int = 120,
    has_cuda: bool | None = None,
) -> list[dict[str, Any]]:
    """
    Exports a trained YOLO `.pt` checkpoint into requested ONNX precisions
    (`fp32`, `fp16`, `int8`) using standardized PWA-compatible filenames.
    """
    import torch  # type: ignore

    cuda_available = torch.cuda.is_available() if has_cuda is None else has_cuda
    pt_path = Path(best_pt_path)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    requested = [p.strip().lower() for p in precisions]

    results: list[dict[str, Any]] = []
    fp32_canonical: Path | None = None
    temp_fp32_dir: tempfile.TemporaryDirectory[str] | None = None

    try:
        # FP32 is needed both when requested explicitly and as the source graph for INT8 QDQ.
        if "fp32" in requested or "int8" in requested:
            fp32_target = out_root / build_onnx_filename(model_key, imgsz, "fp32", profile)
            if "fp32" not in requested:
                temp_fp32_dir = tempfile.TemporaryDirectory()
                fp32_target = Path(temp_fp32_dir.name) / "tmp_fp32.onnx"

            exported_fp32 = _export_ultralytics_onnx(
                pt_path=pt_path,
                imgsz=imgsz,
                half=False,
                opset=opset,
                device="cpu",
            )
            shutil.copy2(exported_fp32, fp32_target)
            fp32_canonical = fp32_target

            if "fp32" in requested:
                io_info = inspect_onnx_io_shapes(fp32_target)
                results.append(
                    {
                        "model_key": model_key,
                        "architecture": MODEL_SPECS[model_key]["architecture"],
                        "precision": "fp32",
                        "imgsz": imgsz,
                        "onnx_path": str(fp32_target),
                        "onnx_filename": fp32_target.name,
                        "status": "exported",
                        "error": None,
                        **io_info,
                    }
                )

        if "fp16" in requested:
            fp16_target = out_root / build_onnx_filename(model_key, imgsz, "fp16", profile)
            if not cuda_available:
                results.append(
                    {
                        "model_key": model_key,
                        "architecture": MODEL_SPECS[model_key]["architecture"],
                        "precision": "fp16",
                        "imgsz": imgsz,
                        "onnx_path": None,
                        "onnx_filename": fp16_target.name,
                        "status": "skipped_no_cuda",
                        "error": "FP16 ONNX export requires CUDA GPU.",
                        "file_size_bytes": 0,
                    }
                )
            else:
                try:
                    exported_fp16 = _export_ultralytics_onnx(
                        pt_path=pt_path,
                        imgsz=imgsz,
                        half=True,
                        opset=opset,
                        device=0,
                    )
                    shutil.copy2(exported_fp16, fp16_target)
                    io_info = inspect_onnx_io_shapes(fp16_target)
                    results.append(
                        {
                            "model_key": model_key,
                            "architecture": MODEL_SPECS[model_key]["architecture"],
                            "precision": "fp16",
                            "imgsz": imgsz,
                            "onnx_path": str(fp16_target),
                            "onnx_filename": fp16_target.name,
                            "status": "exported",
                            "error": None,
                            **io_info,
                        }
                    )
                except Exception as exc:
                    results.append(
                        {
                            "model_key": model_key,
                            "architecture": MODEL_SPECS[model_key]["architecture"],
                            "precision": "fp16",
                            "imgsz": imgsz,
                            "onnx_path": None,
                            "onnx_filename": fp16_target.name,
                            "status": "error",
                            "error": str(exc),
                            "file_size_bytes": 0,
                        }
                    )

        if "int8" in requested:
            int8_target = out_root / build_onnx_filename(model_key, imgsz, "int8", profile)
            try:
                if fp32_canonical is None:
                    raise RuntimeError("Missing FP32 ONNX base graph for INT8 quantization.")
                quantize_onnx_static_qdq(
                    fp32_onnx_path=fp32_canonical,
                    output_int8_path=int8_target,
                    calibration_image_paths=calibration_image_paths,
                    input_size=imgsz,
                    max_images=max_calib_images,
                )
                io_info = inspect_onnx_io_shapes(int8_target)
                results.append(
                    {
                        "model_key": model_key,
                        "architecture": MODEL_SPECS[model_key]["architecture"],
                        "precision": "int8",
                        "imgsz": imgsz,
                        "onnx_path": str(int8_target),
                        "onnx_filename": int8_target.name,
                        "status": "exported",
                        "error": None,
                        **io_info,
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "model_key": model_key,
                        "architecture": MODEL_SPECS[model_key]["architecture"],
                        "precision": "int8",
                        "imgsz": imgsz,
                        "onnx_path": None,
                        "onnx_filename": int8_target.name,
                        "status": "error",
                        "error": str(exc),
                        "file_size_bytes": 0,
                    }
                )
    finally:
        if temp_fp32_dir is not None:
            temp_fp32_dir.cleanup()

    return results
