# Training, ONNX Export & Offline Ablation (`training/`)

This directory contains the reproducible **Google Colab Pro** training pipeline, ONNX export/quantization utilities, and the offline Temporal Hysteresis ablation evaluator.

> **Environment Policy:** Model training (`PyTorch` + `Ultralytics`) runs exclusively on **Google Colab / Kaggle NVIDIA GPUs** (`A100` / `L4` / `T4`). Local Windows training via ROCm/DirectML on AMD Radeon RX 7600 is intentionally avoided; locally, the RX 7600 is used for browser WebGPU inference in `mvp-pwa/` or DirectML video inference via `onnxruntime-directml`.

---

## Files

- [colab_ppe_benchmark.ipynb](colab_ppe_benchmark.ipynb) — Ready-to-run Google Colab Pro notebook (`A100` / `L4` / `T4` auto-tuning, Google Drive persistence, automatic `epi_edge_guard_bundle.zip` export).
- [train_and_export.py](train_and_export.py) — Reproducible CLI for training `YOLOv8n`, `YOLOv10n`, and `YOLO11n` on Ultralytics `construction-ppe` (12 classes), exporting `FP32` / `FP16` / static `INT8 QDQ` ONNX graphs, validating ONNX accuracy, and logging real metrics to `training_benchmark_summary.csv` and `per_class_ap50.csv`.
- [export_utils.py](export_utils.py) — Ultralytics-exact letterbox preprocessing, ONNX I/O shape inspection, and static INT8 QDQ quantization calibrated on validation frames.
- [evaluate_temporal_ablation.py](evaluate_temporal_ablation.py) — Offline Python/NumPy mirror of `mvp-pwa/src/engine/` (`ByteTrackLite`, anatomical spatial association, Risk Zone geofencing, Temporal Hysteresis sweep $T \in [0, 5]\text{ s}$) supporting CUDA (Colab) and DirectML (Windows RX 7600).
- [ppe_config.py](ppe_config.py) — Canonical 12-class mapping, GPU VRAM tier presets, and ONNX filename builder matching `mvp-pwa/src/engine/modelHints.ts`.
- [data_templates/](data_templates/) — Reference YAML/JSON templates for `construction-ppe`, cross-dataset domain-shift evaluation (`RQ3`), and ground-truth clip violation intervals (`RQ2`).

---

## Step-by-Step Workflow (Colab Pro → PWA & RX 7600)

1. **Train & Export in Google Colab Pro:**
   - Open [colab_ppe_benchmark.ipynb](colab_ppe_benchmark.ipynb) in Google Colab.
   - Select **Runtime → Change runtime type → A100 GPU** (or **L4 GPU**).
   - Run all cells (`Ctrl+F9`). The script trains `YOLOv8n`, `YOLOv10n`, and `YOLO11n`, exports `.onnx` models (`FP32`, `FP16`, `INT8`), validates them on `construction-ppe` `val`, and packs `epi_edge_guard_bundle.zip`.
2. **Load `.onnx` Weights into the Mobile PWA (`mvp-pwa/`):**
   - Extract `onnx/*.onnx` from the downloaded bundle into `mvp-pwa/public/models/` (gitignored) or select any `.onnx` directly in the PWA's **"Selecionar arquivo .onnx do dispositivo"** picker.
   - Run real device benchmarks (`RQ1`, `RQ4`) in the **Lab A/B** tab on your Windows RX 7600 (`WebGPU`) and smartphones (`Android`/`iOS`), and copy the resulting CSV/JSON files into `paper/results/` (Phase 4).
3. **Optional Local Video Ablation on Windows (RX 7600 DirectML):**
   ```bash
   pip install -r training/requirements-local-eval.txt
   python training/evaluate_temporal_ablation.py --video path/to/clip.mp4 --onnx mvp-pwa/public/models/yolo11n_ppe_640_fp32.onnx --save-detections
   ```

---

## Local Verification Tests (Python 3.12 + `numpy` + `PyYAML`)

```bash
python -m unittest discover -s training/tests -v
python training/train_and_export.py --help
python training/evaluate_temporal_ablation.py --help
```
