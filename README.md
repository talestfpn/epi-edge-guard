<img src="assets/icon.svg" width="64" height="64" alt="EPI Edge Guard">

# EPI Edge Guard (`epi-edge-guard`)

Open-source (**MIT License**) *smartphone-first* Progressive Web App (PWA) and experimental benchmark suite for **100% on-device construction Personal Protective Equipment (PPE) compliance monitoring**.

This repository serves simultaneously as:
1. A functional offline-capable **mobile PWA MVP** built with React, TypeScript, Vite, Tailwind CSS, and ONNX Runtime Web (`WebGPU` with automatic `WASM` fallback);
2. The engineering foundation for an undergraduate thesis (*Trabalho de Conclusão de Curso — TCC*) in Computer Engineering at **POLI-UPE** (*Escola Politécnica de Pernambuco*);
3. The reproducible codebase for an **IEEEtran** English research paper substantially extending our preliminary conceptual study approved at **CONTECC** (*"Visão Computacional e YOLOv8 na Detecção de EPIs em Canteiros de Jaboatão dos Guararapes"*).

---

## Scientific Thesis (Pillars 1 + 2 + 3)

1. **Pillar 1 — 100% On-Device Smartphone-First Architecture:** Eliminates dedicated servers, cloud round-trips, and costly edge GPUs by running **YOLOv8n** (CONTECC baseline), **YOLOv10n** (*NMS-free* end-to-end), and **YOLO11n** across precisions (`FP32`, `FP16`, `INT8`) and resolutions (`640x640`, `416x416`) directly in mobile/desktop browsers.
2. **Pillar 2 — Worker-Level Compliance & Anti-Alarm-Fatigue:** Combines **anatomical spatial association** (Worker ↔ Helmet / Vest / Goggles / Gloves / Boots), lightweight **ByteTrack-style multi-object tracking** (two-stage high/low-confidence IoU matching), drawable **Risk Zone geofencing**, and a **configurable Temporal Hysteresis state machine** ($T \in [0, 5]\text{ s}$, with grace $\tau_{\text{grace}}$ and recovery $\tau_{\text{off}}$) to suppress transient detection dropouts.
3. **Pillar 3 — Small-Object Analysis, Domain Shift & LGPD Privacy:** Evaluates all 12 classes of `Construction-PPE` during training (defaulting to configurable `helmet` + `vest` in the MVP), investigates cross-dataset and tropical illumination domain shift (including hard negatives such as baseball caps), and applies **on-device facial pixelation** aligned with Brazil's **LGPD (Law No. 13.709/2018)** before saving inspection snapshots.

### Research Questions (`RQ1`–`RQ4`)
- **RQ1 (On-Device Efficiency):** How do YOLOv8n, YOLOv10n, and YOLO11n (`FP32`/`FP16`/`INT8`) balance accuracy (`mAP@0.5`, `mAP@0.5:0.95`) and real-world browser latency (`P50`, `P95`, `FPS`) across WebGPU and WASM?
- **RQ2 (Alarm Fatigue Suppression):** To what extent does tracking + spatial association + temporal hysteresis ($T \in [0, 5]\text{ s}$) reduce transient false alerts compared to a frame-by-frame baseline ($T = 0\text{ s}$), and what detection delay does it introduce?
- **RQ3 (Scale & Domain Shift):** How does detection accuracy degrade between medium/large PPE (`helmet`, `vest`) and small PPE (`goggles`, `gloves`, `boots`) under distance, harsh sunlight/backlight, and hard negatives?
- **RQ4 (Low-Cost Privacy):** What is the computational overhead (ms/frame) of performing LGPD-compliant facial anonymization on-device?

---

## Repository Structure

```text
epi-edge-guard/
├── LICENSE                      # MIT License
├── README.md                    # Project overview and quickstart
├── assets/                      # Shared project branding assets
├── mvp-pwa/                     # Mobile-first PWA (React + TypeScript + Vite + ORT Web)
│   ├── public/models/           # Local .onnx weights (gitignored)
│   ├── src/engine/              # Pure TS engine (YOLO pre/post, ByteTrack-lite, hysteresis, LGPD, telemetry, simulator)
│   └── tests/                   # Vitest unit & integration test suites
├── training/                    # Phase 3 (pending): Colab/Kaggle training & ONNX export notebooks/scripts
└── paper/                       # Phase 4 (pending): IEEEtran LaTeX manuscript, real CSV/JSON results, plot scripts
```

---

## Environment & Execution Workflow

- **Training & ONNX Export (Phase 3):** Executed exclusively on **Google Colab / Kaggle NVIDIA GPUs** (`T4` / `P100`). Local Windows training with ROCm/DirectML is intentionally avoided due to driver/operator instability on Radeon RX 7600 (`gfx1102`) in Ultralytics.
- **Local & Mobile Inference:** Executed in-browser via **WebGPU** or **WASM** (`onnxruntime-web`) on desktop GPUs (e.g., AMD Radeon RX 7600) and Android/iOS smartphones.

### Quickstart (`mvp-pwa/`)

```bash
cd mvp-pwa
npm install
npm test              # Run Vitest pure-engine unit & integration tests
npm run typecheck     # Strict TypeScript check
npm run dev           # Local Vite dev server (desktop)
npm run dev:mobile    # Local HTTPS dev server for smartphone camera access over Wi-Fi
npm run build         # Production build (dist/ + copied ORT .wasm/.mjs assets + PWA manifest)
```

---

## Experiment Status (Data Integrity Policy)

> **Strict Integrity Rule:** Zero synthetic or fabricated metrics are ever reported as experimental results. All plotting and table scripts in `paper/` must read exclusively from real CSV/JSON logs produced by training runs and real device benchmarks.

| Experiment / Artifact | Status |
| :--- | :--- |
| Phase 1 — Pure TypeScript Engine (`mvp-pwa/src/engine/`) & Vitest Suite | Implemented & Verified |
| Phase 2 — Full Mobile PWA Modes (Live Tripé, Vistoria LGPD, Lab A/B Benchmark) | Pending |
| Phase 3 — YOLOv8n / YOLOv10n / YOLO11n Training & ONNX Export (`FP32`/`FP16`/`INT8`) | Pending (awaiting real Colab/device runs) |
| RQ1 — On-Device Latency (`P50`, `P95`, `FPS`) on Smartphones & Desktop WebGPU | Pending (awaiting real Colab/device runs) |
| RQ2 — Temporal Hysteresis Ablation ($T \in \{0, 0.5, 1, 2, 3, 4, 5\}\text{ s}$) on Real Clips | Pending (awaiting real Colab/device runs) |
| RQ3 — Small-Object & Cross-Dataset Domain Shift Evaluation | Pending (awaiting real Colab/device runs) |
| RQ4 — On-Device LGPD Facial Pixelation Overhead | Pending (awaiting real Colab/device runs) |

---

## Author & License

- **Author:** Tales Paiva de Oliveira Filho — Computer Engineering Undergraduate, Escola Politécnica de Pernambuco (POLI-UPE)
- **License:** [MIT License](LICENSE)
