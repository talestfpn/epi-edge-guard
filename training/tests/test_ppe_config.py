import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from ppe_config import (  # noqa: E402
    CONSTRUCTION_PPE_CLASSES,
    build_onnx_filename,
    recommend_gpu_profile,
)
from train_and_export import extract_per_class_metrics  # noqa: E402


class TestPpeConfig(unittest.TestCase):
    def test_classes_match_typescript_engine_exactly(self) -> None:
        ts_path = REPO_ROOT / "mvp-pwa" / "src" / "engine" / "types.ts"
        ts_src = ts_path.read_text(encoding="utf-8")
        match = re.search(
            r"export const CONSTRUCTION_PPE_CLASSES = \[(.*?)\] as const;",
            ts_src,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        ts_classes = tuple(re.findall(r"'([^']+)'", match.group(1)))
        self.assertEqual(CONSTRUCTION_PPE_CLASSES, ts_classes)
        self.assertEqual(len(CONSTRUCTION_PPE_CLASSES), 12)

    def test_onnx_filename_matches_pwa_conventions(self) -> None:
        self.assertEqual(
            build_onnx_filename("yolov8n", 640, "fp32"),
            "yolov8n_ppe_640_fp32.onnx",
        )
        self.assertEqual(
            build_onnx_filename("yolov10n", 640, "fp16"),
            "yolov10n_ppe_640_fp16.onnx",
        )
        self.assertEqual(
            build_onnx_filename("yolo11n", 416, "int8", profile="tropical"),
            "yolo11n_ppe_tropical_416_int8.onnx",
        )

    def test_recommend_gpu_profile_tiers(self) -> None:
        a100 = recommend_gpu_profile("NVIDIA A100-SXM4-40GB", 40.0, imgsz=640)
        self.assertEqual(a100["tier"], "a100_class")
        self.assertEqual(a100["batch"], 64)
        self.assertEqual(a100["workers"], 8)
        self.assertEqual(a100["cache"], "ram")

        l4 = recommend_gpu_profile("NVIDIA L4", 22.5, imgsz=640)
        self.assertEqual(l4["tier"], "l4_class")
        self.assertEqual(l4["batch"], 32)
        self.assertEqual(l4["workers"], 4)

        t4 = recommend_gpu_profile("Tesla T4", 15.0, imgsz=416)
        self.assertEqual(t4["tier"], "t4_class")
        self.assertEqual(t4["batch"], 32)

        cpu = recommend_gpu_profile(None, None, imgsz=640)
        self.assertEqual(cpu["tier"], "low_vram_or_cpu")
        self.assertEqual(cpu["batch"], 8)
        self.assertFalse(cpu["cache"])

    def test_extract_per_class_metrics_groups_medium_vs_small_ppe(self) -> None:
        # Classes: 0:helmet, 1:gloves, 2:vest, 3:boots, 4:goggles
        mock_results = SimpleNamespace(
            box=SimpleNamespace(
                map50=0.72,
                map=0.45,
                mp=0.78,
                mr=0.69,
                ap_class_index=[0, 1, 2, 3, 4],
                ap50=[0.90, 0.40, 0.80, 0.50, 0.30],
                maps=[0.60, 0.25, 0.55, 0.30, 0.18],
            )
        )
        metrics = extract_per_class_metrics(mock_results)
        self.assertAlmostEqual(metrics["map50"], 0.72)
        self.assertAlmostEqual(metrics["medium_ppe_ap50"], 0.85)  # (0.90 + 0.80) / 2
        self.assertAlmostEqual(metrics["small_ppe_ap50"], 0.40)   # (0.40 + 0.50 + 0.30) / 3

    def test_extract_per_class_metrics_handles_numpy_arrays(self) -> None:
        mock_results = SimpleNamespace(
            box=SimpleNamespace(
                map50=np.float64(0.75),
                map=np.float64(0.48),
                mp=np.float64(0.81),
                mr=np.float64(0.70),
                ap_class_index=np.array([0, 1, 2, 3, 4], dtype=np.int64),
                ap50=np.array([0.92, 0.45, 0.84, 0.55, 0.35], dtype=np.float64),
                maps=np.array([0.62, 0.28, 0.58, 0.31, 0.20], dtype=np.float64),
            )
        )
        metrics = extract_per_class_metrics(mock_results)
        self.assertAlmostEqual(metrics["map50"], 0.75)
        self.assertAlmostEqual(metrics["medium_ppe_ap50"], 0.88)
        self.assertAlmostEqual(metrics["small_ppe_ap50"], 0.45)
        self.assertEqual(metrics["per_class"]["helmet"]["class_id"], 0)
        self.assertAlmostEqual(metrics["per_class"]["helmet"]["ap50"], 0.92)


if __name__ == "__main__":
    unittest.main()
