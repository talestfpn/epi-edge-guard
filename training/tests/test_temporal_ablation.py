import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from evaluate_temporal_ablation import (  # noqa: E402
    _Track,
    associate_ppe_to_workers_py,
    decode_yolo_output_np,
    evaluate_temporal_sweep,
    main as ablation_main,
)
from export_utils import compute_letterbox, preprocess_rgb_to_nchw  # noqa: E402
from ppe_config import CONSTRUCTION_PPE_CLASSES, CONSTRUCTION_PPE_CLASS_IDS  # noqa: E402


def _det(name: str, score: float, x1: float, y1: float, x2: float, y2: float) -> dict:
    return {
        "class_id": CONSTRUCTION_PPE_CLASS_IDS[name],
        "class_name": name,
        "score": score,
        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


class TestTemporalAblationAndPreprocess(unittest.TestCase):
    def test_preprocess_rgb_to_nchw_produces_padded_float32_tensor(self) -> None:
        rgb = np.zeros((2, 4, 3), dtype=np.uint8)
        rgb[:, :, 0] = 255  # R
        rgb[:, :, 1] = 128  # G
        tensor, lb = preprocess_rgb_to_nchw(rgb, input_size=4, interpolation="nearest")

        self.assertEqual(tensor.shape, (1, 3, 4, 4))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertEqual(lb["pad_x"], 0)
        self.assertEqual(lb["pad_y"], 1)
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), 114.0 / 255.0, places=5)
        self.assertAlmostEqual(float(tensor[0, 0, 1, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(tensor[0, 1, 1, 0]), 128.0 / 255.0, places=5)
        self.assertAlmostEqual(float(tensor[0, 2, 1, 0]), 0.0, places=5)

    def test_decode_yolo_output_supports_raw_and_end2end(self) -> None:
        lb = compute_letterbox(1280, 720, 640)  # scale=0.5, pad_y=140
        num_c = len(CONSTRUCTION_PPE_CLASSES)
        raw = np.zeros((1, 4 + num_c, 3), dtype=np.float32)

        # Anchor 0 & 1: overlapping Person (NMS should keep higher score)
        raw[0, 0:4, 0] = [200, 290, 100, 200]
        raw[0, 4 + CONSTRUCTION_PPE_CLASS_IDS["Person"], 0] = 0.90
        raw[0, 0:4, 1] = [202, 292, 100, 200]
        raw[0, 4 + CONSTRUCTION_PPE_CLASS_IDS["Person"], 1] = 0.72
        # Anchor 2: overlapping vest (class-aware NMS preserves it)
        raw[0, 0:4, 2] = [200, 290, 80, 120]
        raw[0, 4 + CONSTRUCTION_PPE_CLASS_IDS["vest"], 2] = 0.85

        dets_raw = decode_yolo_output_np(raw, lb, architecture="auto", conf_threshold=0.25)
        self.assertEqual(len(dets_raw), 2)
        person = next(d for d in dets_raw if d["class_name"] == "Person")
        self.assertAlmostEqual(person["bbox"]["x1"], 300.0, places=3)
        self.assertAlmostEqual(person["bbox"]["y1"], 100.0, places=3)

        # YOLOv10 end-to-end [1, K, 6]
        e2e = np.zeros((1, 3, 6), dtype=np.float32)
        e2e[0, 0] = [100, 200, 200, 400, 0.91, CONSTRUCTION_PPE_CLASS_IDS["Person"]]
        e2e[0, 1] = [102, 202, 202, 402, 0.84, CONSTRUCTION_PPE_CLASS_IDS["Person"]]
        dets_e2e = decode_yolo_output_np(e2e, lb, architecture="yolov10", conf_threshold=0.25)
        self.assertEqual(len(dets_e2e), 2)

    def test_anatomical_association_exclusivity_and_geofencing(self) -> None:
        t1 = _Track(
            track_id=1,
            bbox={"x1": 200, "y1": 200, "x2": 300, "y2": 500},
            score=0.9,
            vx=0.0,
            vy=0.0,
            state="tracked",
            age_frames=1,
            hits=1,
            missed_frames=0,
            first_seen_ms=0.0,
            last_seen_ms=0.0,
            last_cx=250.0,
            last_cy=350.0,
        )
        t2 = _Track(
            track_id=2,
            bbox={"x1": 290, "y1": 200, "x2": 390, "y2": 500},
            score=0.9,
            vx=0.0,
            vy=0.0,
            state="tracked",
            age_frames=1,
            hits=1,
            missed_frames=0,
            first_seen_ms=0.0,
            last_seen_ms=0.0,
            last_cx=340.0,
            last_cy=350.0,
        )
        dets = [
            _det("helmet", 0.9, 245, 185, 295, 230),
            _det("vest", 0.9, 215, 270, 285, 375),
            _det("vest", 0.9, 305, 270, 375, 375),
        ]
        obs = associate_ppe_to_workers_py(
            [t1, t2], dets, required_ppe=("helmet", "vest"), frame_width=1280, frame_height=720
        )
        self.assertFalse(obs[0]["raw_non_compliant"])
        self.assertTrue(obs[1]["raw_non_compliant"])
        self.assertEqual(obs[1]["missing_items"], ["helmet"])

    def test_temporal_sweep_and_cli_with_ground_truth(self) -> None:
        risk_zone = {
            "id": "z1",
            "name": "Zone",
            "enabled": True,
            "normalized": True,
            "points": [
                {"x": 0.05, "y": 0.2},
                {"x": 0.65, "y": 0.2},
                {"x": 0.65, "y": 0.95},
                {"x": 0.05, "y": 0.95},
            ],
        }
        frames = []
        # 121 frames at 10 FPS (0..12000 ms)
        for i in range(121):
            ts = i * 100
            dets = [
                _det("Person", 0.92, 180, 260, 290, 540),
                _det("vest", 0.90, 195, 325, 275, 425),
                _det("Person", 0.93, 460, 270, 570, 560),
                _det("vest", 0.91, 475, 340, 555, 440),
                _det("Person", 0.90, 1000, 280, 1110, 570),  # outside zone
            ]
            # Worker A: 200 ms flickers at 2000..2100 and 5000..5100
            if ts not in {2000, 2100, 5000, 5100}:
                dets.append(_det("helmet", 0.89, 205, 248, 265, 296))
            # Worker B: sustained violation [3000, 9000)
            if not (3000 <= ts < 9000):
                dets.append(_det("helmet", 0.89, 485, 258, 545, 306))
            frames.append(
                {
                    "frame_index": i,
                    "timestamp_ms": ts,
                    "frame_width": 1280,
                    "frame_height": 720,
                    "detections": dets,
                }
            )

        gt = {
            "required_ppe": ["helmet", "vest"],
            "risk_zone": risk_zone,
            "true_violations": [{"worker_label": "B", "start_ms": 3000, "end_ms": 9000}],
        }

        sweep = evaluate_temporal_sweep(
            frames, thresholds_ms=[0, 1000, 3000], ground_truth=gt, risk_zone=risk_zone
        )
        self.assertEqual(sweep[0]["false_alerts"], 2)
        self.assertEqual(sweep[0]["true_violations_detected"], 1)
        self.assertEqual(sweep[1]["false_alerts"], 0)
        self.assertEqual(sweep[1]["false_alert_suppression_rate"], 1.0)
        self.assertEqual(sweep[1]["mean_detection_delay_ms"], 1000.0)
        self.assertEqual(sweep[2]["mean_detection_delay_ms"], 3000.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            det_json = tmp / "dets.json"
            gt_json = tmp / "gt.json"
            out_dir = tmp / "out"
            det_json.write_text(json.dumps({"frames": frames}), encoding="utf-8")
            gt_json.write_text(json.dumps(gt), encoding="utf-8")

            rc = ablation_main(
                [
                    "--detections-json",
                    str(det_json),
                    "--ground-truth",
                    str(gt_json),
                    "--thresholds",
                    "0",
                    "1000",
                    "3000",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            csv_file = out_dir / "temporal_ablation_results.csv"
            json_file = out_dir / "temporal_ablation_results.json"
            self.assertTrue(csv_file.exists())
            self.assertTrue(json_file.exists())
            with csv_file.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)


if __name__ == "__main__":
    unittest.main()
