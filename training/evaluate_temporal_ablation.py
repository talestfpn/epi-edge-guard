"""Offline Temporal Hysteresis ablation evaluator mirroring mvp-pwa/src/engine."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from export_utils import compute_letterbox, preprocess_rgb_to_nchw  # noqa: E402
from ppe_config import (  # noqa: E402
    CONSTRUCTION_PPE_CLASSES,
    CONSTRUCTION_PPE_CLASS_IDS,
    DEFAULT_REQUIRED_PPE,
    PPE_CLASS_MAP,
    PPE_ITEM_TYPES,
)

ANATOMICAL_FRACTIONS: dict[str, dict[str, Any]] = {
    "helmet": {"left": 0.1, "right": 0.1, "top": -0.15, "bottom": 0.3},
    "goggles": {"left": 0.05, "right": 0.05, "top": 0.02, "bottom": 0.28},
    "vest": {"left": 0.05, "right": 0.05, "top": 0.15, "bottom": 0.68},
    "gloves": {"left": 0.2, "right": 0.2, "top": 0.22, "bottom": 0.85},
    "boots": {
        "left": 0.1,
        "right": 0.1,
        "top": 0.7,
        "bottom": 0.1,
        "relative_to_bottom": True,
    },
}


def clamp_bbox(bbox: dict[str, float], width: float, height: float) -> dict[str, float]:
    max_w = max(0.0, float(width))
    max_h = max(0.0, float(height))
    x1 = min(max(0.0, float(bbox["x1"])), max_w)
    y1 = min(max(0.0, float(bbox["y1"])), max_h)
    x2 = min(max(x1, float(bbox["x2"])), max_w)
    y2 = min(max(y1, float(bbox["y2"])), max_h)
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def bbox_width(b: dict[str, float]) -> float:
    return max(0.0, float(b["x2"]) - float(b["x1"]))


def bbox_height(b: dict[str, float]) -> float:
    return max(0.0, float(b["y2"]) - float(b["y1"]))


def bbox_area(b: dict[str, float]) -> float:
    return bbox_width(b) * bbox_height(b)


def bbox_center(b: dict[str, float]) -> dict[str, float]:
    return {"x": (b["x1"] + b["x2"]) / 2.0, "y": (b["y1"] + b["y2"]) / 2.0}


def bbox_foot_point(b: dict[str, float]) -> dict[str, float]:
    return {"x": (b["x1"] + b["x2"]) / 2.0, "y": float(b["y2"])}


def _intersection_area(a: dict[str, float], b: dict[str, float]) -> float:
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def compute_iou(a: dict[str, float], b: dict[str, float]) -> float:
    inter = _intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = bbox_area(a) + bbox_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def compute_ioa(inner: dict[str, float], outer: dict[str, float]) -> float:
    inner_area = bbox_area(inner)
    if inner_area <= 0.0:
        return 0.0
    return _intersection_area(inner, outer) / inner_area


def _point_on_segment(
    p: dict[str, float],
    a: dict[str, float],
    b: dict[str, float],
    eps: float = 1e-9,
) -> bool:
    dx = b["x"] - a["x"]
    dy = b["y"] - a["y"]
    len_sq = dx * dx + dy * dy
    if len_sq <= eps * eps:
        return ((p["x"] - a["x"]) ** 2 + (p["y"] - a["y"]) ** 2) <= eps * eps
    t = ((p["x"] - a["x"]) * dx + (p["y"] - a["y"]) * dy) / len_sq
    if t < -eps or t > 1.0 + eps:
        return False
    t_clamped = min(1.0, max(0.0, t))
    proj_x = a["x"] + t_clamped * dx
    proj_y = a["y"] + t_clamped * dy
    return ((p["x"] - proj_x) ** 2 + (p["y"] - proj_y) ** 2) <= eps * eps


def point_in_polygon(
    point: dict[str, float],
    polygon: list[dict[str, float]],
) -> bool:
    if len(polygon) < 3:
        return False
    n = len(polygon)
    for i in range(n):
        if _point_on_segment(point, polygon[i - 1], polygon[i]):
            return True

    inside = False
    px, py = point["x"], point["y"]
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]["x"], polygon[i]["y"]
        xj, yj = polygon[j]["x"], polygon[j]["y"]
        if (yi > py) != (yj > py):
            intersect_x = ((xj - xi) * (py - yi)) / (yj - yi) + xi
            if px < intersect_x:
                inside = not inside
        j = i
    return inside


def is_point_in_risk_zone(
    point: dict[str, float],
    risk_zone: dict[str, Any] | None,
    frame_width: int,
    frame_height: int,
) -> bool:
    if not risk_zone or not risk_zone.get("enabled", True):
        return True
    pts = risk_zone.get("points") or []
    if len(pts) < 3:
        return True
    if risk_zone.get("normalized", True):
        poly = [{"x": p["x"] * frame_width, "y": p["y"] * frame_height} for p in pts]
    else:
        poly = [{"x": float(p["x"]), "y": float(p["y"])} for p in pts]
    return point_in_polygon(point, poly)


def unletterbox_bbox(bbox: dict[str, float], letterbox: dict[str, Any]) -> dict[str, float]:
    pad_x = letterbox["pad_x"]
    pad_y = letterbox["pad_y"]
    scale = letterbox["scale"]
    return clamp_bbox(
        {
            "x1": (bbox["x1"] - pad_x) / scale,
            "y1": (bbox["y1"] - pad_y) / scale,
            "x2": (bbox["x2"] - pad_x) / scale,
            "y2": (bbox["y2"] - pad_y) / scale,
        },
        letterbox["src_width"],
        letterbox["src_height"],
    )


def detect_output_format(
    shape: tuple[int, ...],
    num_classes: int,
    architecture: str = "auto",
) -> str:
    channels = 4 + num_classes
    if architecture == "yolov10":
        if (len(shape) == 3 and shape[0] == 1 and shape[2] == 6) or (
            len(shape) == 2 and shape[1] == 6
        ):
            return "end2end-nms-free"
        raise ValueError(f"Expected YOLOv10 [1, K, 6] or [K, 6], got {shape}")

    if len(shape) == 2 and shape[1] == 6:
        if architecture in {"yolov8", "yolo11"}:
            raise ValueError(f"Expected raw shape for {architecture}, got {shape}")
        return "end2end-nms-free"

    if len(shape) == 3 and shape[0] == 1:
        d1, d2 = shape[1], shape[2]
        if architecture in {"yolov8", "yolo11"}:
            if d1 == channels:
                return "raw-transposed"
            if d2 == channels:
                return "raw-row-major"
            raise ValueError(f"Unexpected {architecture} shape {shape} for C={num_classes}")

        if d2 == 6 and d1 != channels:
            return "end2end-nms-free"
        if d1 == channels:
            return "raw-transposed"
        if d2 == channels:
            return "raw-row-major"
        if d2 == 6:
            return "end2end-nms-free"

    raise ValueError(f"Unsupported YOLO output shape {shape} for C={num_classes}")


def apply_class_aware_nms(
    detections: list[dict[str, Any]],
    iou_threshold: float,
    max_detections: int,
) -> list[dict[str, Any]]:
    if not detections or max_detections <= 0:
        return []
    ordered = sorted(detections, key=lambda d: d["score"], reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        suppressed = any(
            ex["class_id"] == cand["class_id"]
            and compute_iou(ex["bbox"], cand["bbox"]) > iou_threshold
            for ex in kept
        )
        if not suppressed:
            kept.append(cand)
            if len(kept) >= max_detections:
                break
    return kept


def decode_yolo_output_np(
    output_tensor: np.ndarray,
    letterbox: dict[str, Any],
    architecture: str = "auto",
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    max_detections: int = 300,
    class_names: tuple[str, ...] = CONSTRUCTION_PPE_CLASSES,
) -> list[dict[str, Any]]:
    """
    Unified NumPy decoder supporting YOLOv8n/YOLO11n (`[1, 4+C, N]` or `[1, N, 4+C]`
    with class-aware NMS) and YOLOv10n (`[1, K, 6]` / `[K, 6]` NMS-free).
    """
    arr = np.asarray(output_tensor, dtype=np.float32)
    num_classes = len(class_names)
    fmt = detect_output_format(arr.shape, num_classes, architecture)

    if fmt == "end2end-nms-free":
        rows = arr[0] if arr.ndim == 3 else arr
        candidates: list[dict[str, Any]] = []
        for row in rows:
            x1, y1, x2, y2, score, raw_cid = (float(v) for v in row[:6])
            cid = round(raw_cid)
            if (
                not math.isfinite(score)
                or abs(raw_cid - cid) > 1e-3
                or cid < 0
                or cid >= num_classes
                or score < conf_threshold
                or x2 <= x1
                or y2 <= y1
            ):
                continue
            unboxed = unletterbox_bbox({"x1": x1, "y1": y1, "x2": x2, "y2": y2}, letterbox)
            if unboxed["x2"] > unboxed["x1"] and unboxed["y2"] > unboxed["y1"]:
                candidates.append(
                    {
                        "class_id": cid,
                        "class_name": class_names[cid],
                        "score": score,
                        "bbox": unboxed,
                    }
                )
        candidates.sort(key=lambda d: d["score"], reverse=True)
        return candidates[:max_detections]

    mat = arr[0].T if fmt == "raw-transposed" else arr[0]  # (N, 4+C)
    class_scores = mat[:, 4 : 4 + num_classes]
    best_cids = np.argmax(class_scores, axis=1)
    best_scores = class_scores[np.arange(mat.shape[0]), best_cids]
    mask = (best_scores >= conf_threshold) & (mat[:, 2] > 0.0) & (mat[:, 3] > 0.0)

    raw_cands: list[dict[str, Any]] = []
    for idx in np.flatnonzero(mask):
        cx, cy, w, h = (float(v) for v in mat[idx, :4])
        cid = int(best_cids[idx])
        score = float(best_scores[idx])
        raw_cands.append(
            {
                "class_id": cid,
                "class_name": class_names[cid],
                "score": score,
                "bbox": {
                    "x1": cx - w / 2.0,
                    "y1": cy - h / 2.0,
                    "x2": cx + w / 2.0,
                    "y2": cy + h / 2.0,
                },
            }
        )

    kept = apply_class_aware_nms(raw_cands, iou_threshold, max_detections)
    out: list[dict[str, Any]] = []
    for det in kept:
        unboxed = unletterbox_bbox(det["bbox"], letterbox)
        if unboxed["x2"] > unboxed["x1"] and unboxed["y2"] > unboxed["y1"]:
            out.append({**det, "bbox": unboxed})
    return out


@dataclass
class _Track:
    track_id: int
    bbox: dict[str, float]
    score: float
    vx: float
    vy: float
    state: str
    age_frames: int
    hits: int
    missed_frames: int
    first_seen_ms: float
    last_seen_ms: float
    last_cx: float
    last_cy: float


def _solve_iou_assignment(
    tracks: list[_Track],
    dets: list[dict[str, Any]],
    min_iou: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    num_rows = len(tracks)
    num_dets = len(dets)
    if num_rows == 0 or num_dets == 0:
        return [], list(range(num_rows)), list(range(num_dets))

    num_cols = num_dets + num_rows
    forbidden = 1e6
    dummy_cost = 2.0

    cost = np.full((num_rows, num_cols), dummy_cost, dtype=np.float64)
    for r, trk in enumerate(tracks):
        for c, det in enumerate(dets):
            iou = compute_iou(trk.bbox, det["bbox"])
            cost[r, c] = (1.0 - iou) if iou >= min_iou else forbidden

    u = np.zeros(num_rows + 1, dtype=np.float64)
    v = np.zeros(num_cols + 1, dtype=np.float64)
    p = np.zeros(num_cols + 1, dtype=np.int32)
    way = np.zeros(num_cols + 1, dtype=np.int32)

    for i in range(1, num_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(num_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(num_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            for j in range(1, num_cols + 1):
                if used[j]:
                    continue
                cur = float(cost[i0 - 1, j - 1] - u[i0] - v[j])
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = float(minv[j])
                    j1 = j
            for j in range(num_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = [-1] * num_rows
    for j in range(1, num_cols + 1):
        if p[j] > 0:
            row_to_col[p[j] - 1] = j - 1

    matched: list[tuple[int, int]] = []
    unmatched_rows: list[int] = []
    matched_cols: set[int] = set()
    for r, c in enumerate(row_to_col):
        if 0 <= c < num_dets and cost[r, c] < dummy_cost:
            matched.append((r, c))
            matched_cols.add(c)
        else:
            unmatched_rows.append(r)

    unmatched_cols = [c for c in range(num_dets) if c not in matched_cols]
    return matched, unmatched_rows, unmatched_cols


class ByteTrackLitePy:
    """Two-stage IoU multi-object tracker mirroring `mvp-pwa/src/engine/tracker.ts`."""

    def __init__(
        self,
        high_score_threshold: float = 0.50,
        low_score_threshold: float = 0.15,
        new_track_threshold: float = 0.55,
        match_iou_threshold: float = 0.30,
        second_stage_iou_threshold: float = 0.20,
        max_lost_ms: float = 1500.0,
        max_lost_frames: int = 45,
        velocity_alpha: float = 0.50,
        lost_velocity_damping: float = 0.85,
    ) -> None:
        self.high_score_threshold = high_score_threshold
        self.low_score_threshold = low_score_threshold
        self.new_track_threshold = new_track_threshold
        self.match_iou_threshold = match_iou_threshold
        self.second_stage_iou_threshold = second_stage_iou_threshold
        self.max_lost_ms = max_lost_ms
        self.max_lost_frames = max_lost_frames
        self.velocity_alpha = velocity_alpha
        self.lost_velocity_damping = lost_velocity_damping
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self._last_step_ms: float | None = None

    def update(self, person_dets: list[dict[str, Any]], timestamp_ms: float) -> list[_Track]:
        dt_sec = (
            0.0
            if self._last_step_ms is None
            else max(0.0, (timestamp_ms - self._last_step_ms) / 1000.0)
        )

        ordered = list(self._tracks.values())
        for trk in ordered:
            if dt_sec > 0.0:
                damping = self.lost_velocity_damping if trk.state == "lost" else 1.0
                trk.vx *= damping
                trk.vy *= damping
                dx = trk.vx * dt_sec
                dy = trk.vy * dt_sec
                w = bbox_width(trk.bbox)
                h = bbox_height(trk.bbox)
                nx1 = trk.bbox["x1"] + dx
                ny1 = trk.bbox["y1"] + dy
                trk.bbox = {"x1": nx1, "y1": ny1, "x2": nx1 + w, "y2": ny1 + h}
            trk.age_frames += 1

        high_dets = [d for d in person_dets if d["score"] >= self.high_score_threshold]
        low_dets = [
            d
            for d in person_dets
            if self.low_score_threshold <= d["score"] < self.high_score_threshold
        ]

        m1, un_rows1, un_cols1 = _solve_iou_assignment(
            ordered, high_dets, self.match_iou_threshold
        )
        matched_ids: set[int] = set()
        for r, c in m1:
            self._apply_match(ordered[r], high_dets[c], timestamp_ms)
            matched_ids.add(ordered[r].track_id)

        rem_tracked = [ordered[r] for r in un_rows1 if ordered[r].state == "tracked"]
        m2, _, _ = _solve_iou_assignment(
            rem_tracked, low_dets, self.second_stage_iou_threshold
        )
        for r, c in m2:
            self._apply_match(rem_tracked[r], low_dets[c], timestamp_ms)
            matched_ids.add(rem_tracked[r].track_id)

        for trk in ordered:
            if trk.track_id in matched_ids:
                continue
            trk.state = "lost"
            trk.missed_frames += 1
            if (timestamp_ms - trk.last_seen_ms) > self.max_lost_ms or (
                trk.missed_frames > self.max_lost_frames
            ):
                self._tracks.pop(trk.track_id, None)

        for c in un_cols1:
            det = high_dets[c]
            if det["score"] < self.new_track_threshold:
                continue
            ctr = bbox_center(det["bbox"])
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = _Track(
                track_id=tid,
                bbox=dict(det["bbox"]),
                score=float(det["score"]),
                vx=0.0,
                vy=0.0,
                state="tracked",
                age_frames=1,
                hits=1,
                missed_frames=0,
                first_seen_ms=timestamp_ms,
                last_seen_ms=timestamp_ms,
                last_cx=ctr["x"],
                last_cy=ctr["y"],
            )

        self._last_step_ms = timestamp_ms
        return sorted(
            (t for t in self._tracks.values() if t.state == "tracked"),
            key=lambda t: t.track_id,
        )

    def _apply_match(self, trk: _Track, det: dict[str, Any], timestamp_ms: float) -> None:
        ctr = bbox_center(det["bbox"])
        dt_since = max(0.0, (timestamp_ms - trk.last_seen_ms) / 1000.0)
        if dt_since > 0.0:
            alpha = self.velocity_alpha
            trk.vx = alpha * ((ctr["x"] - trk.last_cx) / dt_since) + (1.0 - alpha) * trk.vx
            trk.vy = alpha * ((ctr["y"] - trk.last_cy) / dt_since) + (1.0 - alpha) * trk.vy
        trk.bbox = dict(det["bbox"])
        trk.score = float(det["score"])
        trk.state = "tracked"
        trk.hits += 1
        trk.missed_frames = 0
        trk.last_seen_ms = timestamp_ms
        trk.last_cx = ctr["x"]
        trk.last_cy = ctr["y"]


def compute_anatomical_region_py(person_bbox: dict[str, float], item: str) -> dict[str, float]:
    w = bbox_width(person_bbox)
    h = bbox_height(person_bbox)
    spec = ANATOMICAL_FRACTIONS[item]
    return {
        "x1": person_bbox["x1"] - spec["left"] * w,
        "y1": person_bbox["y1"] + spec["top"] * h,
        "x2": person_bbox["x2"] + spec["right"] * w,
        "y2": (
            person_bbox["y2"] + spec["bottom"] * h
            if spec.get("relative_to_bottom")
            else person_bbox["y1"] + spec["bottom"] * h
        ),
    }


def _match_polarity_exclusive(
    tracks: list[_Track],
    regions: list[dict[str, float]],
    dets: list[dict[str, Any]],
    min_ioa: float,
    min_center_ioa: float,
) -> list[dict[str, Any] | None]:
    assigned: list[dict[str, Any] | None] = [None] * len(tracks)
    if not tracks or not dets:
        return assigned

    cands: list[tuple[float, float, int, int, int]] = []
    for t_idx, reg in enumerate(regions):
        reg_cx = (reg["x1"] + reg["x2"]) / 2.0
        half_w = max(1.0, (reg["x2"] - reg["x1"]) / 2.0)
        for d_idx, det in enumerate(dets):
            ioa = compute_ioa(det["bbox"], reg)
            ctr = bbox_center(det["bbox"])
            ctr_in = (
                reg["x1"] <= ctr["x"] <= reg["x2"] and reg["y1"] <= ctr["y"] <= reg["y2"]
            )
            if ioa < min_ioa and not (ctr_in and ioa >= min_center_ioa):
                continue
            horiz_dist = min(1.0, abs(ctr["x"] - reg_cx) / half_w)
            affinity = 0.7 * ioa + 0.3 * (1.0 - horiz_dist)
            cands.append((affinity, float(det["score"]), -tracks[t_idx].track_id, t_idx, d_idx))

    cands.sort(reverse=True)
    used_dets: set[int] = set()
    for _, _, _, t_idx, d_idx in cands:
        if d_idx in used_dets or assigned[t_idx] is not None:
            continue
        used_dets.add(d_idx)
        assigned[t_idx] = dets[d_idx]
    return assigned


def associate_ppe_to_workers_py(
    tracks: list[_Track],
    ppe_dets: list[dict[str, Any]],
    required_ppe: tuple[str, ...] | list[str] = DEFAULT_REQUIRED_PPE,
    risk_zone: dict[str, Any] | None = None,
    frame_width: int = 1280,
    frame_height: int = 720,
    min_ioa: float = 0.35,
    min_center_ioa: float = 0.20,
) -> list[dict[str, Any]]:
    by_class: dict[str, list[dict[str, Any]]] = {}
    for det in ppe_dets:
        by_class.setdefault(det["class_name"], []).append(det)

    per_track_status: list[dict[str, str]] = [{} for _ in tracks]
    for item in PPE_ITEM_TYPES:
        pair = PPE_CLASS_MAP[item]
        regions = [compute_anatomical_region_py(t.bbox, item) for t in tracks]
        pos_matches = _match_polarity_exclusive(
            tracks, regions, by_class.get(pair["positive"], []), min_ioa, min_center_ioa
        )
        neg_matches = _match_polarity_exclusive(
            tracks, regions, by_class.get(pair["negative"], []), min_ioa, min_center_ioa
        )
        for i in range(len(tracks)):
            pos, neg = pos_matches[i], neg_matches[i]
            if pos and neg:
                status = "present" if pos["score"] >= neg["score"] else "explicit_violation"
            elif pos:
                status = "present"
            elif neg:
                status = "explicit_violation"
            else:
                status = "missing"
            per_track_status[i][item] = status

    observations: list[dict[str, Any]] = []
    for idx, trk in enumerate(tracks):
        foot = bbox_foot_point(trk.bbox)
        in_zone = is_point_in_risk_zone(foot, risk_zone, frame_width, frame_height)
        statuses = per_track_status[idx]
        missing = [item for item in required_ppe if statuses[item] != "present"]
        observations.append(
            {
                "track_id": trk.track_id,
                "foot_point": foot,
                "in_risk_zone": in_zone,
                "missing_items": missing,
                "raw_non_compliant": in_zone and len(missing) > 0,
            }
        )
    return observations


@dataclass
class _HystState:
    track_id: int
    phase: str = "compliant"
    non_compliant_accum_ms: float = 0.0
    grace_elapsed_ms: float = 0.0
    in_grace: bool = False
    recovery_accum_ms: float = 0.0
    violation_started_at_ms: float | None = None
    violation_confirmed_at_ms: float | None = None
    last_eval_ms: float | None = None
    last_seen_ms: float = 0.0
    prev_raw_non_compliant: bool = False


class HysteresisEnginePy:
    """Per-worker Temporal Hysteresis state machine mirroring `hysteresis.ts`."""

    def __init__(
        self,
        confirm_duration_ms: float = 3000.0,
        grace_duration_ms: float = 400.0,
        recovery_duration_ms: float = 1000.0,
        stale_track_retention_ms: float = 10000.0,
        max_frame_gap_ms: float = 1000.0,
    ) -> None:
        self.confirm_duration_ms = confirm_duration_ms
        self.grace_duration_ms = grace_duration_ms
        self.recovery_duration_ms = recovery_duration_ms
        self.stale_track_retention_ms = stale_track_retention_ms
        self.max_frame_gap_ms = max_frame_gap_ms
        self._states: dict[int, _HystState] = {}
        self.raw_alert_triggers = 0
        self.confirmed_alert_triggers = 0
        self.raw_violation_frames = 0
        self.confirmed_violation_frames = 0

    def update(
        self,
        observations: list[dict[str, Any]],
        timestamp_ms: float,
    ) -> list[dict[str, Any]]:
        confirm_ms = max(0.0, float(self.confirm_duration_ms))
        eff_grace = 0.0 if confirm_ms <= 0.0 else max(0.0, float(self.grace_duration_ms))
        eff_rec = 0.0 if confirm_ms <= 0.0 else max(0.0, float(self.recovery_duration_ms))
        events: list[dict[str, Any]] = []

        for obs in observations:
            tid = obs["track_id"]
            st = self._states.get(tid)
            if st is None:
                st = _HystState(
                    track_id=tid,
                    phase="compliant" if obs["in_risk_zone"] else "outside_zone",
                    last_seen_ms=timestamp_ms,
                )
                self._states[tid] = st

            dt_ms = (
                0.0
                if st.last_eval_ms is None
                else min(max(0.0, timestamp_ms - st.last_eval_ms), self.max_frame_gap_ms)
            )

            raw_nc = bool(obs["raw_non_compliant"])
            if raw_nc:
                self.raw_violation_frames += 1
                if not st.prev_raw_non_compliant:
                    self.raw_alert_triggers += 1
            st.prev_raw_non_compliant = raw_nc
            st.last_eval_ms = timestamp_ms
            st.last_seen_ms = timestamp_ms

            if not obs["in_risk_zone"]:
                if st.phase in {"confirmed_violation", "recovering"}:
                    events.append(
                        {
                            "track_id": tid,
                            "type": "recovered",
                            "timestamp_ms": timestamp_ms,
                            "detection_delay_ms": None,
                        }
                    )
                self._clear(st)
                st.phase = "outside_zone"
            else:
                if st.phase == "outside_zone":
                    st.phase = "compliant"
                self._step_in_zone(
                    st, obs, dt_ms, timestamp_ms, confirm_ms, eff_grace, eff_rec, events
                )

            if st.phase in {"confirmed_violation", "recovering"}:
                self.confirmed_violation_frames += 1

        stale = [
            tid
            for tid, st in self._states.items()
            if (timestamp_ms - st.last_seen_ms) > self.stale_track_retention_ms
        ]
        for tid in stale:
            del self._states[tid]

        return events

    def _step_in_zone(
        self,
        st: _HystState,
        obs: dict[str, Any],
        dt_ms: float,
        timestamp_ms: float,
        confirm_ms: float,
        eff_grace: float,
        eff_rec: float,
        events: list[dict[str, Any]],
    ) -> None:
        raw_nc = bool(obs["raw_non_compliant"])
        if st.phase == "compliant":
            if not raw_nc:
                return
            st.violation_started_at_ms = timestamp_ms
            st.non_compliant_accum_ms = 0.0
            st.grace_elapsed_ms = 0.0
            st.in_grace = False
            st.recovery_accum_ms = 0.0
            if confirm_ms <= 0.0:
                self._confirm(st, obs, timestamp_ms, events)
            else:
                st.phase = "pending_violation"
        elif st.phase == "pending_violation":
            if raw_nc:
                st.in_grace = False
                st.grace_elapsed_ms = 0.0
                st.non_compliant_accum_ms += dt_ms
                if st.non_compliant_accum_ms >= confirm_ms:
                    self._confirm(st, obs, timestamp_ms, events)
                return
            if eff_grace <= 0.0:
                self._clear(st)
                st.phase = "compliant"
                return
            if not st.in_grace:
                st.in_grace = True
                st.grace_elapsed_ms = 0.0
            else:
                st.grace_elapsed_ms += dt_ms
            if st.grace_elapsed_ms >= eff_grace:
                self._clear(st)
                st.phase = "compliant"
        elif st.phase == "confirmed_violation":
            if raw_nc:
                return
            if eff_rec <= 0.0:
                self._clear(st)
                st.phase = "compliant"
                events.append(
                    {
                        "track_id": st.track_id,
                        "type": "recovered",
                        "timestamp_ms": timestamp_ms,
                        "detection_delay_ms": None,
                    }
                )
            else:
                st.phase = "recovering"
                st.recovery_accum_ms = 0.0
        elif st.phase == "recovering":
            if raw_nc:
                st.phase = "confirmed_violation"
                st.recovery_accum_ms = 0.0
                return
            st.recovery_accum_ms += dt_ms
            if st.recovery_accum_ms >= eff_rec:
                self._clear(st)
                st.phase = "compliant"
                events.append(
                    {
                        "track_id": st.track_id,
                        "type": "recovered",
                        "timestamp_ms": timestamp_ms,
                        "detection_delay_ms": None,
                    }
                )

    def _confirm(
        self,
        st: _HystState,
        obs: dict[str, Any],
        timestamp_ms: float,
        events: list[dict[str, Any]],
    ) -> None:
        st.phase = "confirmed_violation"
        st.violation_confirmed_at_ms = timestamp_ms
        st.in_grace = False
        st.grace_elapsed_ms = 0.0
        st.recovery_accum_ms = 0.0
        self.confirmed_alert_triggers += 1
        delay = (
            max(0.0, timestamp_ms - st.violation_started_at_ms)
            if st.violation_started_at_ms is not None
            else 0.0
        )
        events.append(
            {
                "track_id": st.track_id,
                "type": "confirmed_violation",
                "timestamp_ms": timestamp_ms,
                "missing_items": list(obs["missing_items"]),
                "detection_delay_ms": delay,
            }
        )

    def _clear(self, st: _HystState) -> None:
        st.non_compliant_accum_ms = 0.0
        st.grace_elapsed_ms = 0.0
        st.in_grace = False
        st.recovery_accum_ms = 0.0
        st.violation_started_at_ms = None
        st.violation_confirmed_at_ms = None


def _run_single_threshold(
    recorded_frames: list[dict[str, Any]],
    threshold_ms: float,
    required_ppe: tuple[str, ...] | list[str],
    risk_zone: dict[str, Any] | None,
    grace_duration_ms: float,
    recovery_duration_ms: float,
) -> dict[str, Any]:
    tracker = ByteTrackLitePy()
    hyst = HysteresisEnginePy(
        confirm_duration_ms=threshold_ms,
        grace_duration_ms=grace_duration_ms,
        recovery_duration_ms=recovery_duration_ms,
    )
    person_cid = CONSTRUCTION_PPE_CLASS_IDS["Person"]
    confirmed_events: list[dict[str, Any]] = []

    for frame in recorded_frames:
        dets = frame["detections"]
        persons = [
            d for d in dets if d.get("class_id") == person_cid or d.get("class_name") == "Person"
        ]
        ppe = [
            d for d in dets if not (d.get("class_id") == person_cid or d.get("class_name") == "Person")
        ]
        tracks = tracker.update(persons, float(frame["timestamp_ms"]))
        obs = associate_ppe_to_workers_py(
            tracks,
            ppe,
            required_ppe=required_ppe,
            risk_zone=risk_zone,
            frame_width=int(frame["frame_width"]),
            frame_height=int(frame["frame_height"]),
        )
        evts = hyst.update(obs, float(frame["timestamp_ms"]))
        for evt in evts:
            if evt["type"] == "confirmed_violation":
                confirmed_events.append(evt)

    return {
        "threshold_ms": float(threshold_ms),
        "raw_alert_triggers": hyst.raw_alert_triggers,
        "confirmed_alert_triggers": hyst.confirmed_alert_triggers,
        "raw_violation_frames": hyst.raw_violation_frames,
        "confirmed_violation_frames": hyst.confirmed_violation_frames,
        "confirmed_events": confirmed_events,
    }


def evaluate_temporal_sweep(
    recorded_frames: list[dict[str, Any]],
    thresholds_ms: list[float] | tuple[float, ...] = (0, 500, 1000, 2000, 3000, 4000, 5000),
    required_ppe: tuple[str, ...] | list[str] = DEFAULT_REQUIRED_PPE,
    risk_zone: dict[str, Any] | None = None,
    ground_truth: dict[str, Any] | None = None,
    grace_duration_ms: float = 400.0,
    recovery_duration_ms: float = 1000.0,
) -> list[dict[str, Any]]:
    """
    Runs Temporal Hysteresis ablation across `thresholds_ms` over recorded detections,
    computing false-alert suppression rate and detection delay (with optional GT).
    """
    true_windows = (ground_truth or {}).get("true_violations") or []

    def _classify_events(evts: list[dict[str, Any]]) -> tuple[int, int, list[float]]:
        if not true_windows:
            delays = [
                float(e["detection_delay_ms"])
                for e in evts
                if e.get("detection_delay_ms") is not None
            ]
            return 0, 0, delays

        matched_windows: set[int] = set()
        false_cnt = 0
        delays: list[float] = []
        for evt in evts:
            ts = float(evt["timestamp_ms"])
            hit_idx: int | None = None
            for w_idx, win in enumerate(true_windows):
                if w_idx in matched_windows:
                    continue
                if float(win["start_ms"]) <= ts <= float(win["end_ms"]):
                    hit_idx = w_idx
                    break
            if hit_idx is not None:
                matched_windows.add(hit_idx)
                delays.append(max(0.0, ts - float(true_windows[hit_idx]["start_ms"])))
            else:
                false_cnt += 1
        return len(matched_windows), false_cnt, delays

    baseline_run = _run_single_threshold(
        recorded_frames, 0.0, required_ppe, risk_zone, grace_duration_ms, recovery_duration_ms
    )
    _, baseline_false_alerts, _ = _classify_events(baseline_run["confirmed_events"])

    rows: list[dict[str, Any]] = []
    for t_ms in thresholds_ms:
        res = (
            baseline_run
            if float(t_ms) == 0.0
            else _run_single_threshold(
                recorded_frames,
                float(t_ms),
                required_ppe,
                risk_zone,
                grace_duration_ms,
                recovery_duration_ms,
            )
        )
        true_det, false_cnt, delays = _classify_events(res["confirmed_events"])

        raw_triggers = res["raw_alert_triggers"]
        conf_triggers = res["confirmed_alert_triggers"]
        alert_reduction_rate = (
            min(1.0, max(0.0, (raw_triggers - conf_triggers) / raw_triggers))
            if raw_triggers > 0
            else 0.0
        )

        if true_windows:
            false_suppression = (
                min(1.0, max(0.0, (baseline_false_alerts - false_cnt) / baseline_false_alerts))
                if baseline_false_alerts > 0
                else 0.0
            )
            missed_true = len(true_windows) - true_det
        else:
            false_suppression = alert_reduction_rate
            missed_true = None

        mean_delay = sum(delays) / len(delays) if delays else None
        p95_delay = float(np.percentile(delays, 95)) if delays else None

        rows.append(
            {
                "threshold_ms": int(round(float(t_ms))),
                "threshold_s": round(float(t_ms) / 1000.0, 2),
                "raw_alert_triggers": raw_triggers,
                "confirmed_alert_triggers": conf_triggers,
                "false_alerts": false_cnt if true_windows else None,
                "true_violations_detected": true_det if true_windows else None,
                "missed_true_violations": missed_true,
                "false_alert_suppression_rate": round(false_suppression, 4),
                "alert_reduction_rate": round(alert_reduction_rate, 4),
                "mean_detection_delay_ms": round(mean_delay, 2) if mean_delay is not None else None,
                "p95_detection_delay_ms": round(p95_delay, 2) if p95_delay is not None else None,
                "raw_violation_frames": res["raw_violation_frames"],
                "confirmed_violation_frames": res["confirmed_violation_frames"],
            }
        )

    return rows


def select_ort_providers() -> list[str]:
    """Selects optimal ONNX Runtime provider: CUDA (Colab) -> DirectML (RX 7600) -> CPU."""
    import onnxruntime as ort  # type: ignore

    available = set(ort.get_available_providers())
    ordered: list[str] = []
    for candidate in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"):
        if candidate in available:
            ordered.append(candidate)
    return ordered or ["CPUExecutionProvider"]


def extract_detections_from_video(
    video_path: str | Path,
    onnx_path: str | Path,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    sample_fps: float | None = None,
    architecture: str = "auto",
) -> list[dict[str, Any]]:
    """Runs an ONNX YOLO model across frames of a recorded video for offline ablation."""
    import cv2  # type: ignore
    import onnxruntime as ort  # type: ignore

    providers = select_ort_providers()
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    inp = session.get_inputs()[0]
    out_name = session.get_outputs()[0].name
    input_size = int(inp.shape[2]) if len(inp.shape) >= 4 and isinstance(inp.shape[2], int) else 640
    is_fp16 = "float16" in str(inp.type).lower()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = 1 if not sample_fps or sample_fps <= 0 else max(1, round(native_fps / sample_fps))

    frames: list[dict[str, Any]] = []
    raw_idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if raw_idx % step != 0:
                raw_idx += 1
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            nchw, lb = preprocess_rgb_to_nchw(rgb, input_size=input_size)
            feed_tensor = nchw.astype(np.float16) if is_fp16 else nchw
            raw_out = session.run([out_name], {inp.name: feed_tensor})[0]
            dets = decode_yolo_output_np(
                raw_out,
                lb,
                architecture=architecture,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )
            frames.append(
                {
                    "frame_index": len(frames),
                    "timestamp_ms": round((raw_idx / native_fps) * 1000.0, 2),
                    "frame_width": int(w),
                    "frame_height": int(h),
                    "detections": dets,
                }
            )
            raw_idx += 1
    finally:
        cap.release()

    return frames


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline Temporal Hysteresis ablation evaluator (RQ2) for recorded detection JSONs "
            "or video + ONNX runs (CUDA in Colab or DirectML on RX 7600)."
        )
    )
    parser.add_argument("--detections-json", help="Pre-recorded detection frames JSON.")
    parser.add_argument("--video", help="Recorded video path (.mp4/.webm).")
    parser.add_argument("--onnx", help="ONNX model path (used with --video).")
    parser.add_argument("--ground-truth", help="Optional ground-truth violation intervals JSON.")
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0, 500, 1000, 2000, 3000, 4000, 5000],
    )
    parser.add_argument("--required-ppe", nargs="+", default=list(DEFAULT_REQUIRED_PPE))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--sample-fps", type=float, default=10.0)
    parser.add_argument("--architecture", default="auto")
    parser.add_argument("--output-dir", default="runs_ablation")
    parser.add_argument(
        "--save-detections",
        action="store_true",
        help="Persist extracted video detections JSON for fast re-sweeps.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.detections_json:
        raw_payload = json.loads(Path(args.detections_json).read_text(encoding="utf-8"))
        recorded_frames = (
            raw_payload["frames"] if isinstance(raw_payload, dict) else raw_payload
        )
    elif args.video and args.onnx:
        recorded_frames = extract_detections_from_video(
            args.video,
            args.onnx,
            conf_threshold=args.conf,
            sample_fps=args.sample_fps,
            architecture=args.architecture,
        )
    else:
        raise SystemExit("Provide either --detections-json or both --video and --onnx.")

    gt = (
        json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))
        if args.ground_truth
        else None
    )
    required_ppe = tuple((gt or {}).get("required_ppe") or args.required_ppe)
    risk_zone = (gt or {}).get("risk_zone")

    rows = evaluate_temporal_sweep(
        recorded_frames,
        thresholds_ms=args.thresholds,
        required_ppe=required_ppe,
        risk_zone=risk_zone,
        ground_truth=gt,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.save_detections and not args.detections_json:
        (out_dir / "recorded_detections.json").write_text(
            json.dumps({"frames": recorded_frames}, indent=2), encoding="utf-8"
        )

    csv_path = out_dir / "temporal_ablation_results.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if r[k] is None else r[k]) for k in fieldnames})

    json_path = out_dir / "temporal_ablation_results.json"
    json_path.write_text(
        json.dumps({"schema_version": "1.0.0", "results": rows}, indent=2),
        encoding="utf-8",
    )

    print(f"[Done] Saved temporal ablation CSV -> {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
