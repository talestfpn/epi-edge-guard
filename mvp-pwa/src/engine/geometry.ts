import type { BBox, Point2D, RiskZone } from './types';

/** Clamps a bounding box to `[0, width] x [0, height]` while preserving ordering. */
export function clampBBox(bbox: BBox, width: number, height: number): BBox {
  const maxW = Math.max(0, width);
  const maxH = Math.max(0, height);
  const x1 = Math.min(Math.max(0, bbox.x1), maxW);
  const y1 = Math.min(Math.max(0, bbox.y1), maxH);
  const x2 = Math.min(Math.max(x1, bbox.x2), maxW);
  const y2 = Math.min(Math.max(y1, bbox.y2), maxH);
  return { x1, y1, x2, y2 };
}

/** Returns the non-negative width of a bounding box. */
export function bboxWidth(bbox: BBox): number {
  return Math.max(0, bbox.x2 - bbox.x1);
}

/** Returns the non-negative height of a bounding box. */
export function bboxHeight(bbox: BBox): number {
  return Math.max(0, bbox.y2 - bbox.y1);
}

/** Returns the area of a bounding box (`0` if degenerate). */
export function bboxArea(bbox: BBox): number {
  return bboxWidth(bbox) * bboxHeight(bbox);
}

/** Returns the geometric center point of a bounding box. */
export function bboxCenter(bbox: BBox): Point2D {
  return {
    x: (bbox.x1 + bbox.x2) / 2,
    y: (bbox.y1 + bbox.y2) / 2,
  };
}

/**
 * Returns the ground-contact foot point `(centerX, y2)` used for Risk Zone geofencing.
 */
export function bboxFootPoint(bbox: BBox): Point2D {
  return {
    x: (bbox.x1 + bbox.x2) / 2,
    y: bbox.y2,
  };
}

function intersectionArea(a: BBox, b: BBox): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  if (ix2 <= ix1 || iy2 <= iy1) {
    return 0;
  }
  return (ix2 - ix1) * (iy2 - iy1);
}

/** Computes Intersection over Union (IoU) in `[0, 1]` (`0` when disjoint or empty). */
export function computeIoU(a: BBox, b: BBox): number {
  const inter = intersectionArea(a, b);
  if (inter <= 0) {
    return 0;
  }
  const union = bboxArea(a) + bboxArea(b) - inter;
  if (union <= 0) {
    return 0;
  }
  return inter / union;
}

/**
 * Computes Intersection over Area of `inner` (`Area(inner ∩ outer) / Area(inner)`).
 * Useful for measuring how much of a PPE box lies inside an anatomical region.
 */
export function computeIoA(inner: BBox, outer: BBox): number {
  const innerArea = bboxArea(inner);
  if (innerArea <= 0) {
    return 0;
  }
  return intersectionArea(inner, outer) / innerArea;
}

function isPointOnSegment(
  p: Point2D,
  a: Point2D,
  b: Point2D,
  epsilon = 1e-9,
): boolean {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;

  if (lenSq <= epsilon * epsilon) {
    const distSq = (p.x - a.x) * (p.x - a.x) + (p.y - a.y) * (p.y - a.y);
    return distSq <= epsilon * epsilon;
  }

  const t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / lenSq;
  if (t < -epsilon || t > 1 + epsilon) {
    return false;
  }

  const clampedT = Math.min(1, Math.max(0, t));
  const projX = a.x + clampedT * dx;
  const projY = a.y + clampedT * dy;
  const distSq = (p.x - projX) * (p.x - projX) + (p.y - projY) * (p.y - projY);
  return distSq <= epsilon * epsilon;
}

/**
 * Tests whether `point` lies inside or on the boundary of `polygon`.
 * Returns `false` for degenerate polygons with fewer than 3 vertices.
 */
export function pointInPolygon(point: Point2D, polygon: readonly Point2D[]): boolean {
  if (polygon.length < 3) {
    return false;
  }

  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    if (isPointOnSegment(point, polygon[j]!, polygon[i]!)) {
      return true;
    }
  }

  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i]!.x;
    const yi = polygon[i]!.y;
    const xj = polygon[j]!.x;
    const yj = polygon[j]!.y;

    const crossesY = (yi > point.y) !== (yj > point.y);
    if (crossesY) {
      const intersectX = ((xj - xi) * (point.y - yi)) / (yj - yi) + xi;
      if (point.x < intersectX) {
        inside = !inside;
      }
    }
  }

  return inside;
}

/** Converts a RiskZone polygon into pixel coordinates for a given frame resolution. */
export function resolveRiskZonePoints(
  zone: RiskZone,
  frameWidth: number,
  frameHeight: number,
): Point2D[] {
  if (!zone.normalized) {
    return zone.points.map((pt) => ({ x: pt.x, y: pt.y }));
  }
  return zone.points.map((pt) => ({
    x: pt.x * frameWidth,
    y: pt.y * frameHeight,
  }));
}

/**
 * Evaluates whether a point lies inside the active Risk Zone.
 * If no zone is configured, disabled, or has fewer than 3 vertices, returns `true`
 * so the whole frame is audited by default.
 */
export function isPointInRiskZone(
  point: Point2D,
  zone: RiskZone | null | undefined,
  frameWidth: number,
  frameHeight: number,
): boolean {
  if (!zone || !zone.enabled || zone.points.length < 3) {
    return true;
  }
  const polygon = resolveRiskZonePoints(zone, frameWidth, frameHeight);
  return pointInPolygon(point, polygon);
}
