import { describe, expect, it } from 'vitest';
import {
  bboxArea,
  bboxCenter,
  bboxFootPoint,
  clampBBox,
  computeIoA,
  computeIoU,
  isPointInRiskZone,
  pointInPolygon,
  resolveRiskZonePoints,
  type RiskZone,
} from '../src/engine';

describe('geometry', () => {
  it('computes basic box metrics and foot point', () => {
    const box = { x1: 100, y1: 50, x2: 200, y2: 250 };
    expect(bboxArea(box)).toBe(20000);
    expect(bboxCenter(box)).toEqual({ x: 150, y: 150 });
    expect(bboxFootPoint(box)).toEqual({ x: 150, y: 250 });
    expect(bboxArea({ x1: 10, y1: 10, x2: 5, y2: 20 })).toBe(0);
  });

  it('clamps boxes within frame boundaries', () => {
    expect(clampBBox({ x1: -20, y1: -10, x2: 700, y2: 500 }, 640, 480)).toEqual({
      x1: 0,
      y1: 0,
      x2: 640,
      y2: 480,
    });
    expect(clampBBox({ x1: 700, y1: 500, x2: 720, y2: 520 }, 640, 480)).toEqual({
      x1: 640,
      y1: 480,
      x2: 640,
      y2: 480,
    });
  });

  it('computes IoU and IoA accurately including disjoint and zero-area boxes', () => {
    const a = { x1: 0, y1: 0, x2: 100, y2: 100 };
    const b = { x1: 50, y1: 0, x2: 150, y2: 100 };
    const disjoint = { x1: 200, y1: 200, x2: 300, y2: 300 };

    // Intersection = 50*100 = 5000, Union = 10000+10000-5000 = 15000
    expect(computeIoU(a, b)).toBeCloseTo(1 / 3, 6);
    expect(computeIoU(a, a)).toBe(1);
    expect(computeIoU(a, disjoint)).toBe(0);

    const inner = { x1: 20, y1: 20, x2: 60, y2: 60 };
    expect(computeIoA(inner, a)).toBe(1);
    expect(computeIoA(inner, b)).toBeCloseTo(0.25, 6);
    expect(computeIoA({ x1: 10, y1: 10, x2: 10, y2: 50 }, a)).toBe(0);
  });

  it('checks point-in-polygon for interior, exterior, edges, concave shapes, and degenerate inputs', () => {
    const square = [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ];
    expect(pointInPolygon({ x: 5, y: 5 }, square)).toBe(true);
    expect(pointInPolygon({ x: 0, y: 5 }, square)).toBe(true); // on boundary edge
    expect(pointInPolygon({ x: 10, y: 10 }, square)).toBe(true); // on vertex
    expect(pointInPolygon({ x: 11, y: 5 }, square)).toBe(false);

    // Concave U-shape polygon
    const concaveU = [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 7, y: 10 },
      { x: 7, y: 4 },
      { x: 3, y: 4 },
      { x: 3, y: 10 },
      { x: 0, y: 10 },
    ];
    expect(pointInPolygon({ x: 5, y: 8 }, concaveU)).toBe(false); // inside the notch
    expect(pointInPolygon({ x: 1.5, y: 8 }, concaveU)).toBe(true);
    expect(pointInPolygon({ x: 5, y: 2 }, concaveU)).toBe(true);

    // Degenerate polygon
    expect(pointInPolygon({ x: 1, y: 1 }, [{ x: 0, y: 0 }, { x: 2, y: 2 }])).toBe(
      false,
    );
  });

  it('resolves normalized/pixel RiskZones and defaults to true when disabled or unset', () => {
    const normalizedZone: RiskZone = {
      id: 'z1',
      name: 'Zone 1',
      enabled: true,
      normalized: true,
      points: [
        { x: 0.1, y: 0.2 },
        { x: 0.5, y: 0.2 },
        { x: 0.5, y: 0.8 },
        { x: 0.1, y: 0.8 },
      ],
    };

    expect(resolveRiskZonePoints(normalizedZone, 1000, 500)).toEqual([
      { x: 100, y: 100 },
      { x: 500, y: 100 },
      { x: 500, y: 400 },
      { x: 100, y: 400 },
    ]);

    expect(isPointInRiskZone({ x: 300, y: 250 }, normalizedZone, 1000, 500)).toBe(
      true,
    );
    expect(isPointInRiskZone({ x: 700, y: 250 }, normalizedZone, 1000, 500)).toBe(
      false,
    );

    const pixelZone: RiskZone = {
      id: 'z2',
      name: 'Pixel Zone',
      enabled: true,
      normalized: false,
      points: [
        { x: 0, y: 0 },
        { x: 100, y: 0 },
        { x: 100, y: 100 },
      ],
    };
    expect(isPointInRiskZone({ x: 50, y: 20 }, pixelZone, 1000, 500)).toBe(true);
    expect(isPointInRiskZone({ x: 150, y: 20 }, pixelZone, 1000, 500)).toBe(
      false,
    );

    expect(
      isPointInRiskZone(
        { x: 999, y: 499 },
        { ...normalizedZone, enabled: false },
        1000,
        500,
      ),
    ).toBe(true);
    expect(isPointInRiskZone({ x: 999, y: 499 }, null, 1000, 500)).toBe(true);
  });
});
