import { bboxHeight, clampBBox } from './geometry';
import type { AnonymizationOptions, AnonymizationResult, BBox } from './types';

/**
 * Computes the upper head/face bounding box for LGPD facial pixelation
 * from a tracked worker's bounding box, clamped to frame boundaries.
 */
export function computeFaceBlurRegion(
  personBBox: BBox,
  frameWidth: number,
  frameHeight: number,
  headRatio = 0.28,
): BBox {
  const ratio = Math.min(1, Math.max(0.05, headRatio));
  const h = bboxHeight(personBBox);
  return clampBBox(
    {
      x1: personBBox.x1,
      y1: personBBox.y1,
      x2: personBBox.x1 >= personBBox.x2 ? personBBox.x1 : personBBox.x2,
      y2: personBBox.y1 + h * ratio,
    },
    frameWidth,
    frameHeight,
  );
}

/**
 * Pixelates the specified bounding boxes in-place inside an RGBA buffer by
 * averaging RGB channels within `blockSize x blockSize` tiles while preserving
 * alpha and all pixels outside the target regions.
 */
export function pixelateRegionsInPlace(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  regions: readonly BBox[],
  blockSize = 12,
): AnonymizationResult {
  const expectedLength = width * height * 4;
  if (width < 0 || height < 0 || rgba.length < expectedLength) {
    throw new Error(
      `Invalid RGBA buffer for ${width}x${height}: expected at least ${expectedLength} bytes, got ${rgba.length}`,
    );
  }

  const step = Math.max(1, Math.round(blockSize));
  const t0 = performance.now();
  const appliedRegions: BBox[] = [];

  for (const rawRegion of regions) {
    const clamped = clampBBox(rawRegion, width, height);
    const rx1 = Math.floor(clamped.x1);
    const ry1 = Math.floor(clamped.y1);
    const rx2 = Math.ceil(clamped.x2);
    const ry2 = Math.ceil(clamped.y2);

    if (rx2 <= rx1 || ry2 <= ry1) {
      continue;
    }

    appliedRegions.push({ x1: rx1, y1: ry1, x2: rx2, y2: ry2 });

    for (let by = ry1; by < ry2; by += step) {
      const yEnd = Math.min(ry2, by + step);
      for (let bx = rx1; bx < rx2; bx += step) {
        const xEnd = Math.min(rx2, bx + step);
        let sumR = 0;
        let sumG = 0;
        let sumB = 0;
        let count = 0;

        for (let y = by; y < yEnd; y++) {
          const rowOffset = y * width;
          for (let x = bx; x < xEnd; x++) {
            const idx = (rowOffset + x) * 4;
            sumR += rgba[idx]!;
            sumG += rgba[idx + 1]!;
            sumB += rgba[idx + 2]!;
            count += 1;
          }
        }

        if (count === 0) {
          continue;
        }

        const avgR = Math.round(sumR / count);
        const avgG = Math.round(sumG / count);
        const avgB = Math.round(sumB / count);

        for (let y = by; y < yEnd; y++) {
          const rowOffset = y * width;
          for (let x = bx; x < xEnd; x++) {
            const idx = (rowOffset + x) * 4;
            rgba[idx] = avgR;
            rgba[idx + 1] = avgG;
            rgba[idx + 2] = avgB;
          }
        }
      }
    }
  }

  const durationMs = Math.max(0, performance.now() - t0);
  return {
    regionsCount: appliedRegions.length,
    regions: appliedRegions,
    durationMs,
  };
}

/**
 * Applies LGPD on-device facial pixelation across all worker bounding boxes
 * in an RGBA frame buffer before exporting inspection snapshots.
 */
export function anonymizeWorkersInImageData(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  personBBoxes: readonly BBox[],
  options?: AnonymizationOptions,
): AnonymizationResult {
  const headRatio = options?.headRatio ?? 0.28;
  const blockSize = options?.blockSize ?? 12;
  const regions = personBBoxes.map((bbox) =>
    computeFaceBlurRegion(bbox, width, height, headRatio),
  );
  return pixelateRegionsInPlace(rgba, width, height, regions, blockSize);
}
