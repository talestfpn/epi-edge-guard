import { describe, expect, it } from 'vitest';
import {
  BENCHMARK_CSV_HEADER,
  anonymizeWorkersInImageData,
  benchmarkExportToCsvRow,
  buildBenchmarkExport,
  computeFaceBlurRegion,
  computeLatencySummary,
  computePercentile,
} from '../src/engine';

describe('privacy (LGPD) & telemetry', () => {
  it('pixelates facial regions uniformly while preserving outside pixels bit-for-bit', () => {
    const width = 40;
    const height = 40;
    const rgba = new Uint8ClampedArray(width * height * 4);

    // Deterministic patterned image
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        rgba[idx] = (x * 7 + y * 3) % 256;
        rgba[idx + 1] = (x * 11 + y * 5) % 256;
        rgba[idx + 2] = (x * 13 + y * 2) % 256;
        rgba[idx + 3] = 255;
      }
    }
    const original = new Uint8ClampedArray(rgba);

    const personBox = { x1: 10, y1: 4, x2: 30, y2: 34 }; // H=30 -> headRatio=0.3 -> y2=13
    const expectedRegion = computeFaceBlurRegion(personBox, width, height, 0.3);
    expect(expectedRegion).toEqual({ x1: 10, y1: 4, x2: 30, y2: 13 });

    const res = anonymizeWorkersInImageData(rgba, width, height, [personBox], {
      headRatio: 0.3,
      blockSize: 5,
    });
    expect(res.regionsCount).toBe(1);
    expect(res.durationMs).toBeGreaterThanOrEqual(0);

    // Pixels inside first 5x5 tile [10..14] x [4..8] must share the exact same RGB
    const refIdx = (4 * width + 10) * 4;
    for (let y = 4; y < 9; y++) {
      for (let x = 10; x < 15; x++) {
        const idx = (y * width + x) * 4;
        expect(rgba[idx]).toBe(rgba[refIdx]);
        expect(rgba[idx + 1]).toBe(rgba[refIdx + 1]);
        expect(rgba[idx + 2]).toBe(rgba[refIdx + 2]);
        expect(rgba[idx + 3]).toBe(255);
      }
    }

    // Pixels strictly outside face region must remain identical
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const inside = x >= 10 && x < 30 && y >= 4 && y < 13;
        if (inside) {
          continue;
        }
        const idx = (y * width + x) * 4;
        expect(rgba[idx]).toBe(original[idx]);
        expect(rgba[idx + 1]).toBe(original[idx + 1]);
        expect(rgba[idx + 2]).toBe(original[idx + 2]);
        expect(rgba[idx + 3]).toBe(original[idx + 3]);
      }
    }
  });

  it('computes latency percentiles, std, FPS, and handles empty samples', () => {
    expect(computePercentile([], 95)).toBe(0);
    expect(computeLatencySummary([])).toEqual({
      count: 0,
      minMs: 0,
      maxMs: 0,
      meanMs: 0,
      stdMs: 0,
      p50Ms: 0,
      p95Ms: 0,
      p99Ms: 0,
      fpsFromMean: 0,
      fpsFromP50: 0,
    });

    const summary = computeLatencySummary([10, 20, 30, 40, 50]);
    expect(summary.count).toBe(5);
    expect(summary.minMs).toBe(10);
    expect(summary.maxMs).toBe(50);
    expect(summary.meanMs).toBe(30);
    expect(summary.p50Ms).toBe(30);
    expect(summary.p95Ms).toBeCloseTo(48, 5);
    expect(summary.p99Ms).toBeCloseTo(49.6, 5);
    expect(summary.stdMs).toBeCloseTo(Math.sqrt(250), 5);
    expect(summary.fpsFromMean).toBeCloseTo(1000 / 30, 5);
    expect(summary.fpsFromP50).toBeCloseTo(1000 / 30, 5);
  });

  it('builds benchmark JSON payload and matching CSV row', () => {
    const payload = buildBenchmarkExport({
      modelId: 'yolo11n_ppe_640_fp16',
      architecture: 'yolo11',
      precision: 'fp16',
      inputSize: 640,
      backend: 'webgpu',
      warmupRuns: 10,
      samplesMs: [12, 14, 16, 18, 20],
      anonymizationOverheadMs: [0.8, 1.0, 1.2],
      device: {
        userAgent: 'Mozilla/5.0 (Linux; Android 14)',
        hardwareConcurrency: 8,
        deviceMemoryGb: 8,
        crossOriginIsolated: true,
      },
      notes: 'Synthetic unit test payload',
      recordedAtIso: '2026-12-04T19:00:00.000Z',
    });

    expect(payload.schemaVersion).toBe('1.0.0');
    expect(payload.latency.p50Ms).toBe(16);
    expect(payload.anonymizationOverhead?.meanMs).toBeCloseTo(1.0, 5);

    const headerCols = BENCHMARK_CSV_HEADER.split(',');
    const row = benchmarkExportToCsvRow(payload);
    const rowCols = row.split(',');
    expect(rowCols).toHaveLength(headerCols.length);
    expect(row).toContain('yolo11n_ppe_640_fp16');
    expect(row).toContain('webgpu');
  });
});
