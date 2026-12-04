import type {
  BenchmarkExportInput,
  BenchmarkExportPayload,
  LatencySummary,
} from './types';

/**
 * Computes a linear-interpolated percentile (`percentile` in `[0, 100]`)
 * from an already ascending-sorted array of numeric values.
 */
export function computePercentile(
  sortedValues: readonly number[],
  percentile: number,
): number {
  if (!Number.isFinite(percentile)) {
    throw new Error(`Invalid percentile: ${percentile}`);
  }
  if (sortedValues.length === 0) {
    return 0;
  }

  const p = Math.min(100, Math.max(0, percentile));
  const index = (p / 100) * (sortedValues.length - 1);
  const lower = Math.floor(index);
  const upper = Math.ceil(index);

  if (lower === upper) {
    return sortedValues[lower]!;
  }

  const weight = index - lower;
  return (
    sortedValues[lower]! + (sortedValues[upper]! - sortedValues[lower]!) * weight
  );
}

/**
 * Summarizes raw latency samples (in milliseconds) into distribution percentiles,
 * sample standard deviation, and derived throughput (`FPS`).
 */
export function computeLatencySummary(samplesMs: readonly number[]): LatencySummary {
  const finiteSamples = samplesMs.filter((v) => Number.isFinite(v) && v >= 0);
  const count = finiteSamples.length;

  if (count === 0) {
    return {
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
    };
  }

  const sorted = [...finiteSamples].sort((a, b) => a - b);
  let sum = 0;
  for (const v of sorted) {
    sum += v;
  }
  const meanMs = sum / count;

  let sqDiffSum = 0;
  for (const v of sorted) {
    const diff = v - meanMs;
    sqDiffSum += diff * diff;
  }
  const stdMs = count > 1 ? Math.sqrt(sqDiffSum / (count - 1)) : 0;

  const p50Ms = computePercentile(sorted, 50);
  const p95Ms = computePercentile(sorted, 95);
  const p99Ms = computePercentile(sorted, 99);

  return {
    count,
    minMs: sorted[0]!,
    maxMs: sorted[count - 1]!,
    meanMs,
    stdMs,
    p50Ms,
    p95Ms,
    p99Ms,
    fpsFromMean: meanMs > 0 ? 1000 / meanMs : 0,
    fpsFromP50: p50Ms > 0 ? 1000 / p50Ms : 0,
  };
}

/**
 * Builds the versioned JSON payload exported by the PWA Lab/Benchmark mode
 * for direct consumption by the paper's Python analysis scripts.
 */
export function buildBenchmarkExport(
  input: BenchmarkExportInput,
): BenchmarkExportPayload {
  const cleanSamples = input.samplesMs.filter((v) => Number.isFinite(v) && v >= 0);
  const latency = computeLatencySummary(cleanSamples);
  const anonymizationOverhead =
    input.anonymizationOverheadMs && input.anonymizationOverheadMs.length > 0
      ? computeLatencySummary(input.anonymizationOverheadMs)
      : null;

  return {
    schemaVersion: '1.0.0',
    recordedAtIso: input.recordedAtIso ?? new Date().toISOString(),
    modelId: input.modelId,
    architecture: input.architecture,
    precision: input.precision,
    inputSize: input.inputSize,
    backend: input.backend,
    warmupRuns: input.warmupRuns,
    device: { ...input.device },
    latency,
    anonymizationOverhead,
    samplesMs: cleanSamples,
    notes: input.notes ?? '',
  };
}

export const BENCHMARK_CSV_HEADER = [
  'schema_version',
  'recorded_at_iso',
  'model_id',
  'architecture',
  'precision',
  'input_size',
  'backend',
  'warmup_runs',
  'runs',
  'min_ms',
  'mean_ms',
  'std_ms',
  'p50_ms',
  'p95_ms',
  'p99_ms',
  'max_ms',
  'fps_mean',
  'fps_p50',
  'anon_mean_ms',
  'anon_p95_ms',
  'cross_origin_isolated',
  'hardware_concurrency',
  'device_memory_gb',
  'user_agent',
  'notes',
].join(',');

/** Escapes a single CSV field according to RFC 4180. */
export function escapeCsvField(
  value: string | number | boolean | null | undefined,
): string {
  if (value === null || value === undefined) {
    return '';
  }
  const str = String(value);
  if (str.includes(',') || str.includes('"') || str.includes('\n') || str.includes('\r')) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Formats a `BenchmarkExportPayload` as a single RFC-4180 CSV row. */
export function benchmarkExportToCsvRow(payload: BenchmarkExportPayload): string {
  const cols: Array<string | number | boolean | null> = [
    payload.schemaVersion,
    payload.recordedAtIso,
    payload.modelId,
    payload.architecture,
    payload.precision,
    payload.inputSize,
    payload.backend,
    payload.warmupRuns,
    payload.latency.count,
    payload.latency.minMs.toFixed(3),
    payload.latency.meanMs.toFixed(3),
    payload.latency.stdMs.toFixed(3),
    payload.latency.p50Ms.toFixed(3),
    payload.latency.p95Ms.toFixed(3),
    payload.latency.p99Ms.toFixed(3),
    payload.latency.maxMs.toFixed(3),
    payload.latency.fpsFromMean.toFixed(2),
    payload.latency.fpsFromP50.toFixed(2),
    payload.anonymizationOverhead
      ? payload.anonymizationOverhead.meanMs.toFixed(3)
      : '',
    payload.anonymizationOverhead
      ? payload.anonymizationOverhead.p95Ms.toFixed(3)
      : '',
    payload.device.crossOriginIsolated,
    payload.device.hardwareConcurrency,
    payload.device.deviceMemoryGb,
    payload.device.userAgent,
    payload.notes,
  ];

  return cols.map(escapeCsvField).join(',');
}
