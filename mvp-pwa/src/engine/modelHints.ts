import { CompliancePipeline } from './pipeline';
import { escapeCsvField } from './telemetry';
import type {
  Detection,
  ModelArchitecture,
  ModelPrecision,
  PipelineConfig,
} from './types';

export interface InferredModelHints {
  modelId: string;
  architecture: ModelArchitecture;
  precision: ModelPrecision;
  inputSize: number;
}

/**
 * Infers YOLO architecture, quantization precision, and input resolution hints
 * from an `.onnx` filename (e.g., `yolov10n_ppe_fp16_416.onnx`).
 */
export function inferModelHintsFromFilename(fileName: string): InferredModelHints {
  const baseName = fileName.split(/[\\/]/).pop() ?? fileName;
  const modelId = baseName.replace(/\.onnx$/i, '') || 'custom_model';
  const lower = baseName.toLowerCase();

  let architecture: ModelArchitecture = 'auto';
  if (/yolov10|(?:^|[_-])v10(?:[_-]|$)/.test(lower)) {
    architecture = 'yolov10';
  } else if (/yolo11|(?:^|[_-])v11(?:[_-]|$)/.test(lower)) {
    architecture = 'yolo11';
  } else if (/yolov8|(?:^|[_-])v8(?:[_-]|$)/.test(lower)) {
    architecture = 'yolov8';
  }

  let precision: ModelPrecision = 'fp32';
  if (/qint8|int8|quant/.test(lower)) {
    precision = 'int8';
  } else if (/fp16|half|(?:^|[_-])f16(?:[_.-]|$)/.test(lower)) {
    precision = 'fp16';
  }

  let inputSize = 640;
  if (/(?:^|[^0-9])416(?:[^0-9]|$)/.test(lower)) {
    inputSize = 416;
  } else if (/(?:^|[^0-9])320(?:[^0-9]|$)/.test(lower)) {
    inputSize = 320;
  }

  return {
    modelId,
    architecture,
    precision,
    inputSize,
  };
}

export interface RecordedDetectionFrame {
  frameIndex: number;
  timestampMs: number;
  frameWidth: number;
  frameHeight: number;
  detections: Detection[];
}

export interface RecordedAblationPoint {
  thresholdMs: number;
  rawAlertTriggers: number;
  confirmedAlertTriggers: number;
  rawViolationFrames: number;
  confirmedViolationFrames: number;
  alertReductionRate: number;
  meanDetectionDelayMs: number | null;
}

/**
 * Sweeps Temporal Hysteresis thresholds (`confirmDurationMs`) over real recorded
 * video detection frames without assuming synthetic ground-truth labels.
 */
export function runRecordedTemporalSweep(
  frames: readonly RecordedDetectionFrame[],
  thresholdsMs: readonly number[],
  baseConfig?: PipelineConfig,
): RecordedAblationPoint[] {
  return thresholdsMs.map((thresholdMs) => {
    const pipeline = new CompliancePipeline({
      ...baseConfig,
      hysteresis: {
        ...baseConfig?.hysteresis,
        confirmDurationMs: thresholdMs,
      },
    });

    let rawAlertTriggers = 0;
    let confirmedAlertTriggers = 0;
    let rawViolationFrames = 0;
    let confirmedViolationFrames = 0;
    const delays: number[] = [];

    for (const frame of frames) {
      const result = pipeline.processDetections(
        frame.detections,
        frame.frameWidth,
        frame.frameHeight,
        frame.timestampMs,
      );
      const { telemetry, events } = result.hysteresisStep;
      rawAlertTriggers = telemetry.rawAlertTriggersCumulative;
      confirmedAlertTriggers = telemetry.confirmedAlertTriggersCumulative;
      rawViolationFrames = telemetry.rawViolationFramesCumulative;
      confirmedViolationFrames = telemetry.confirmedViolationFramesCumulative;

      for (const evt of events) {
        if (evt.type === 'confirmed_violation' && evt.detectionDelayMs !== null) {
          delays.push(evt.detectionDelayMs);
        }
      }
    }

    const alertReductionRate =
      rawAlertTriggers > 0
        ? Math.min(
            1,
            Math.max(0, (rawAlertTriggers - confirmedAlertTriggers) / rawAlertTriggers),
          )
        : 0;

    const meanDetectionDelayMs =
      delays.length > 0
        ? delays.reduce((acc, v) => acc + v, 0) / delays.length
        : null;

    return {
      thresholdMs,
      rawAlertTriggers,
      confirmedAlertTriggers,
      rawViolationFrames,
      confirmedViolationFrames,
      alertReductionRate,
      meanDetectionDelayMs,
    };
  });
}

export const RECORDED_ABLATION_CSV_HEADER = [
  'threshold_ms',
  'threshold_s',
  'raw_alert_triggers',
  'confirmed_alert_triggers',
  'raw_violation_frames',
  'confirmed_violation_frames',
  'alert_reduction_rate',
  'mean_detection_delay_ms',
].join(',');

/** Serializes recorded temporal sweep metrics into RFC-4180 CSV. */
export function recordedAblationToCsv(
  points: readonly RecordedAblationPoint[],
): string {
  const lines = [RECORDED_ABLATION_CSV_HEADER];

  for (const pt of points) {
    const cols: Array<string | number | null> = [
      pt.thresholdMs,
      (pt.thresholdMs / 1000).toFixed(2),
      pt.rawAlertTriggers,
      pt.confirmedAlertTriggers,
      pt.rawViolationFrames,
      pt.confirmedViolationFrames,
      pt.alertReductionRate.toFixed(4),
      pt.meanDetectionDelayMs !== null ? pt.meanDetectionDelayMs.toFixed(2) : '',
    ];
    lines.push(cols.map(escapeCsvField).join(','));
  }

  return lines.join('\n');
}
