import { computeIoU } from './geometry';
import { unletterboxBBox } from './yoloPreprocess';
import {
  CONSTRUCTION_PPE_CLASSES,
  type DecodedOutputFormat,
  type Detection,
  type LetterboxInfo,
  type ModelArchitecture,
  type YoloDecodeOptions,
  type YoloDecodeResult,
} from './types';

/**
 * Detects whether an ONNX YOLO output tensor comes from a raw head (`[1, 4+C, N]`
 * or `[1, N, 4+C]` as in YOLOv8n/YOLO11n) or an end-to-end NMS-free head
 * (`[1, K, 6]` or `[K, 6]` as in YOLOv10n).
 */
export function detectOutputFormat(
  dims: readonly number[],
  numClasses: number,
  architecture: ModelArchitecture = 'auto',
): DecodedOutputFormat {
  if (numClasses <= 0) {
    throw new Error(`Invalid numClasses=${numClasses}; expected a positive integer.`);
  }

  const channels = 4 + numClasses;

  if (architecture === 'yolov10') {
    const isEnd2End3D = dims.length === 3 && dims[0] === 1 && dims[2] === 6;
    const isEnd2End2D = dims.length === 2 && dims[1] === 6;
    if (isEnd2End3D || isEnd2End2D) {
      return 'end2end-nms-free';
    }
    throw new Error(
      `Expected YOLOv10 end-to-end output shape [1, K, 6] or [K, 6], got [${dims.join(', ')}].`,
    );
  }

  if (dims.length === 2 && dims[1] === 6) {
    if (architecture === 'yolov8' || architecture === 'yolo11') {
      throw new Error(
        `Architecture ${architecture} expects raw [1, ${channels}, N] or [1, N, ${channels}] output, got [${dims.join(', ')}].`,
      );
    }
    return 'end2end-nms-free';
  }

  if (dims.length === 3 && dims[0] === 1) {
    const d1 = dims[1]!;
    const d2 = dims[2]!;

    if (architecture === 'yolov8' || architecture === 'yolo11') {
      if (d1 === channels) {
        return 'raw-transposed';
      }
      if (d2 === channels) {
        return 'raw-row-major';
      }
      throw new Error(
        `Unexpected ${architecture} output shape [${dims.join(', ')}] for ${numClasses} classes (expected 4+C=${channels}).`,
      );
    }

    if (d2 === 6 && d1 !== channels) {
      return 'end2end-nms-free';
    }
    if (d1 === channels) {
      return 'raw-transposed';
    }
    if (d2 === channels) {
      return 'raw-row-major';
    }
    if (d2 === 6) {
      return 'end2end-nms-free';
    }
  }

  throw new Error(
    `Unsupported YOLO output tensor shape [${dims.join(', ')}] for ${numClasses} classes (4+C=${channels}).`,
  );
}

/**
 * Performs class-aware Non-Maximum Suppression (NMS), keeping overlapping boxes
 * when they belong to different classes (e.g., `Person` overlapping `vest`).
 */
export function applyClassAwareNms(
  detections: readonly Detection[],
  iouThreshold: number,
  maxDetections: number,
): Detection[] {
  if (detections.length === 0 || maxDetections <= 0) {
    return [];
  }

  const sorted = [...detections].sort((a, b) => b.score - a.score);
  const kept: Detection[] = [];

  for (const candidate of sorted) {
    let suppressed = false;
    for (const existing of kept) {
      if (
        existing.classId === candidate.classId &&
        computeIoU(existing.bbox, candidate.bbox) > iouThreshold
      ) {
        suppressed = true;
        break;
      }
    }

    if (!suppressed) {
      kept.push(candidate);
      if (kept.length >= maxDetections) {
        break;
      }
    }
  }

  return kept;
}

function resolveThreshold(
  className: string,
  defaultThreshold: number,
  perClass?: Partial<Record<string, number>>,
): number {
  const custom = perClass?.[className];
  return custom !== undefined ? custom : defaultThreshold;
}

function decodeRawHead(
  data: Float32Array | readonly number[],
  dims: readonly number[],
  format: 'raw-transposed' | 'raw-row-major',
  classNames: readonly string[],
  confThreshold: number,
  iouThreshold: number,
  maxDetections: number,
  coordScale: number,
  classScoreThresholds: Partial<Record<string, number>> | undefined,
  letterbox: LetterboxInfo,
): YoloDecodeResult {
  const numClasses = classNames.length;
  const stride = 4 + numClasses;
  const isTransposed = format === 'raw-transposed';
  const numAnchors = isTransposed ? dims[2]! : dims[1]!;

  const expectedMinLen = numAnchors * stride;
  if (data.length < expectedMinLen) {
    throw new Error(
      `Tensor buffer length (${data.length}) is smaller than shape [${dims.join(', ')}] (${expectedMinLen}).`,
    );
  }

  const candidates: Detection[] = [];

  for (let i = 0; i < numAnchors; i++) {
    const readChannel = isTransposed
      ? (c: number) => data[c * numAnchors + i]!
      : (c: number) => data[i * stride + c]!;

    let bestClassId = -1;
    let bestScore = -Infinity;
    for (let c = 0; c < numClasses; c++) {
      const score = readChannel(4 + c);
      if (score > bestScore) {
        bestScore = score;
        bestClassId = c;
      }
    }

    if (bestClassId < 0) {
      continue;
    }

    const className = classNames[bestClassId]!;
    const threshold = resolveThreshold(className, confThreshold, classScoreThresholds);
    if (bestScore < threshold) {
      continue;
    }

    const cx = readChannel(0) * coordScale;
    const cy = readChannel(1) * coordScale;
    const w = readChannel(2) * coordScale;
    const h = readChannel(3) * coordScale;
    if (w <= 0 || h <= 0) {
      continue;
    }

    const halfW = w / 2;
    const halfH = h / 2;

    candidates.push({
      classId: bestClassId,
      className,
      score: bestScore,
      bbox: {
        x1: cx - halfW,
        y1: cy - halfH,
        x2: cx + halfW,
        y2: cy + halfH,
      },
    });
  }

  const nmsDetections = applyClassAwareNms(candidates, iouThreshold, maxDetections);
  const detections: Detection[] = [];
  for (const det of nmsDetections) {
    const bbox = unletterboxBBox(det.bbox, letterbox);
    if (bbox.x2 > bbox.x1 && bbox.y2 > bbox.y1) {
      detections.push({ ...det, bbox });
    }
  }

  return {
    format,
    nmsApplied: true,
    rawCandidateCount: candidates.length,
    detections,
  };
}

function decodeEnd2EndHead(
  data: Float32Array | readonly number[],
  dims: readonly number[],
  classNames: readonly string[],
  confThreshold: number,
  maxDetections: number,
  coordScale: number,
  classScoreThresholds: Partial<Record<string, number>> | undefined,
  letterbox: LetterboxInfo,
): YoloDecodeResult {
  const numClasses = classNames.length;
  const numRows = dims.length === 2 ? dims[0]! : dims[1]!;
  const expectedMinLen = numRows * 6;
  if (data.length < expectedMinLen) {
    throw new Error(
      `Tensor buffer length (${data.length}) is smaller than shape [${dims.join(', ')}] (${expectedMinLen}).`,
    );
  }

  const candidates: Detection[] = [];

  for (let i = 0; i < numRows; i++) {
    const base = i * 6;
    const x1 = data[base]! * coordScale;
    const y1 = data[base + 1]! * coordScale;
    const x2 = data[base + 2]! * coordScale;
    const y2 = data[base + 3]! * coordScale;
    const score = data[base + 4]!;
    const rawClassId = data[base + 5]!;
    const classId = Math.round(rawClassId);

    if (
      !Number.isFinite(score) ||
      Math.abs(rawClassId - classId) > 1e-3 ||
      classId < 0 ||
      classId >= numClasses
    ) {
      continue;
    }

    if (x2 <= x1 || y2 <= y1) {
      continue;
    }

    const className = classNames[classId]!;
    const threshold = resolveThreshold(className, confThreshold, classScoreThresholds);
    if (score < threshold) {
      continue;
    }

    candidates.push({
      classId,
      className,
      score,
      bbox: { x1, y1, x2, y2 },
    });
  }

  candidates.sort((a, b) => b.score - a.score);
  const limited = candidates.slice(0, Math.max(0, maxDetections));
  const detections: Detection[] = [];
  for (const det of limited) {
    const bbox = unletterboxBBox(det.bbox, letterbox);
    if (bbox.x2 > bbox.x1 && bbox.y2 > bbox.y1) {
      detections.push({ ...det, bbox });
    }
  }

  return {
    format: 'end2end-nms-free',
    nmsApplied: false,
    rawCandidateCount: candidates.length,
    detections,
  };
}

/**
 * Unified YOLO decoder supporting YOLOv8n/YOLO11n (`[1, 4+C, N]` or `[1, N, 4+C]` with
 * class-aware NMS) and YOLOv10n (`[1, K, 6]` / `[K, 6]` NMS-free), returning detections
 * unletterboxed to original frame pixel coordinates.
 */
export function decodeYoloOutput(
  data: Float32Array | readonly number[],
  dims: readonly number[],
  letterbox: LetterboxInfo,
  options?: YoloDecodeOptions,
): YoloDecodeResult {
  const classNames = options?.classNames ?? CONSTRUCTION_PPE_CLASSES;
  const confThreshold = options?.confThreshold ?? 0.25;
  const iouThreshold = options?.iouThreshold ?? 0.45;
  const maxDetections = options?.maxDetections ?? 300;
  const architecture = options?.architecture ?? 'auto';
  const coordScale = options?.coordinatesNormalized ? letterbox.inputSize : 1;

  const format = detectOutputFormat(dims, classNames.length, architecture);

  if (format === 'end2end-nms-free') {
    return decodeEnd2EndHead(
      data,
      dims,
      classNames,
      confThreshold,
      maxDetections,
      coordScale,
      options?.classScoreThresholds,
      letterbox,
    );
  }

  return decodeRawHead(
    data,
    dims,
    format,
    classNames,
    confThreshold,
    iouThreshold,
    maxDetections,
    coordScale,
    options?.classScoreThresholds,
    letterbox,
  );
}
