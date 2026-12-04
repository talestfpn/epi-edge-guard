import { CompliancePipeline } from './pipeline';
import {
  CONSTRUCTION_PPE_CLASS_IDS,
  type BBox,
  type Detection,
  type PipelineConfig,
  type RiskZone,
  type SimulatedFrame,
  type TemporalAblationPoint,
} from './types';

export interface DeterministicScenarioOptions {
  fps?: number;
  durationSec?: number;
  frameWidth?: number;
  frameHeight?: number;
}

/**
 * Returns the default normalized Risk Zone covering the active left/central
 * construction work area while leaving the right walkway outside the zone.
 */
export function createDefaultRiskZone(): RiskZone {
  return {
    id: 'default-risk-zone',
    name: 'Active Construction Zone',
    enabled: true,
    normalized: true,
    points: [
      { x: 0.05, y: 0.25 },
      { x: 0.68, y: 0.25 },
      { x: 0.68, y: 0.95 },
      { x: 0.05, y: 0.95 },
    ],
  };
}

function makeDet(
  className: keyof typeof CONSTRUCTION_PPE_CLASS_IDS,
  score: number,
  bbox: BBox,
): Detection {
  return {
    classId: CONSTRUCTION_PPE_CLASS_IDS[className],
    className,
    score,
    bbox,
  };
}

function isInAnyWindow(
  timestampMs: number,
  windows: readonly (readonly [number, number])[],
): boolean {
  for (const [startMs, endMs] of windows) {
    if (timestampMs >= startMs && timestampMs <= endMs) {
      return true;
    }
  }
  return false;
}

/**
 * Generates a deterministic synthetic scenario for verifying tracking,
 * spatial association, Risk Zone geofencing, and Temporal Hysteresis logic:
 * - Worker A (in zone): compliant throughout, with three 200 ms helmet flickers
 *   and a brief Person confidence drop to 0.28 (tests ByteTrack Stage 2).
 * - Worker B (in zone): removes helmet continuously for [3000 ms, 9000 ms),
 *   with a single 100 ms false-positive helmet glitch at 4500 ms.
 * - Worker C (outside zone): walks without helmet or vest (must not trigger alerts).
 */
export function generateDeterministicScenario(
  options?: DeterministicScenarioOptions,
): SimulatedFrame[] {
  const fps = options?.fps ?? 10;
  const durationSec = options?.durationSec ?? 12;
  const frameWidth = options?.frameWidth ?? 1280;
  const frameHeight = options?.frameHeight ?? 720;

  const dtMs = Math.round(1000 / fps);
  const totalDurationMs = Math.round(durationSec * 1000);
  const frames: SimulatedFrame[] = [];

  const workerAFlickerWindows: Array<[number, number]> = [
    [2000, 2100],
    [5000, 5100],
    [8000, 8100],
  ];

  for (
    let frameIndex = 0, timestampMs = 0;
    timestampMs <= totalDurationMs;
    frameIndex++, timestampMs += dtMs
  ) {
    const tSec = timestampMs / 1000;
    const detections: Detection[] = [];

    // Worker A: inside zone, compliant, gentle horizontal sway
    const ax = 180 + Math.sin(tSec * 0.8) * 18;
    const ay = 260;
    const aw = 110;
    const ah = 280;
    const workerALowConf = timestampMs >= 6500 && timestampMs <= 6600;
    detections.push(
      makeDet('Person', workerALowConf ? 0.28 : 0.91, {
        x1: ax,
        y1: ay,
        x2: ax + aw,
        y2: ay + ah,
      }),
    );

    if (!isInAnyWindow(timestampMs, workerAFlickerWindows)) {
      detections.push(
        makeDet('helmet', 0.88, {
          x1: ax + 25,
          y1: ay - 12,
          x2: ax + 85,
          y2: ay + 36,
        }),
      );
    }
    detections.push(
      makeDet('vest', 0.9, {
        x1: ax + 16,
        y1: ay + 68,
        x2: ax + 94,
        y2: ay + 165,
      }),
    );

    // Worker B: inside zone, sustained helmet violation in [3000 ms, 9000 ms)
    const bx = 460 + Math.cos(tSec * 0.5) * 12;
    const by = 270;
    const bw = 110;
    const bh = 290;
    detections.push(
      makeDet('Person', 0.93, {
        x1: bx,
        y1: by,
        x2: bx + bw,
        y2: by + bh,
      }),
    );
    detections.push(
      makeDet('vest', 0.91, {
        x1: bx + 15,
        y1: by + 70,
        x2: bx + 95,
        y2: by + 170,
      }),
    );

    const workerBTrueViolation = timestampMs >= 3000 && timestampMs < 9000;
    const workerBPositiveGlitch = timestampMs === 4500;
    if (!workerBTrueViolation || workerBPositiveGlitch) {
      detections.push(
        makeDet('helmet', workerBPositiveGlitch ? 0.62 : 0.89, {
          x1: bx + 24,
          y1: by - 10,
          x2: bx + 86,
          y2: by + 38,
        }),
      );
    }

    // Worker C: outside risk zone (x > 0.68 * 1280 = 870.4), no helmet or vest
    const cx = 1000 + Math.sin(tSec * 0.6) * 20;
    const cy = 280;
    const cw = 110;
    const ch = 290;
    detections.push(
      makeDet('Person', 0.9, {
        x1: cx,
        y1: cy,
        x2: cx + cw,
        y2: cy + ch,
      }),
    );

    frames.push({
      frameIndex,
      timestampMs,
      frameWidth,
      frameHeight,
      detections,
      groundTruth: [
        { id: 'worker-a', inRiskZone: true, trueNonCompliant: false },
        {
          id: 'worker-b',
          inRiskZone: true,
          trueNonCompliant: workerBTrueViolation,
        },
        { id: 'worker-c', inRiskZone: false, trueNonCompliant: false },
      ],
    });
  }

  return frames;
}

function evaluateSingleThreshold(
  frames: readonly SimulatedFrame[],
  thresholdMs: number,
  baseConfig?: PipelineConfig,
): {
  rawAlertTriggers: number;
  confirmedAlertTriggers: number;
  falseAlerts: number;
  trueViolationsDetected: number;
  meanDetectionDelayMs: number | null;
} {
  const pipeline = new CompliancePipeline({
    riskZone: createDefaultRiskZone(),
    ...baseConfig,
    hysteresis: {
      ...baseConfig?.hysteresis,
      confirmDurationMs: thresholdMs,
    },
  });

  let rawAlertTriggers = 0;
  let confirmedAlertTriggers = 0;
  let falseAlerts = 0;
  let trueViolationsDetected = 0;
  const delays: number[] = [];

  for (const frame of frames) {
    const result = pipeline.processDetections(
      frame.detections,
      frame.frameWidth,
      frame.frameHeight,
      frame.timestampMs,
    );

    rawAlertTriggers = result.hysteresisStep.telemetry.rawAlertTriggersCumulative;

    for (const event of result.hysteresisStep.events) {
      if (event.type !== 'confirmed_violation') {
        continue;
      }
      confirmedAlertTriggers += 1;

      const workerState = result.hysteresisStep.workers.find(
        (w) => w.trackId === event.trackId,
      );
      const isWorkerB = workerState
        ? workerState.observation.footPoint.x >= 380 &&
          workerState.observation.footPoint.x <= 700
        : false;
      const inTrueWindow =
        event.timestampMs >= 3000 && event.timestampMs < 9000;

      if (isWorkerB && inTrueWindow && trueViolationsDetected === 0) {
        trueViolationsDetected += 1;
        if (event.detectionDelayMs !== null) {
          delays.push(event.detectionDelayMs);
        }
      } else {
        falseAlerts += 1;
      }
    }
  }

  const meanDetectionDelayMs =
    delays.length > 0
      ? delays.reduce((acc, v) => acc + v, 0) / delays.length
      : null;

  return {
    rawAlertTriggers,
    confirmedAlertTriggers,
    falseAlerts,
    trueViolationsDetected,
    meanDetectionDelayMs,
  };
}

/**
 * Sweeps Temporal Hysteresis confirmation thresholds `T` over a simulated
 * scenario and quantifies false-alert suppression rate vs. mean detection delay.
 */
export function runTemporalAblationOnScenario(
  frames: readonly SimulatedFrame[],
  thresholdsMs: readonly number[],
  baseConfig?: PipelineConfig,
): TemporalAblationPoint[] {
  const baseline = evaluateSingleThreshold(frames, 0, baseConfig);
  const baselineFalseAlerts = baseline.falseAlerts;

  return thresholdsMs.map((thresholdMs) => {
    const metrics =
      thresholdMs === 0
        ? baseline
        : evaluateSingleThreshold(frames, thresholdMs, baseConfig);

    const falseAlertSuppressionRate =
      baselineFalseAlerts > 0
        ? Math.min(
            1,
            Math.max(
              0,
              (baselineFalseAlerts - metrics.falseAlerts) / baselineFalseAlerts,
            ),
          )
        : 0;

    return {
      thresholdMs,
      rawAlertTriggers: metrics.rawAlertTriggers,
      confirmedAlertTriggers: metrics.confirmedAlertTriggers,
      falseAlerts: metrics.falseAlerts,
      trueViolationsDetected: metrics.trueViolationsDetected,
      falseAlertSuppressionRate,
      meanDetectionDelayMs: metrics.meanDetectionDelayMs,
    };
  });
}
