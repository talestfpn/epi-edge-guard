import { associatePpeToWorkers } from './anatomicalAssociation';
import { HysteresisEngine } from './hysteresis';
import { ByteTrackLite } from './tracker';
import {
  CONSTRUCTION_PPE_CLASS_IDS,
  DEFAULT_REQUIRED_PPE,
  type AnatomicalAssociationConfig,
  type Detection,
  type HysteresisConfig,
  type PPEItemType,
  type PipelineConfig,
  type PipelineFrameResult,
  type RiskZone,
} from './types';

/**
 * End-to-end pure compliance pipeline combining:
 * 1. Multi-object person tracking (`ByteTrackLite`)
 * 2. Anatomical spatial PPE association + Risk Zone geofencing
 * 3. Per-worker Temporal Hysteresis state machine (`T_on`, `T_grace`, `T_off`)
 */
export class CompliancePipeline {
  private readonly tracker: ByteTrackLite;
  private readonly hysteresis: HysteresisEngine;
  private requiredPpe: PPEItemType[];
  private riskZone: RiskZone | null;
  private associationConfig: AnatomicalAssociationConfig;
  private readonly personClassId: number;

  constructor(config?: PipelineConfig) {
    this.tracker = new ByteTrackLite(config?.tracker);
    this.hysteresis = new HysteresisEngine(config?.hysteresis);
    this.requiredPpe = [...(config?.requiredPpe ?? DEFAULT_REQUIRED_PPE)];
    this.riskZone = config?.riskZone ?? null;
    this.associationConfig = { ...config?.association };
    this.personClassId =
      config?.personClassId ?? CONSTRUCTION_PPE_CLASS_IDS.Person;
  }

  /** Updates the active Risk Zone polygon (`null` audits the entire frame). */
  setRiskZone(riskZone: RiskZone | null): void {
    this.riskZone = riskZone;
  }

  /** Updates the required PPE checklist dynamically (e.g., helmet + vest + goggles). */
  setRequiredPpe(requiredPpe: readonly PPEItemType[]): void {
    this.requiredPpe = [...requiredPpe];
  }

  /** Updates Temporal Hysteresis durations (`confirmDurationMs`, `graceDurationMs`, `recoveryDurationMs`). */
  setHysteresisConfig(partial: Partial<HysteresisConfig>): void {
    this.hysteresis.updateConfig(partial);
  }

  /** Resets tracker IDs, hysteresis state, and cumulative alert telemetry. */
  reset(): void {
    this.tracker.reset();
    this.hysteresis.reset();
  }

  /** Processes one frame of decoded detections and returns worker states + alert telemetry. */
  processDetections(
    detections: readonly Detection[],
    frameWidth: number,
    frameHeight: number,
    timestampMs: number,
  ): PipelineFrameResult {
    const personDetections: Detection[] = [];
    const ppeDetections: Detection[] = [];

    for (const det of detections) {
      if (
        det.classId === this.personClassId ||
        det.className === 'Person'
      ) {
        personDetections.push(det);
      } else {
        ppeDetections.push(det);
      }
    }

    const trackerStep = this.tracker.update(personDetections, timestampMs);
    const observations = associatePpeToWorkers(trackerStep.tracks, ppeDetections, {
      ...this.associationConfig,
      requiredPpe: this.requiredPpe,
      riskZone: this.riskZone,
      frameWidth,
      frameHeight,
    });
    const hysteresisStep = this.hysteresis.update(observations, timestampMs);

    return {
      timestampMs,
      trackerStep,
      observations,
      hysteresisStep,
    };
  }
}
