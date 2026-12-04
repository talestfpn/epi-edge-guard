/**
 * Canonical 12 classes from the Ultralytics `construction-ppe` dataset.
 * Indices match the exported ONNX model class IDs exactly.
 */
export const CONSTRUCTION_PPE_CLASSES = [
  'helmet',
  'gloves',
  'vest',
  'boots',
  'goggles',
  'Person',
  'no_helmet',
  'no_goggle',
  'no_gloves',
  'no_boots',
  'forklift',
  'no_vest',
] as const;

export type ConstructionPpeClass = (typeof CONSTRUCTION_PPE_CLASSES)[number];

export const CONSTRUCTION_PPE_CLASS_IDS: Record<ConstructionPpeClass, number> = {
  helmet: 0,
  gloves: 1,
  vest: 2,
  boots: 3,
  goggles: 4,
  Person: 5,
  no_helmet: 6,
  no_goggle: 7,
  no_gloves: 8,
  no_boots: 9,
  forklift: 10,
  no_vest: 11,
};

export const PPE_ITEM_TYPES = [
  'helmet',
  'vest',
  'goggles',
  'gloves',
  'boots',
] as const;

export type PPEItemType = (typeof PPE_ITEM_TYPES)[number];

/** Default mandatory PPE items required by the MVP compliance rule. */
export const DEFAULT_REQUIRED_PPE: readonly PPEItemType[] = ['helmet', 'vest'];

export interface PPEClassPair {
  positive: ConstructionPpeClass;
  negative: ConstructionPpeClass;
}

/** Maps each PPE category to its positive and explicit-violation class names. */
export const PPE_CLASS_MAP: Record<PPEItemType, PPEClassPair> = {
  helmet: { positive: 'helmet', negative: 'no_helmet' },
  vest: { positive: 'vest', negative: 'no_vest' },
  goggles: { positive: 'goggles', negative: 'no_goggle' },
  gloves: { positive: 'gloves', negative: 'no_gloves' },
  boots: { positive: 'boots', negative: 'no_boots' },
};

export interface BBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Point2D {
  x: number;
  y: number;
}

export interface RiskZone {
  id: string;
  name: string;
  enabled: boolean;
  /** When true, points are normalized in [0, 1] relative to frame width and height. */
  normalized: boolean;
  points: Point2D[];
}

export interface Detection {
  classId: number;
  className: string;
  score: number;
  bbox: BBox;
}

export type ModelArchitecture = 'auto' | 'yolov8' | 'yolov10' | 'yolo11';

export type DecodedOutputFormat =
  | 'raw-transposed'
  | 'raw-row-major'
  | 'end2end-nms-free';

export interface LetterboxInfo {
  srcWidth: number;
  srcHeight: number;
  inputSize: number;
  scale: number;
  resizedWidth: number;
  resizedHeight: number;
  padX: number;
  padY: number;
}

export interface PreprocessOptions {
  padValue?: number;
  interpolation?: 'bilinear' | 'nearest';
}

export interface PreprocessResult {
  data: Float32Array;
  dims: readonly [1, 3, number, number];
  letterbox: LetterboxInfo;
}

export interface YoloDecodeOptions {
  architecture?: ModelArchitecture;
  classNames?: readonly string[];
  confThreshold?: number;
  iouThreshold?: number;
  maxDetections?: number;
  coordinatesNormalized?: boolean;
  classScoreThresholds?: Partial<Record<string, number>>;
}

export interface YoloDecodeResult {
  format: DecodedOutputFormat;
  nmsApplied: boolean;
  rawCandidateCount: number;
  detections: Detection[];
}

export type TrackState = 'tracked' | 'lost';

export interface TrackedPerson {
  trackId: number;
  bbox: BBox;
  score: number;
  vx: number;
  vy: number;
  state: TrackState;
  ageFrames: number;
  hits: number;
  missedFrames: number;
  firstSeenMs: number;
  lastSeenMs: number;
}

export interface TrackerConfig {
  highScoreThreshold: number;
  lowScoreThreshold: number;
  newTrackThreshold: number;
  matchIouThreshold: number;
  secondStageIouThreshold: number;
  maxLostMs: number;
  maxLostFrames: number;
  velocityAlpha: number;
  lostVelocityDamping: number;
}

export interface TrackerStepResult {
  tracks: TrackedPerson[];
  lostTracks: TrackedPerson[];
  totalTrackCount: number;
}

export type ItemComplianceStatus = 'present' | 'explicit_violation' | 'missing';

export interface PPEItemAssociation {
  item: PPEItemType;
  status: ItemComplianceStatus;
  positiveDetection: Detection | null;
  negativeDetection: Detection | null;
  anatomicalRegion: BBox;
  ioa: number;
  affinity: number;
}

export interface WorkerObservation {
  trackId: number;
  personBBox: BBox;
  personScore: number;
  footPoint: Point2D;
  inRiskZone: boolean;
  requiredPpe: readonly PPEItemType[];
  items: Record<PPEItemType, PPEItemAssociation>;
  missingItems: PPEItemType[];
  rawNonCompliant: boolean;
}

export interface AnatomicalAssociationConfig {
  minIoA?: number;
  minCenterIoA?: number;
}

export interface AssociatePpeOptions extends AnatomicalAssociationConfig {
  requiredPpe?: readonly PPEItemType[];
  riskZone?: RiskZone | null;
  frameWidth: number;
  frameHeight: number;
}

export type CompliancePhase =
  | 'outside_zone'
  | 'compliant'
  | 'pending_violation'
  | 'confirmed_violation'
  | 'recovering';

export interface HysteresisConfig {
  /** Duration of sustained violation required to confirm an alert (T in 0..5000 ms). */
  confirmDurationMs: number;
  /** Maximum brief compliant gap tolerated before resetting pending accumulation. */
  graceDurationMs: number;
  /** Duration of sustained compliance required to clear a confirmed alert. */
  recoveryDurationMs: number;
  /** How long unseen track state is retained before cleanup. */
  staleTrackRetentionMs: number;
  /** Upper bound on single frame delta time to prevent jumps after pauses. */
  maxFrameGapMs: number;
}

export interface WorkerComplianceState {
  trackId: number;
  phase: CompliancePhase;
  observation: WorkerObservation;
  nonCompliantAccumMs: number;
  graceElapsedMs: number;
  recoveryAccumMs: number;
  /** Progress towards violation confirmation in [0, 1]. */
  confirmationProgress: number;
  violationStartedAtMs: number | null;
  violationConfirmedAtMs: number | null;
}

export interface AlertEvent {
  id: string;
  trackId: number;
  type: 'confirmed_violation' | 'recovered';
  timestampMs: number;
  missingItems: PPEItemType[];
  detectionDelayMs: number | null;
}

export interface FrameTelemetry {
  timestampMs: number;
  activeWorkersInZone: number;
  activeWorkersOutsideZone: number;
  compliantWorkers: number;
  pendingWorkers: number;
  confirmedViolatingWorkers: number;
  rawNonCompliantWorkersFrame: number;
  confirmedNonCompliantWorkersFrame: number;
  rawAlertTriggersCumulative: number;
  confirmedAlertTriggersCumulative: number;
  rawViolationFramesCumulative: number;
  confirmedViolationFramesCumulative: number;
  /** Fraction of raw T=0 alert triggers suppressed by temporal hysteresis in [0, 1]. */
  falseAlertSuppressionRate: number;
}

export interface HysteresisStepResult {
  timestampMs: number;
  workers: WorkerComplianceState[];
  events: AlertEvent[];
  telemetry: FrameTelemetry;
}

export interface AnonymizationOptions {
  headRatio?: number;
  blockSize?: number;
}

export interface AnonymizationResult {
  regionsCount: number;
  regions: BBox[];
  durationMs: number;
}

export interface LatencySummary {
  count: number;
  minMs: number;
  maxMs: number;
  meanMs: number;
  stdMs: number;
  p50Ms: number;
  p95Ms: number;
  p99Ms: number;
  fpsFromMean: number;
  fpsFromP50: number;
}

export type RuntimeBackend = 'webgpu' | 'wasm' | 'simulator';

export type ModelPrecision = 'fp32' | 'fp16' | 'int8';

export interface DeviceMetadata {
  userAgent: string;
  hardwareConcurrency: number | null;
  deviceMemoryGb: number | null;
  crossOriginIsolated: boolean;
}

export interface BenchmarkExportInput {
  modelId: string;
  architecture: ModelArchitecture;
  precision: ModelPrecision;
  inputSize: number;
  backend: RuntimeBackend;
  warmupRuns: number;
  samplesMs: readonly number[];
  anonymizationOverheadMs?: readonly number[];
  device: DeviceMetadata;
  notes?: string;
  recordedAtIso?: string;
}

export interface BenchmarkExportPayload {
  schemaVersion: '1.0.0';
  recordedAtIso: string;
  modelId: string;
  architecture: ModelArchitecture;
  precision: ModelPrecision;
  inputSize: number;
  backend: RuntimeBackend;
  warmupRuns: number;
  device: DeviceMetadata;
  latency: LatencySummary;
  anonymizationOverhead: LatencySummary | null;
  samplesMs: number[];
  notes: string;
}

export interface PipelineConfig {
  requiredPpe?: readonly PPEItemType[];
  riskZone?: RiskZone | null;
  tracker?: Partial<TrackerConfig>;
  association?: AnatomicalAssociationConfig;
  hysteresis?: Partial<HysteresisConfig>;
  personClassId?: number;
}

export interface PipelineFrameResult {
  timestampMs: number;
  trackerStep: TrackerStepResult;
  observations: WorkerObservation[];
  hysteresisStep: HysteresisStepResult;
}

export interface SimulatedWorkerGroundTruth {
  id: string;
  inRiskZone: boolean;
  trueNonCompliant: boolean;
}

export interface SimulatedFrame {
  frameIndex: number;
  timestampMs: number;
  frameWidth: number;
  frameHeight: number;
  detections: Detection[];
  groundTruth: SimulatedWorkerGroundTruth[];
}

export interface TemporalAblationPoint {
  thresholdMs: number;
  rawAlertTriggers: number;
  confirmedAlertTriggers: number;
  falseAlerts: number;
  trueViolationsDetected: number;
  falseAlertSuppressionRate: number;
  meanDetectionDelayMs: number | null;
}
