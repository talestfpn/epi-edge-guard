import { escapeCsvField } from './telemetry';
import {
  PPE_ITEM_TYPES,
  type CompliancePhase,
  type ItemComplianceStatus,
  type PPEItemType,
  type RuntimeBackend,
  type WorkerComplianceState,
} from './types';

export interface InspectionWorkerRow {
  trackId: number;
  inRiskZone: boolean;
  phase: CompliancePhase;
  compliant: boolean;
  missingItems: PPEItemType[];
  itemStatuses: Record<PPEItemType, ItemComplianceStatus>;
}

export interface InspectionSummary {
  totalWorkers: number;
  workersInZone: number;
  workersOutsideZone: number;
  compliantWorkers: number;
  nonCompliantWorkers: number;
  /** Fraction of in-zone workers meeting all `requiredPpe` (`0` when `workersInZone === 0`). */
  complianceRate: number;
}

export interface InspectionReportInput {
  workers: readonly WorkerComplianceState[];
  requiredPpe: readonly PPEItemType[];
  modelId: string;
  backend: RuntimeBackend;
  lgpdAnonymized: boolean;
  anonymizationDurationMs: number | null;
  notes?: string;
  recordedAtIso?: string;
}

export interface InspectionReport {
  schemaVersion: '1.0.0';
  recordedAtIso: string;
  modelId: string;
  backend: RuntimeBackend;
  requiredPpe: PPEItemType[];
  lgpdAnonymized: boolean;
  anonymizationDurationMs: number | null;
  notes: string;
  summary: InspectionSummary;
  checklist: InspectionWorkerRow[];
}

/**
 * Aggregates worker compliance observations from a snapshot into a structured,
 * versioned inspection checklist report for field technicians and offline export.
 */
export function buildInspectionReport(
  input: InspectionReportInput,
): InspectionReport {
  let workersInZone = 0;
  let workersOutsideZone = 0;
  let compliantWorkers = 0;
  let nonCompliantWorkers = 0;

  const checklist: InspectionWorkerRow[] = input.workers.map((worker) => {
    const { observation } = worker;
    const itemStatuses = {} as Record<PPEItemType, ItemComplianceStatus>;
    for (const item of PPE_ITEM_TYPES) {
      itemStatuses[item] = observation.items[item].status;
    }

    const compliant = !observation.inRiskZone || observation.missingItems.length === 0;
    if (observation.inRiskZone) {
      workersInZone += 1;
      if (observation.missingItems.length === 0) {
        compliantWorkers += 1;
      } else {
        nonCompliantWorkers += 1;
      }
    } else {
      workersOutsideZone += 1;
    }

    return {
      trackId: worker.trackId,
      inRiskZone: observation.inRiskZone,
      phase: worker.phase,
      compliant,
      missingItems: [...observation.missingItems],
      itemStatuses,
    };
  });

  const complianceRate =
    workersInZone > 0 ? compliantWorkers / workersInZone : 0;

  return {
    schemaVersion: '1.0.0',
    recordedAtIso: input.recordedAtIso ?? new Date().toISOString(),
    modelId: input.modelId,
    backend: input.backend,
    requiredPpe: [...input.requiredPpe],
    lgpdAnonymized: input.lgpdAnonymized,
    anonymizationDurationMs: input.anonymizationDurationMs,
    notes: input.notes ?? '',
    summary: {
      totalWorkers: checklist.length,
      workersInZone,
      workersOutsideZone,
      compliantWorkers,
      nonCompliantWorkers,
      complianceRate,
    },
    checklist,
  };
}

export const INSPECTION_CSV_HEADER = [
  'schema_version',
  'recorded_at_iso',
  'model_id',
  'backend',
  'lgpd_anonymized',
  'anonymization_ms',
  'required_ppe',
  'track_id',
  'in_risk_zone',
  'phase',
  'compliant',
  'missing_items',
  'helmet',
  'vest',
  'goggles',
  'gloves',
  'boots',
  'notes',
].join(',');

/** Serializes an `InspectionReport` into RFC-4180 CSV (header + one row per worker). */
export function inspectionReportToCsv(report: InspectionReport): string {
  const lines = [INSPECTION_CSV_HEADER];
  const requiredPpeText = report.requiredPpe.join(';');
  const anonMs =
    report.anonymizationDurationMs !== null
      ? report.anonymizationDurationMs.toFixed(3)
      : '';

  for (const row of report.checklist) {
    const cols: Array<string | number | boolean | null> = [
      report.schemaVersion,
      report.recordedAtIso,
      report.modelId,
      report.backend,
      report.lgpdAnonymized,
      anonMs,
      requiredPpeText,
      row.trackId,
      row.inRiskZone,
      row.phase,
      row.compliant,
      row.missingItems.join(';'),
      row.itemStatuses.helmet,
      row.itemStatuses.vest,
      row.itemStatuses.goggles,
      row.itemStatuses.gloves,
      row.itemStatuses.boots,
      report.notes,
    ];
    lines.push(cols.map(escapeCsvField).join(','));
  }

  return lines.join('\n');
}
