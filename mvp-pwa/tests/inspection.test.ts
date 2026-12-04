import { describe, expect, it } from 'vitest';
import {
  INSPECTION_CSV_HEADER,
  PPE_ITEM_TYPES,
  buildInspectionReport,
  inspectionReportToCsv,
  type PPEItemAssociation,
  type PPEItemType,
  type WorkerComplianceState,
} from '../src/engine';

function makeWorkerState(
  trackId: number,
  inRiskZone: boolean,
  missingItems: PPEItemType[],
): WorkerComplianceState {
  const items = {} as Record<PPEItemType, PPEItemAssociation>;
  for (const item of PPE_ITEM_TYPES) {
    items[item] = {
      item,
      status: missingItems.includes(item) ? 'missing' : 'present',
      positiveDetection: null,
      negativeDetection: null,
      anatomicalRegion: { x1: 0, y1: 0, x2: 10, y2: 10 },
      ioa: 0,
      affinity: 0,
    };
  }

  return {
    trackId,
    phase: !inRiskZone
      ? 'outside_zone'
      : missingItems.length > 0
        ? 'confirmed_violation'
        : 'compliant',
    nonCompliantAccumMs: 0,
    graceElapsedMs: 0,
    recoveryAccumMs: 0,
    confirmationProgress: 0,
    violationStartedAtMs: null,
    violationConfirmedAtMs: null,
    observation: {
      trackId,
      personBBox: { x1: 10, y1: 10, x2: 100, y2: 300 },
      personScore: 0.9,
      footPoint: { x: 55, y: 300 },
      inRiskZone,
      requiredPpe: ['helmet', 'vest'],
      items,
      missingItems,
      rawNonCompliant: inRiskZone && missingItems.length > 0,
    },
  };
}

describe('inspection reports', () => {
  it('computes accurate compliance summary excluding outside-zone workers from violations', () => {
    const report = buildInspectionReport({
      workers: [
        makeWorkerState(1, true, []),
        makeWorkerState(2, true, ['helmet']),
        makeWorkerState(3, false, ['helmet', 'vest']),
      ],
      requiredPpe: ['helmet', 'vest'],
      modelId: 'yolo11n_ppe_640',
      backend: 'webgpu',
      lgpdAnonymized: true,
      anonymizationDurationMs: 1.45,
      notes: 'Bloco B, 2o pavimento "asa norte"',
      recordedAtIso: '2026-12-04T19:50:00.000Z',
    });

    expect(report.summary).toEqual({
      totalWorkers: 3,
      workersInZone: 2,
      workersOutsideZone: 1,
      compliantWorkers: 1,
      nonCompliantWorkers: 1,
      complianceRate: 0.5,
    });
    expect(report.lgpdAnonymized).toBe(true);
    expect(report.anonymizationDurationMs).toBe(1.45);
  });

  it('exports RFC-4180 CSV matching header columns and escaping commas and quotes', () => {
    const report = buildInspectionReport({
      workers: [makeWorkerState(1, true, ['vest'])],
      requiredPpe: ['helmet', 'vest'],
      modelId: 'yolov8n_ppe_640',
      backend: 'wasm',
      lgpdAnonymized: true,
      anonymizationDurationMs: 2.1,
      notes: 'Canteiro, setor "A"',
      recordedAtIso: '2026-12-04T19:50:00.000Z',
    });

    const csv = inspectionReportToCsv(report);
    const lines = csv.split('\n');
    expect(lines).toHaveLength(2);
    expect(lines[0]).toBe(INSPECTION_CSV_HEADER);
    expect(lines[1]).toContain('"Canteiro, setor ""A"""');

    // Simple column count check after removing quoted notes field
    const headerCount = INSPECTION_CSV_HEADER.split(',').length;
    const withoutQuoted = lines[1]!.replace('"Canteiro, setor ""A"""', 'NOTE');
    expect(withoutQuoted.split(',')).toHaveLength(headerCount);
  });

  it('returns 0 complianceRate when zero workers are inside the Risk Zone', () => {
    const empty = buildInspectionReport({
      workers: [],
      requiredPpe: ['helmet', 'vest'],
      modelId: 'yolo11n_ppe',
      backend: 'wasm',
      lgpdAnonymized: false,
      anonymizationDurationMs: null,
    });

    expect(empty.summary.complianceRate).toBe(0);
    expect(inspectionReportToCsv(empty)).toBe(INSPECTION_CSV_HEADER);
  });
});
