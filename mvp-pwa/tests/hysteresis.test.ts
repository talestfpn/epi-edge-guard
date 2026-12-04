import { describe, expect, it } from 'vitest';
import {
  HysteresisEngine,
  PPE_ITEM_TYPES,
  type PPEItemAssociation,
  type PPEItemType,
  type WorkerObservation,
} from '../src/engine';

function makeObs(
  trackId: number,
  rawNonCompliant: boolean,
  inRiskZone = true,
  missingItems: PPEItemType[] = rawNonCompliant ? ['helmet'] : [],
): WorkerObservation {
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
    personBBox: { x1: 100, y1: 100, x2: 200, y2: 400 },
    personScore: 0.9,
    footPoint: { x: 150, y: 400 },
    inRiskZone,
    requiredPpe: ['helmet', 'vest'],
    items,
    missingItems,
    rawNonCompliant: inRiskZone && rawNonCompliant,
  };
}

describe('HysteresisEngine', () => {
  it('behaves strictly frame-by-frame when confirmDurationMs === 0 (baseline T=0)', () => {
    const engine = new HysteresisEngine({
      confirmDurationMs: 0,
      graceDurationMs: 400,
      recoveryDurationMs: 1000,
    });

    const s0 = engine.update([makeObs(1, false)], 0);
    expect(s0.workers[0]!.phase).toBe('compliant');
    expect(s0.events).toHaveLength(0);

    const s1 = engine.update([makeObs(1, true)], 100);
    expect(s1.workers[0]!.phase).toBe('confirmed_violation');
    expect(s1.events).toHaveLength(1);
    expect(s1.events[0]!.type).toBe('confirmed_violation');
    expect(s1.events[0]!.detectionDelayMs).toBe(0);

    // Recovers immediately on compliant frame because T=0 uses 0 ms recovery
    const s2 = engine.update([makeObs(1, false)], 200);
    expect(s2.workers[0]!.phase).toBe('compliant');
    expect(s2.events).toHaveLength(1);
    expect(s2.events[0]!.type).toBe('recovered');
  });

  it('suppresses a 200 ms dropout flicker when confirmDurationMs === 3000 ms', () => {
    const engine = new HysteresisEngine({
      confirmDurationMs: 3000,
      graceDurationMs: 400,
      recoveryDurationMs: 1000,
    });

    // Compliant -> 200 ms flicker (t=100, 200) -> compliant again (t=300..800)
    const timeline = [false, true, true, false, false, false, false, false, false];
    let confirmedEvents = 0;

    timeline.forEach((nonCompliant, idx) => {
      const res = engine.update([makeObs(1, nonCompliant)], idx * 100);
      confirmedEvents += res.events.filter(
        (e) => e.type === 'confirmed_violation',
      ).length;
    });

    const finalStep = engine.update([makeObs(1, false)], 900);
    expect(confirmedEvents).toBe(0);
    expect(finalStep.workers[0]!.phase).toBe('compliant');
    expect(finalStep.telemetry.rawAlertTriggersCumulative).toBe(1);
    expect(finalStep.telemetry.confirmedAlertTriggersCumulative).toBe(0);
    expect(finalStep.telemetry.falseAlertSuppressionRate).toBe(1);
  });

  it('confirms a sustained violation at exact 3000 ms with detectionDelayMs === 3000', () => {
    const engine = new HysteresisEngine({
      confirmDurationMs: 3000,
      graceDurationMs: 400,
      recoveryDurationMs: 1000,
    });

    engine.update([makeObs(1, false)], 0);

    // Sustained violation starts at t = 100 ms
    for (let t = 100; t <= 3000; t += 100) {
      const step = engine.update([makeObs(1, true)], t);
      expect(step.workers[0]!.phase).toBe('pending_violation');
      expect(step.events).toHaveLength(0);
    }

    const confirmStep = engine.update([makeObs(1, true)], 3100);
    expect(confirmStep.workers[0]!.phase).toBe('confirmed_violation');
    expect(confirmStep.events).toHaveLength(1);
    expect(confirmStep.events[0]!.type).toBe('confirmed_violation');
    expect(confirmStep.events[0]!.detectionDelayMs).toBe(3000);
  });

  it('does not reset nonCompliantAccumMs on a 150 ms compliant glitch within graceDurationMs', () => {
    const engine = new HysteresisEngine({
      confirmDurationMs: 3000,
      graceDurationMs: 400,
      recoveryDurationMs: 1000,
    });

    engine.update([makeObs(1, true)], 0); // starts pending, accum=0
    const mid = engine.update([makeObs(1, true)], 1000);
    expect(mid.workers[0]!.nonCompliantAccumMs).toBe(1000);

    // 150 ms compliant glitch -> enters grace without wiping 1000 ms accumulation
    const glitch = engine.update([makeObs(1, false)], 1150);
    expect(glitch.workers[0]!.phase).toBe('pending_violation');
    expect(glitch.workers[0]!.nonCompliantAccumMs).toBe(1000);

    // Resumes non-compliance within grace window
    const resumed = engine.update([makeObs(1, true)], 1250);
    expect(resumed.workers[0]!.phase).toBe('pending_violation');
    expect(resumed.workers[0]!.nonCompliantAccumMs).toBe(1100);
  });

  it('requires sustained compliance (T_off = 1000 ms) to clear a confirmed alert and clears on leaving Risk Zone', () => {
    const engine = new HysteresisEngine({
      confirmDurationMs: 500,
      graceDurationMs: 300,
      recoveryDurationMs: 1000,
    });

    engine.update([makeObs(1, true)], 0);
    const confirmed = engine.update([makeObs(1, true)], 500);
    expect(confirmed.workers[0]!.phase).toBe('confirmed_violation');

    // Starts recovering at t = 600
    const recStart = engine.update([makeObs(1, false)], 600);
    expect(recStart.workers[0]!.phase).toBe('recovering');

    // Brief relapse at t = 1100 cancels recovery without creating a second alert trigger
    const relapse = engine.update([makeObs(1, true)], 1100);
    expect(relapse.workers[0]!.phase).toBe('confirmed_violation');
    expect(relapse.telemetry.confirmedAlertTriggersCumulative).toBe(1);

    // Sustained recovery from t = 1200 to t = 2200
    engine.update([makeObs(1, false)], 1200);
    const beforeEnd = engine.update([makeObs(1, false)], 2100);
    expect(beforeEnd.workers[0]!.phase).toBe('recovering');

    const recovered = engine.update([makeObs(1, false)], 2200);
    expect(recovered.workers[0]!.phase).toBe('compliant');
    expect(recovered.events).toHaveLength(1);
    expect(recovered.events[0]!.type).toBe('recovered');

    // Confirm again, then leave the Risk Zone -> clears immediately
    engine.update([makeObs(1, true)], 2300);
    engine.update([makeObs(1, true)], 2800);
    const leftZone = engine.update([makeObs(1, true, false)], 2900);
    expect(leftZone.workers[0]!.phase).toBe('outside_zone');
    expect(leftZone.events.some((e) => e.type === 'recovered')).toBe(true);
  });
});
