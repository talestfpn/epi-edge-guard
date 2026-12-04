import { describe, expect, it } from 'vitest';
import {
  CompliancePipeline,
  createDefaultRiskZone,
  generateDeterministicScenario,
  runTemporalAblationOnScenario,
} from '../src/engine';

describe('simulator & CompliancePipeline integration', () => {
  const scenario = generateDeterministicScenario({
    fps: 10,
    durationSec: 12,
  });

  it('triggers false alerts at T=0s and suppresses them cleanly at T=3s while detecting the sustained violation', () => {
    const runWithThreshold = (confirmDurationMs: number) => {
      const pipeline = new CompliancePipeline({
        riskZone: createDefaultRiskZone(),
        hysteresis: { confirmDurationMs },
      });
      const events = [];
      let lastResult = null;
      for (const frame of scenario) {
        const res = pipeline.processDetections(
          frame.detections,
          frame.frameWidth,
          frame.frameHeight,
          frame.timestampMs,
        );
        lastResult = res;
        events.push(...res.hysteresisStep.events);
      }
      return { events, lastResult: lastResult! };
    };

    const baseline = runWithThreshold(0);
    const baselineConfirmed = baseline.events.filter(
      (e) => e.type === 'confirmed_violation',
    );
    // Worker A (3 flickers) + Worker B (initial trigger at 3.0s + re-trigger after 4.5s glitch) = 5
    expect(baselineConfirmed.length).toBe(5);

    const hysteresis = runWithThreshold(3000);
    const hystConfirmed = hysteresis.events.filter(
      (e) => e.type === 'confirmed_violation',
    );
    const hystRecovered = hysteresis.events.filter(
      (e) => e.type === 'recovered',
    );

    // Only Worker B's sustained 6s violation is confirmed and then recovered
    expect(hystConfirmed).toHaveLength(1);
    expect(hystRecovered).toHaveLength(1);
    expect(hystConfirmed[0]!.timestampMs).toBe(6100);
    expect(hystConfirmed[0]!.detectionDelayMs).toBe(3100);
    expect(hystRecovered[0]!.timestampMs).toBe(10000);

    // Worker C stays outside the Risk Zone; Worker A stays compliant after low-conf drop
    const phases = hysteresis.lastResult.hysteresisStep.workers.map((w) => w.phase);
    expect(phases.filter((p) => p === 'outside_zone')).toHaveLength(1);
    expect(phases.filter((p) => p === 'compliant')).toHaveLength(2);
    expect(
      hysteresis.lastResult.hysteresisStep.telemetry.falseAlertSuppressionRate,
    ).toBeGreaterThan(0.75);
  });

  it('produces monotonic false-alert suppression and detection delay across T sweep', () => {
    const thresholds = [0, 500, 1000, 2000, 3000, 4000, 5000];
    const points = runTemporalAblationOnScenario(scenario, thresholds);

    expect(points).toHaveLength(thresholds.length);
    expect(points[0]!.falseAlerts).toBeGreaterThan(0);
    expect(points[0]!.falseAlertSuppressionRate).toBe(0);

    for (let i = 1; i < points.length; i++) {
      expect(points[i]!.falseAlerts).toBeLessThanOrEqual(points[i - 1]!.falseAlerts);
      expect(points[i]!.falseAlertSuppressionRate).toBeGreaterThanOrEqual(
        points[i - 1]!.falseAlertSuppressionRate,
      );
      expect(points[i]!.trueViolationsDetected).toBe(1);
      expect(points[i]!.meanDetectionDelayMs).not.toBeNull();
      expect(points[i]!.meanDetectionDelayMs!).toBeGreaterThanOrEqual(
        points[i - 1]!.meanDetectionDelayMs!,
      );
    }

    expect(points[4]!.thresholdMs).toBe(3000);
    expect(points[4]!.falseAlerts).toBe(0);
    expect(points[4]!.falseAlertSuppressionRate).toBe(1);
  });
});
