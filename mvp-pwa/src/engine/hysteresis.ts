import type {
  AlertEvent,
  CompliancePhase,
  FrameTelemetry,
  HysteresisConfig,
  HysteresisStepResult,
  PPEItemType,
  WorkerComplianceState,
  WorkerObservation,
} from './types';

export const DEFAULT_HYSTERESIS_CONFIG: HysteresisConfig = {
  confirmDurationMs: 3000,
  graceDurationMs: 400,
  recoveryDurationMs: 1000,
  staleTrackRetentionMs: 10000,
  maxFrameGapMs: 1000,
};

interface InternalWorkerState {
  trackId: number;
  phase: CompliancePhase;
  nonCompliantAccumMs: number;
  graceElapsedMs: number;
  inGrace: boolean;
  recoveryAccumMs: number;
  violationStartedAtMs: number | null;
  violationConfirmedAtMs: number | null;
  lastEvalMs: number | null;
  lastSeenMs: number;
  prevRawNonCompliant: boolean;
  lastMissingItems: PPEItemType[];
}

/**
 * Per-worker Temporal Hysteresis state machine (`T_on`, `T_grace`, `T_off`).
 * Eliminates transient alarm fatigue while tracking parallel frame-by-frame
 * baseline (`T = 0s`) triggers for live and offline ablation comparisons.
 */
export class HysteresisEngine {
  private config: HysteresisConfig;
  private states = new Map<number, InternalWorkerState>();
  private alertSeq = 0;

  private rawAlertTriggersCumulative = 0;
  private confirmedAlertTriggersCumulative = 0;
  private rawViolationFramesCumulative = 0;
  private confirmedViolationFramesCumulative = 0;

  constructor(config?: Partial<HysteresisConfig>) {
    this.config = { ...DEFAULT_HYSTERESIS_CONFIG, ...config };
  }

  /** Returns a shallow copy of the current hysteresis configuration. */
  getConfig(): HysteresisConfig {
    return { ...this.config };
  }

  /** Updates configuration thresholds dynamically without clearing active state. */
  updateConfig(partial: Partial<HysteresisConfig>): void {
    this.config = { ...this.config, ...partial };
  }

  /** Resets all tracked worker states and cumulative alert telemetry. */
  reset(): void {
    this.states.clear();
    this.alertSeq = 0;
    this.rawAlertTriggersCumulative = 0;
    this.confirmedAlertTriggersCumulative = 0;
    this.rawViolationFramesCumulative = 0;
    this.confirmedViolationFramesCumulative = 0;
  }

  /** Advances the temporal state machine for all worker observations at `timestampMs`. */
  update(
    observations: readonly WorkerObservation[],
    timestampMs: number,
  ): HysteresisStepResult {
    const confirmMs = Math.max(0, this.config.confirmDurationMs);
    const effectiveGraceMs =
      confirmMs <= 0 ? 0 : Math.max(0, this.config.graceDurationMs);
    const effectiveRecoveryMs =
      confirmMs <= 0 ? 0 : Math.max(0, this.config.recoveryDurationMs);

    const events: AlertEvent[] = [];
    const workers: WorkerComplianceState[] = [];

    let activeWorkersInZone = 0;
    let activeWorkersOutsideZone = 0;
    let compliantWorkers = 0;
    let pendingWorkers = 0;
    let confirmedViolatingWorkers = 0;
    let rawNonCompliantWorkersFrame = 0;
    let confirmedNonCompliantWorkersFrame = 0;

    for (const obs of observations) {
      let state = this.states.get(obs.trackId);
      if (!state) {
        state = {
          trackId: obs.trackId,
          phase: obs.inRiskZone ? 'compliant' : 'outside_zone',
          nonCompliantAccumMs: 0,
          graceElapsedMs: 0,
          inGrace: false,
          recoveryAccumMs: 0,
          violationStartedAtMs: null,
          violationConfirmedAtMs: null,
          lastEvalMs: null,
          lastSeenMs: timestampMs,
          prevRawNonCompliant: false,
          lastMissingItems: [],
        };
        this.states.set(obs.trackId, state);
      }

      const dtMs =
        state.lastEvalMs === null
          ? 0
          : Math.min(
              Math.max(0, timestampMs - state.lastEvalMs),
              this.config.maxFrameGapMs,
            );

      // Parallel T=0s baseline counter (rising-edge triggers + violation frames)
      if (obs.rawNonCompliant) {
        rawNonCompliantWorkersFrame += 1;
        this.rawViolationFramesCumulative += 1;
        if (!state.prevRawNonCompliant) {
          this.rawAlertTriggersCumulative += 1;
        }
      }
      state.prevRawNonCompliant = obs.rawNonCompliant;
      state.lastEvalMs = timestampMs;
      state.lastSeenMs = timestampMs;

      if (!obs.inRiskZone) {
        if (
          state.phase === 'confirmed_violation' ||
          state.phase === 'recovering'
        ) {
          events.push(this.createEvent(obs.trackId, 'recovered', timestampMs, [], null));
        }
        this.clearTimers(state);
        state.phase = 'outside_zone';
        state.lastMissingItems = [];
      } else {
        if (state.phase === 'outside_zone') {
          state.phase = 'compliant';
        }
        this.stepInZoneWorker(
          state,
          obs,
          dtMs,
          timestampMs,
          confirmMs,
          effectiveGraceMs,
          effectiveRecoveryMs,
          events,
        );
      }

      const isConfirmedActive =
        state.phase === 'confirmed_violation' || state.phase === 'recovering';

      if (obs.inRiskZone) {
        activeWorkersInZone += 1;
      } else {
        activeWorkersOutsideZone += 1;
      }

      if (state.phase === 'compliant') {
        compliantWorkers += 1;
      } else if (state.phase === 'pending_violation') {
        pendingWorkers += 1;
      } else if (isConfirmedActive) {
        confirmedViolatingWorkers += 1;
        confirmedNonCompliantWorkersFrame += 1;
        this.confirmedViolationFramesCumulative += 1;
      }

      const confirmationProgress = isConfirmedActive
        ? 1
        : state.phase === 'pending_violation'
          ? confirmMs > 0
            ? Math.min(1, state.nonCompliantAccumMs / confirmMs)
            : 1
          : 0;

      workers.push({
        trackId: obs.trackId,
        phase: state.phase,
        observation: obs,
        nonCompliantAccumMs: state.nonCompliantAccumMs,
        graceElapsedMs: state.graceElapsedMs,
        recoveryAccumMs: state.recoveryAccumMs,
        confirmationProgress,
        violationStartedAtMs: state.violationStartedAtMs,
        violationConfirmedAtMs: state.violationConfirmedAtMs,
      });
    }

    // Prune stale unseen tracks beyond retention window
    for (const [trackId, state] of this.states.entries()) {
      if (timestampMs - state.lastSeenMs > this.config.staleTrackRetentionMs) {
        this.states.delete(trackId);
      }
    }

    const falseAlertSuppressionRate =
      this.rawAlertTriggersCumulative > 0
        ? Math.min(
            1,
            Math.max(
              0,
              (this.rawAlertTriggersCumulative -
                this.confirmedAlertTriggersCumulative) /
                this.rawAlertTriggersCumulative,
            ),
          )
        : 0;

    const telemetry: FrameTelemetry = {
      timestampMs,
      activeWorkersInZone,
      activeWorkersOutsideZone,
      compliantWorkers,
      pendingWorkers,
      confirmedViolatingWorkers,
      rawNonCompliantWorkersFrame,
      confirmedNonCompliantWorkersFrame,
      rawAlertTriggersCumulative: this.rawAlertTriggersCumulative,
      confirmedAlertTriggersCumulative: this.confirmedAlertTriggersCumulative,
      rawViolationFramesCumulative: this.rawViolationFramesCumulative,
      confirmedViolationFramesCumulative: this.confirmedViolationFramesCumulative,
      falseAlertSuppressionRate,
    };

    return {
      timestampMs,
      workers,
      events,
      telemetry,
    };
  }

  private stepInZoneWorker(
    state: InternalWorkerState,
    obs: WorkerObservation,
    dtMs: number,
    timestampMs: number,
    confirmMs: number,
    effectiveGraceMs: number,
    effectiveRecoveryMs: number,
    events: AlertEvent[],
  ): void {
    switch (state.phase) {
      case 'compliant': {
        if (!obs.rawNonCompliant) {
          return;
        }
        state.violationStartedAtMs = timestampMs;
        state.nonCompliantAccumMs = 0;
        state.graceElapsedMs = 0;
        state.inGrace = false;
        state.recoveryAccumMs = 0;
        state.lastMissingItems = [...obs.missingItems];

        if (confirmMs <= 0) {
          this.confirmViolation(state, obs.missingItems, timestampMs, events);
        } else {
          state.phase = 'pending_violation';
        }
        return;
      }

      case 'pending_violation': {
        if (obs.rawNonCompliant) {
          state.inGrace = false;
          state.graceElapsedMs = 0;
          state.nonCompliantAccumMs += dtMs;
          state.lastMissingItems = [...obs.missingItems];

          if (state.nonCompliantAccumMs >= confirmMs) {
            this.confirmViolation(state, obs.missingItems, timestampMs, events);
          }
          return;
        }

        if (effectiveGraceMs <= 0) {
          this.clearTimers(state);
          state.phase = 'compliant';
          state.lastMissingItems = [];
          return;
        }

        if (!state.inGrace) {
          state.inGrace = true;
          state.graceElapsedMs = 0;
        } else {
          state.graceElapsedMs += dtMs;
        }

        if (state.graceElapsedMs >= effectiveGraceMs) {
          this.clearTimers(state);
          state.phase = 'compliant';
          state.lastMissingItems = [];
        }
        return;
      }

      case 'confirmed_violation': {
        if (obs.rawNonCompliant) {
          state.lastMissingItems = [...obs.missingItems];
          return;
        }

        if (effectiveRecoveryMs <= 0) {
          this.clearTimers(state);
          state.phase = 'compliant';
          state.lastMissingItems = [];
          events.push(
            this.createEvent(obs.trackId, 'recovered', timestampMs, [], null),
          );
          return;
        }

        state.phase = 'recovering';
        state.recoveryAccumMs = 0;
        return;
      }

      case 'recovering': {
        if (obs.rawNonCompliant) {
          state.phase = 'confirmed_violation';
          state.recoveryAccumMs = 0;
          state.lastMissingItems = [...obs.missingItems];
          return;
        }

        state.recoveryAccumMs += dtMs;
        if (state.recoveryAccumMs >= effectiveRecoveryMs) {
          this.clearTimers(state);
          state.phase = 'compliant';
          state.lastMissingItems = [];
          events.push(
            this.createEvent(obs.trackId, 'recovered', timestampMs, [], null),
          );
        }
        return;
      }

      case 'outside_zone': {
        return;
      }
    }
  }

  private confirmViolation(
    state: InternalWorkerState,
    missingItems: readonly PPEItemType[],
    timestampMs: number,
    events: AlertEvent[],
  ): void {
    state.phase = 'confirmed_violation';
    state.violationConfirmedAtMs = timestampMs;
    state.graceElapsedMs = 0;
    state.inGrace = false;
    state.recoveryAccumMs = 0;
    this.confirmedAlertTriggersCumulative += 1;

    const delayMs =
      state.violationStartedAtMs !== null
        ? Math.max(0, timestampMs - state.violationStartedAtMs)
        : 0;

    events.push(
      this.createEvent(
        state.trackId,
        'confirmed_violation',
        timestampMs,
        [...missingItems],
        delayMs,
      ),
    );
  }

  private clearTimers(state: InternalWorkerState): void {
    state.nonCompliantAccumMs = 0;
    state.graceElapsedMs = 0;
    state.inGrace = false;
    state.recoveryAccumMs = 0;
    state.violationStartedAtMs = null;
    state.violationConfirmedAtMs = null;
  }

  private createEvent(
    trackId: number,
    type: AlertEvent['type'],
    timestampMs: number,
    missingItems: PPEItemType[],
    detectionDelayMs: number | null,
  ): AlertEvent {
    this.alertSeq += 1;
    return {
      id: `alert-${this.alertSeq}`,
      trackId,
      type,
      timestampMs,
      missingItems,
      detectionDelayMs,
    };
  }
}
