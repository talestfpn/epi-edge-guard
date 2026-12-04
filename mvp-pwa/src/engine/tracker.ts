import { bboxCenter, bboxHeight, bboxWidth, computeIoU } from './geometry';
import type {
  BBox,
  Detection,
  TrackedPerson,
  TrackerConfig,
  TrackerStepResult,
} from './types';

export const DEFAULT_TRACKER_CONFIG: TrackerConfig = {
  highScoreThreshold: 0.5,
  lowScoreThreshold: 0.15,
  newTrackThreshold: 0.55,
  matchIouThreshold: 0.3,
  secondStageIouThreshold: 0.2,
  maxLostMs: 1500,
  maxLostFrames: 45,
  velocityAlpha: 0.5,
  lostVelocityDamping: 0.85,
};

interface InternalTrack extends TrackedPerson {
  lastObservedCenterX: number;
  lastObservedCenterY: number;
}

interface AssignmentResult {
  matchedPairs: Array<{ row: number; col: number }>;
  unmatchedRows: number[];
  unmatchedCols: number[];
}

const FORBIDDEN_COST = 1e6;
const UNMATCHED_DUMMY_COST = 2.0;

/**
 * Solves minimum-cost linear assignment on IoU costs (`1 - IoU`) using the
 * Jonker-Volgenant / Hungarian algorithm with `M` dummy unmatched columns so
 * maximum valid-match cardinality is strictly prioritized before sum-of-IoUs.
 */
function solveIouAssignment(
  tracks: readonly InternalTrack[],
  detections: readonly Detection[],
  minIouThreshold: number,
): AssignmentResult {
  const numRows = tracks.length;
  const numDets = detections.length;

  if (numRows === 0 || numDets === 0) {
    return {
      matchedPairs: [],
      unmatchedRows: Array.from({ length: numRows }, (_, i) => i),
      unmatchedCols: Array.from({ length: numDets }, (_, j) => j),
    };
  }

  // Pad with `numRows` dummy columns (cost = 2.0) so every row can stay unmatched
  // cleanly while guaranteeing numRows <= numCols for the 1-indexed solver.
  const numCols = numDets + numRows;
  const u = new Float64Array(numRows + 1);
  const v = new Float64Array(numCols + 1);
  const p = new Int32Array(numCols + 1);
  const way = new Int32Array(numCols + 1);

  const costAt = (row0: number, col0: number): number => {
    if (col0 >= numDets) {
      return UNMATCHED_DUMMY_COST;
    }
    const iou = computeIoU(tracks[row0]!.bbox, detections[col0]!.bbox);
    if (iou < minIouThreshold) {
      return FORBIDDEN_COST;
    }
    return 1.0 - iou;
  };

  for (let i = 1; i <= numRows; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(numCols + 1);
    minv.fill(Infinity);
    const used = new Uint8Array(numCols + 1);

    do {
      used[j0] = 1;
      const i0 = p[j0]!;
      let delta = Infinity;
      let j1 = 0;

      for (let j = 1; j <= numCols; j++) {
        if (used[j]) {
          continue;
        }
        const cur = costAt(i0 - 1, j - 1) - u[i0]! - v[j]!;
        if (cur < minv[j]!) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j]! < delta) {
          delta = minv[j]!;
          j1 = j;
        }
      }

      for (let j = 0; j <= numCols; j++) {
        if (used[j]) {
          u[p[j]!] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }

      j0 = j1;
    } while (p[j0]! !== 0);

    do {
      const j1 = way[j0]!;
      p[j0] = p[j1]!;
      j0 = j1;
    } while (j0 !== 0);
  }

  const rowToCol = new Int32Array(numRows).fill(-1);
  for (let j = 1; j <= numCols; j++) {
    if (p[j]! > 0) {
      rowToCol[p[j]! - 1] = j - 1;
    }
  }

  const matchedPairs: Array<{ row: number; col: number }> = [];
  const unmatchedRows: number[] = [];
  const matchedColSet = new Set<number>();

  for (let r = 0; r < numRows; r++) {
    const c = rowToCol[r]!;
    if (c >= 0 && c < numDets && costAt(r, c) < UNMATCHED_DUMMY_COST) {
      matchedPairs.push({ row: r, col: c });
      matchedColSet.add(c);
    } else {
      unmatchedRows.push(r);
    }
  }

  const unmatchedCols: number[] = [];
  for (let c = 0; c < numDets; c++) {
    if (!matchedColSet.has(c)) {
      unmatchedCols.push(c);
    }
  }

  return { matchedPairs, unmatchedRows, unmatchedCols };
}

function shiftBBox(bbox: BBox, dx: number, dy: number): BBox {
  const w = bboxWidth(bbox);
  const h = bboxHeight(bbox);
  const x1 = bbox.x1 + dx;
  const y1 = bbox.y1 + dy;
  return { x1, y1, x2: x1 + w, y2: y1 + h };
}

function cloneTrack(track: InternalTrack): TrackedPerson {
  return {
    trackId: track.trackId,
    bbox: { ...track.bbox },
    score: track.score,
    vx: track.vx,
    vy: track.vy,
    state: track.state,
    ageFrames: track.ageFrames,
    hits: track.hits,
    missedFrames: track.missedFrames,
    firstSeenMs: track.firstSeenMs,
    lastSeenMs: track.lastSeenMs,
  };
}

/**
 * Lightweight two-stage multi-object person tracker inspired by ByteTrack.
 * Uses constant-velocity prediction and optimal IoU assignment across high-score
 * detections (Stage 1) and low-score detections (Stage 2) to retain IDs across
 * brief confidence drops and occlusions.
 */
export class ByteTrackLite {
  private readonly config: TrackerConfig;
  private tracks = new Map<number, InternalTrack>();
  private nextTrackId = 1;
  private lastStepMs: number | null = null;

  constructor(config?: Partial<TrackerConfig>) {
    this.config = { ...DEFAULT_TRACKER_CONFIG, ...config };
  }

  /** Clears all active and lost tracks and resets the track ID sequence. */
  reset(): void {
    this.tracks.clear();
    this.nextTrackId = 1;
    this.lastStepMs = null;
  }

  /** Advances the tracker by one frame of person detections at `timestampMs`. */
  update(
    personDetections: readonly Detection[],
    timestampMs: number,
  ): TrackerStepResult {
    const dtSec =
      this.lastStepMs === null
        ? 0
        : Math.max(0, (timestampMs - this.lastStepMs) / 1000);

    // 1. Predict all existing tracks forward with constant velocity
    const orderedTracks: InternalTrack[] = [];
    for (const track of this.tracks.values()) {
      if (dtSec > 0) {
        const damping =
          track.state === 'lost' ? this.config.lostVelocityDamping : 1;
        track.vx *= damping;
        track.vy *= damping;
        track.bbox = shiftBBox(track.bbox, track.vx * dtSec, track.vy * dtSec);
      }
      track.ageFrames += 1;
      orderedTracks.push(track);
    }

    // 2. Partition detections into high- and low-confidence tiers
    const highDets: Detection[] = [];
    const lowDets: Detection[] = [];
    for (const det of personDetections) {
      if (det.score >= this.config.highScoreThreshold) {
        highDets.push(det);
      } else if (det.score >= this.config.lowScoreThreshold) {
        lowDets.push(det);
      }
    }

    // 3. Stage 1: match all tracks (tracked + lost) against high-confidence detections
    const stage1 = solveIouAssignment(
      orderedTracks,
      highDets,
      this.config.matchIouThreshold,
    );

    const matchedTrackIds = new Set<number>();
    for (const { row, col } of stage1.matchedPairs) {
      const track = orderedTracks[row]!;
      const det = highDets[col]!;
      this.applyMatchedDetection(track, det, timestampMs);
      matchedTrackIds.add(track.trackId);
    }

    // 4. Stage 2 (ByteTrack): match remaining active tracks against low-confidence detections
    const remainingTracked = stage1.unmatchedRows
      .map((row) => orderedTracks[row]!)
      .filter((track) => track.state === 'tracked');

    const stage2 = solveIouAssignment(
      remainingTracked,
      lowDets,
      this.config.secondStageIouThreshold,
    );

    for (const { row, col } of stage2.matchedPairs) {
      const track = remainingTracked[row]!;
      const det = lowDets[col]!;
      this.applyMatchedDetection(track, det, timestampMs);
      matchedTrackIds.add(track.trackId);
    }

    // 5. Mark unmatched tracks as lost and prune expired tracks
    for (const track of orderedTracks) {
      if (matchedTrackIds.has(track.trackId)) {
        continue;
      }
      track.state = 'lost';
      track.missedFrames += 1;
      const lostDurationMs = timestampMs - track.lastSeenMs;
      if (
        lostDurationMs > this.config.maxLostMs ||
        track.missedFrames > this.config.maxLostFrames
      ) {
        this.tracks.delete(track.trackId);
      }
    }

    // 6. Initialize new tracks from unmatched high-confidence detections
    for (const col of stage1.unmatchedCols) {
      const det = highDets[col]!;
      if (det.score < this.config.newTrackThreshold) {
        continue;
      }
      const center = bboxCenter(det.bbox);
      const trackId = this.nextTrackId++;
      this.tracks.set(trackId, {
        trackId,
        bbox: { ...det.bbox },
        score: det.score,
        vx: 0,
        vy: 0,
        state: 'tracked',
        ageFrames: 1,
        hits: 1,
        missedFrames: 0,
        firstSeenMs: timestampMs,
        lastSeenMs: timestampMs,
        lastObservedCenterX: center.x,
        lastObservedCenterY: center.y,
      });
    }

    this.lastStepMs = timestampMs;

    const tracks: TrackedPerson[] = [];
    const lostTracks: TrackedPerson[] = [];
    for (const track of this.tracks.values()) {
      if (track.state === 'tracked') {
        tracks.push(cloneTrack(track));
      } else {
        lostTracks.push(cloneTrack(track));
      }
    }

    tracks.sort((a, b) => a.trackId - b.trackId);
    lostTracks.sort((a, b) => a.trackId - b.trackId);

    return {
      tracks,
      lostTracks,
      totalTrackCount: tracks.length + lostTracks.length,
    };
  }

  private applyMatchedDetection(
    track: InternalTrack,
    det: Detection,
    timestampMs: number,
  ): void {
    const newCenter = bboxCenter(det.bbox);
    const dtSinceSeenSec = Math.max(0, (timestampMs - track.lastSeenMs) / 1000);

    if (dtSinceSeenSec > 0) {
      const instVx = (newCenter.x - track.lastObservedCenterX) / dtSinceSeenSec;
      const instVy = (newCenter.y - track.lastObservedCenterY) / dtSinceSeenSec;
      const alpha = this.config.velocityAlpha;
      track.vx = alpha * instVx + (1 - alpha) * track.vx;
      track.vy = alpha * instVy + (1 - alpha) * track.vy;
    }

    track.bbox = { ...det.bbox };
    track.score = det.score;
    track.state = 'tracked';
    track.hits += 1;
    track.missedFrames = 0;
    track.lastSeenMs = timestampMs;
    track.lastObservedCenterX = newCenter.x;
    track.lastObservedCenterY = newCenter.y;
  }
}
