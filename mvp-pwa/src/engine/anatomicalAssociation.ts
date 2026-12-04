import {
  bboxCenter,
  bboxFootPoint,
  bboxHeight,
  bboxWidth,
  computeIoA,
  isPointInRiskZone,
} from './geometry';
import {
  DEFAULT_REQUIRED_PPE,
  PPE_CLASS_MAP,
  PPE_ITEM_TYPES,
  type AssociatePpeOptions,
  type BBox,
  type Detection,
  type ItemComplianceStatus,
  type PPEItemAssociation,
  type PPEItemType,
  type TrackedPerson,
  type WorkerObservation,
} from './types';

interface RegionFractions {
  leftPadRatio: number;
  rightPadRatio: number;
  topOffsetRatio: number;
  bottomOffsetRatio: number;
  relativeToBottom?: boolean;
}

const ANATOMICAL_FRACTIONS: Record<PPEItemType, RegionFractions> = {
  helmet: {
    leftPadRatio: 0.1,
    rightPadRatio: 0.1,
    topOffsetRatio: -0.15,
    bottomOffsetRatio: 0.3,
  },
  goggles: {
    leftPadRatio: 0.05,
    rightPadRatio: 0.05,
    topOffsetRatio: 0.02,
    bottomOffsetRatio: 0.28,
  },
  vest: {
    leftPadRatio: 0.05,
    rightPadRatio: 0.05,
    topOffsetRatio: 0.15,
    bottomOffsetRatio: 0.68,
  },
  gloves: {
    leftPadRatio: 0.2,
    rightPadRatio: 0.2,
    topOffsetRatio: 0.22,
    bottomOffsetRatio: 0.85,
  },
  boots: {
    leftPadRatio: 0.1,
    rightPadRatio: 0.1,
    topOffsetRatio: 0.7,
    bottomOffsetRatio: 0.1,
    relativeToBottom: true,
  },
};

/**
 * Computes the proportional anatomical sub-region of a worker bounding box
 * expected to contain a given PPE item.
 */
export function computeAnatomicalRegion(
  personBBox: BBox,
  item: PPEItemType,
): BBox {
  const w = bboxWidth(personBBox);
  const h = bboxHeight(personBBox);
  const spec = ANATOMICAL_FRACTIONS[item];

  return {
    x1: personBBox.x1 - spec.leftPadRatio * w,
    y1: personBBox.y1 + spec.topOffsetRatio * h,
    x2: personBBox.x2 + spec.rightPadRatio * w,
    y2: spec.relativeToBottom
      ? personBBox.y2 + spec.bottomOffsetRatio * h
      : personBBox.y1 + spec.bottomOffsetRatio * h,
  };
}

interface CandidateMatch {
  trackIdx: number;
  detIdx: number;
  ioa: number;
  affinity: number;
  detScore: number;
}

function matchPolarityExclusive(
  tracks: readonly TrackedPerson[],
  regions: readonly BBox[],
  detections: readonly Detection[],
  minIoA: number,
  minCenterIoA: number,
): Array<{ detection: Detection; ioa: number; affinity: number } | null> {
  const assigned: Array<{
    detection: Detection;
    ioa: number;
    affinity: number;
  } | null> = new Array(tracks.length).fill(null);

  if (tracks.length === 0 || detections.length === 0) {
    return assigned;
  }

  const candidates: CandidateMatch[] = [];

  for (let t = 0; t < tracks.length; t++) {
    const region = regions[t]!;
    const regionCenterX = (region.x1 + region.x2) / 2;
    const halfW = Math.max(1, (region.x2 - region.x1) / 2);

    for (let d = 0; d < detections.length; d++) {
      const det = detections[d]!;
      const ioa = computeIoA(det.bbox, region);
      const center = bboxCenter(det.bbox);
      const centerInside =
        center.x >= region.x1 &&
        center.x <= region.x2 &&
        center.y >= region.y1 &&
        center.y <= region.y2;

      if (ioa < minIoA && !(centerInside && ioa >= minCenterIoA)) {
        continue;
      }

      const horizDist = Math.min(1, Math.abs(center.x - regionCenterX) / halfW);
      const horizProx = 1 - horizDist;
      const affinity = 0.7 * ioa + 0.3 * horizProx;

      candidates.push({
        trackIdx: t,
        detIdx: d,
        ioa,
        affinity,
        detScore: det.score,
      });
    }
  }

  candidates.sort((a, b) => {
    if (b.affinity !== a.affinity) {
      return b.affinity - a.affinity;
    }
    if (b.detScore !== a.detScore) {
      return b.detScore - a.detScore;
    }
    return tracks[a.trackIdx]!.trackId - tracks[b.trackIdx]!.trackId;
  });

  const usedDetections = new Set<number>();
  for (const cand of candidates) {
    if (usedDetections.has(cand.detIdx) || assigned[cand.trackIdx] !== null) {
      continue;
    }
    usedDetections.add(cand.detIdx);
    assigned[cand.trackIdx] = {
      detection: detections[cand.detIdx]!,
      ioa: cand.ioa,
      affinity: cand.affinity,
    };
  }

  return assigned;
}

function resolveItemStatus(
  positiveMatch: { detection: Detection; ioa: number; affinity: number } | null,
  negativeMatch: { detection: Detection; ioa: number; affinity: number } | null,
): ItemComplianceStatus {
  if (positiveMatch && negativeMatch) {
    return positiveMatch.detection.score >= negativeMatch.detection.score
      ? 'present'
      : 'explicit_violation';
  }
  if (positiveMatch) {
    return 'present';
  }
  if (negativeMatch) {
    return 'explicit_violation';
  }
  return 'missing';
}

/**
 * Associates detected PPE (positive and explicit `no_*` classes) to tracked workers
 * using proportional anatomical sub-regions, exclusive detection assignment, and
 * Risk Zone geofencing evaluated at each worker's ground-contact foot point.
 */
export function associatePpeToWorkers(
  tracks: readonly TrackedPerson[],
  ppeDetections: readonly Detection[],
  options: AssociatePpeOptions,
): WorkerObservation[] {
  const minIoA = options.minIoA ?? 0.35;
  const minCenterIoA = options.minCenterIoA ?? 0.2;
  const requiredPpe = options.requiredPpe ?? DEFAULT_REQUIRED_PPE;

  const byClassName = new Map<string, Detection[]>();
  for (const det of ppeDetections) {
    const list = byClassName.get(det.className);
    if (list) {
      list.push(det);
    } else {
      byClassName.set(det.className, [det]);
    }
  }

  const perTrackItems = tracks.map(() => ({} as Record<PPEItemType, PPEItemAssociation>));

  for (const item of PPE_ITEM_TYPES) {
    const { positive, negative } = PPE_CLASS_MAP[item];
    const regions = tracks.map((track) => computeAnatomicalRegion(track.bbox, item));
    const posDets = byClassName.get(positive) ?? [];
    const negDets = byClassName.get(negative) ?? [];

    const posMatches = matchPolarityExclusive(
      tracks,
      regions,
      posDets,
      minIoA,
      minCenterIoA,
    );
    const negMatches = matchPolarityExclusive(
      tracks,
      regions,
      negDets,
      minIoA,
      minCenterIoA,
    );

    for (let t = 0; t < tracks.length; t++) {
      const pos = posMatches[t]!;
      const neg = negMatches[t]!;
      const status = resolveItemStatus(pos, neg);
      const primary = status === 'explicit_violation' ? (neg ?? pos) : (pos ?? neg);

      perTrackItems[t]![item] = {
        item,
        status,
        positiveDetection: pos?.detection ?? null,
        negativeDetection: neg?.detection ?? null,
        anatomicalRegion: regions[t]!,
        ioa: primary?.ioa ?? 0,
        affinity: primary?.affinity ?? 0,
      };
    }
  }

  return tracks.map((track, idx) => {
    const items = perTrackItems[idx]!;
    const footPoint = bboxFootPoint(track.bbox);
    const inRiskZone = isPointInRiskZone(
      footPoint,
      options.riskZone,
      options.frameWidth,
      options.frameHeight,
    );
    const missingItems = requiredPpe.filter(
      (item) => items[item].status !== 'present',
    );
    const rawNonCompliant = inRiskZone && missingItems.length > 0;

    return {
      trackId: track.trackId,
      personBBox: { ...track.bbox },
      personScore: track.score,
      footPoint,
      inRiskZone,
      requiredPpe: [...requiredPpe],
      items,
      missingItems,
      rawNonCompliant,
    };
  });
}
