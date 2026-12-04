import { describe, expect, it } from 'vitest';
import {
  CONSTRUCTION_PPE_CLASS_IDS,
  associatePpeToWorkers,
  type BBox,
  type Detection,
  type RiskZone,
  type TrackedPerson,
} from '../src/engine';

function makeTrack(trackId: number, bbox: BBox): TrackedPerson {
  return {
    trackId,
    bbox,
    score: 0.9,
    vx: 0,
    vy: 0,
    state: 'tracked',
    ageFrames: 1,
    hits: 1,
    missedFrames: 0,
    firstSeenMs: 0,
    lastSeenMs: 0,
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

describe('anatomicalAssociation', () => {
  const frameWidth = 1280;
  const frameHeight = 720;

  it('associates protruding helmet, vest, goggles, gloves, and boots to proper anatomical regions', () => {
    const worker = makeTrack(1, { x1: 300, y1: 200, x2: 400, y2: 500 }); // W=100, H=300
    const dets: Detection[] = [
      // Helmet protruding above y1=200 (still inside y1 - 0.15*H = 155)
      makeDet('helmet', 0.9, { x1: 325, y1: 170, x2: 375, y2: 225 }),
      makeDet('goggles', 0.85, { x1: 332, y1: 220, x2: 368, y2: 245 }),
      makeDet('vest', 0.92, { x1: 315, y1: 270, x2: 385, y2: 375 }),
      makeDet('gloves', 0.8, { x1: 292, y1: 350, x2: 318, y2: 385 }),
      makeDet('boots', 0.81, { x1: 318, y1: 465, x2: 350, y2: 510 }),
    ];

    const [obs] = associatePpeToWorkers([worker], dets, {
      requiredPpe: ['helmet', 'vest', 'goggles', 'gloves', 'boots'],
      frameWidth,
      frameHeight,
    });

    expect(obs!.rawNonCompliant).toBe(false);
    expect(obs!.missingItems).toEqual([]);
    expect(obs!.items.helmet.status).toBe('present');
    expect(obs!.items.vest.status).toBe('present');
    expect(obs!.items.goggles.status).toBe('present');
    expect(obs!.items.gloves.status).toBe('present');
    expect(obs!.items.boots.status).toBe('present');
  });

  it('rejects a helmet sitting on the ground outside the worker head region', () => {
    const worker = makeTrack(1, { x1: 300, y1: 200, x2: 400, y2: 500 });
    const dets: Detection[] = [
      makeDet('helmet', 0.95, { x1: 325, y1: 455, x2: 375, y2: 495 }),
      makeDet('vest', 0.91, { x1: 315, y1: 270, x2: 385, y2: 375 }),
    ];

    const [obs] = associatePpeToWorkers([worker], dets, {
      frameWidth,
      frameHeight,
    });

    expect(obs!.items.helmet.status).toBe('missing');
    expect(obs!.missingItems).toEqual(['helmet']);
    expect(obs!.rawNonCompliant).toBe(true);
  });

  it('enforces exclusive PPE assignment so one helmet cannot satisfy two adjacent workers', () => {
    const left = makeTrack(1, { x1: 200, y1: 200, x2: 300, y2: 500 });
    const right = makeTrack(2, { x1: 290, y1: 200, x2: 390, y2: 500 });
    const dets: Detection[] = [
      // Centered cleanly on left worker's head, overlapping right worker's padded head region slightly
      makeDet('helmet', 0.9, { x1: 245, y1: 185, x2: 295, y2: 230 }),
      makeDet('vest', 0.9, { x1: 215, y1: 270, x2: 285, y2: 375 }),
      makeDet('vest', 0.9, { x1: 305, y1: 270, x2: 375, y2: 375 }),
    ];

    const obs = associatePpeToWorkers([left, right], dets, {
      frameWidth,
      frameHeight,
    });

    expect(obs[0]!.items.helmet.status).toBe('present');
    expect(obs[1]!.items.helmet.status).toBe('missing');
  });

  it('resolves competing positive and explicit negative detections by confidence and respects requiredPpe changes', () => {
    const worker = makeTrack(1, { x1: 300, y1: 200, x2: 400, y2: 500 });
    const dets: Detection[] = [
      makeDet('helmet', 0.42, { x1: 325, y1: 180, x2: 375, y2: 230 }),
      makeDet('no_helmet', 0.87, { x1: 325, y1: 180, x2: 375, y2: 230 }),
      makeDet('vest', 0.9, { x1: 315, y1: 270, x2: 385, y2: 375 }),
    ];

    const [obsDefault] = associatePpeToWorkers([worker], dets, {
      frameWidth,
      frameHeight,
    });
    expect(obsDefault!.items.helmet.status).toBe('explicit_violation');
    expect(obsDefault!.missingItems).toEqual(['helmet']);
    expect(obsDefault!.rawNonCompliant).toBe(true);

    // When only vest is required, worker is compliant
    const [obsVestOnly] = associatePpeToWorkers([worker], dets, {
      requiredPpe: ['vest'],
      frameWidth,
      frameHeight,
    });
    expect(obsVestOnly!.missingItems).toEqual([]);
    expect(obsVestOnly!.rawNonCompliant).toBe(false);
  });

  it('applies Risk Zone geofencing at the ground-contact foot point', () => {
    const insideWorker = makeTrack(1, { x1: 150, y1: 200, x2: 250, y2: 500 }); // foot (200, 500)
    const outsideWorker = makeTrack(2, { x1: 800, y1: 200, x2: 900, y2: 500 }); // foot (850, 500)
    const zone: RiskZone = {
      id: 'z',
      name: 'Restricted',
      enabled: true,
      normalized: false,
      points: [
        { x: 50, y: 100 },
        { x: 500, y: 100 },
        { x: 500, y: 600 },
        { x: 50, y: 600 },
      ],
    };

    const obs = associatePpeToWorkers([insideWorker, outsideWorker], [], {
      riskZone: zone,
      frameWidth,
      frameHeight,
    });

    expect(obs[0]!.inRiskZone).toBe(true);
    expect(obs[0]!.rawNonCompliant).toBe(true);
    expect(obs[1]!.inRiskZone).toBe(false);
    expect(obs[1]!.rawNonCompliant).toBe(false);
  });
});
