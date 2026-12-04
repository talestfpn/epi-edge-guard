import { describe, expect, it } from 'vitest';
import {
  ByteTrackLite,
  CONSTRUCTION_PPE_CLASS_IDS,
  type BBox,
  type Detection,
} from '../src/engine';

function personDet(bbox: BBox, score = 0.9): Detection {
  return {
    classId: CONSTRUCTION_PPE_CLASS_IDS.Person,
    className: 'Person',
    score,
    bbox,
  };
}

describe('ByteTrackLite', () => {
  it('maintains stable trackId while a worker moves across frames', () => {
    const tracker = new ByteTrackLite();
    let x = 100;
    let firstId: number | null = null;

    for (let f = 0; f < 10; f++) {
      const res = tracker.update(
        [personDet({ x1: x, y1: 100, x2: x + 80, y2: 300 }, 0.9)],
        f * 100,
      );
      expect(res.tracks).toHaveLength(1);
      if (firstId === null) {
        firstId = res.tracks[0]!.trackId;
      } else {
        expect(res.tracks[0]!.trackId).toBe(firstId);
      }
      x += 10;
    }
  });

  it('retains trackId via ByteTrack Stage 2 during brief confidence drops (0.25)', () => {
    const tracker = new ByteTrackLite({
      highScoreThreshold: 0.5,
      lowScoreThreshold: 0.15,
    });

    const s1 = tracker.update(
      [personDet({ x1: 200, y1: 150, x2: 290, y2: 400 }, 0.88)],
      0,
    );
    const id = s1.tracks[0]!.trackId;

    // Low-confidence detection in Stage 2 band [0.15, 0.50)
    const s2 = tracker.update(
      [personDet({ x1: 206, y1: 150, x2: 296, y2: 400 }, 0.25)],
      100,
    );
    expect(s2.tracks).toHaveLength(1);
    expect(s2.tracks[0]!.trackId).toBe(id);

    // Recovers to high confidence without issuing a new ID
    const s3 = tracker.update(
      [personDet({ x1: 212, y1: 150, x2: 302, y2: 400 }, 0.85)],
      200,
    );
    expect(s3.tracks).toHaveLength(1);
    expect(s3.tracks[0]!.trackId).toBe(id);
  });

  it('survives brief full occlusion and expires after maxLostMs', () => {
    const tracker = new ByteTrackLite({ maxLostMs: 400, maxLostFrames: 10 });

    const f0 = tracker.update(
      [personDet({ x1: 100, y1: 100, x2: 180, y2: 300 }, 0.9)],
      0,
    );
    const originalId = f0.tracks[0]!.trackId;

    // 200 ms occlusion -> track is lost, not deleted yet
    const f1 = tracker.update([], 200);
    expect(f1.tracks).toHaveLength(0);
    expect(f1.lostTracks).toHaveLength(1);

    // Reappears within maxLostMs -> keeps original trackId
    const f2 = tracker.update(
      [personDet({ x1: 105, y1: 100, x2: 185, y2: 300 }, 0.9)],
      300,
    );
    expect(f2.tracks).toHaveLength(1);
    expect(f2.tracks[0]!.trackId).toBe(originalId);

    // Long disappearance exceeding maxLostMs (400 ms) -> pruned and reassigned
    tracker.update([], 500);
    const f4 = tracker.update([], 800);
    expect(f4.lostTracks).toHaveLength(0);

    const f5 = tracker.update(
      [personDet({ x1: 105, y1: 100, x2: 185, y2: 300 }, 0.9)],
      900,
    );
    expect(f5.tracks[0]!.trackId).toBeGreaterThan(originalId);
  });

  it('tracks multiple workers simultaneously without swapping IDs', () => {
    const tracker = new ByteTrackLite();
    const initial = tracker.update(
      [
        personDet({ x1: 100, y1: 100, x2: 180, y2: 320 }, 0.92),
        personDet({ x1: 400, y1: 120, x2: 480, y2: 340 }, 0.89),
      ],
      0,
    );
    const leftId = initial.tracks.find((t) => t.bbox.x1 < 200)!.trackId;
    const rightId = initial.tracks.find((t) => t.bbox.x1 > 300)!.trackId;

    // Reverse detection order in input array
    const next = tracker.update(
      [
        personDet({ x1: 412, y1: 120, x2: 492, y2: 340 }, 0.91),
        personDet({ x1: 112, y1: 100, x2: 192, y2: 320 }, 0.9),
      ],
      100,
    );
    expect(next.tracks.find((t) => t.bbox.x1 < 200)!.trackId).toBe(leftId);
    expect(next.tracks.find((t) => t.bbox.x1 > 300)!.trackId).toBe(rightId);
  });
});
