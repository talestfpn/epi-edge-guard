import { describe, expect, it } from 'vitest';
import {
  CONSTRUCTION_PPE_CLASSES,
  CONSTRUCTION_PPE_CLASS_IDS,
  applyClassAwareNms,
  computeLetterbox,
  decodeYoloOutput,
  detectOutputFormat,
  preprocessRgbaToNchw,
  unletterboxBBox,
  type Detection,
} from '../src/engine';

describe('yoloPreprocess & yoloPostprocess', () => {
  it('computes letterbox and unletterbox round-trip for landscape, portrait, and square inputs at 640 and 416', () => {
    const cases: Array<[number, number, number]> = [
      [1280, 720, 640],
      [720, 1280, 640],
      [640, 640, 640],
      [1280, 720, 416],
      [720, 1280, 416],
    ];

    for (const [srcW, srcH, inputSize] of cases) {
      const lb = computeLetterbox(srcW, srcH, inputSize);
      expect(lb.resizedWidth).toBeLessThanOrEqual(inputSize);
      expect(lb.resizedHeight).toBeLessThanOrEqual(inputSize);

      const original = {
        x1: srcW * 0.2,
        y1: srcH * 0.25,
        x2: srcW * 0.6,
        y2: srcH * 0.85,
      };
      const inModel = {
        x1: original.x1 * lb.scale + lb.padX,
        y1: original.y1 * lb.scale + lb.padY,
        x2: original.x2 * lb.scale + lb.padX,
        y2: original.y2 * lb.scale + lb.padY,
      };
      const recovered = unletterboxBBox(inModel, lb);
      expect(recovered.x1).toBeCloseTo(original.x1, 3);
      expect(recovered.y1).toBeCloseTo(original.y1, 3);
      expect(recovered.x2).toBeCloseTo(original.x2, 3);
      expect(recovered.y2).toBeCloseTo(original.y2, 3);
    }
  });

  it('preprocesses RGBA into normalized NCHW tensor with 114/255 letterbox padding', () => {
    const srcW = 4;
    const srcH = 2;
    const inputSize = 4;
    const rgba = new Uint8Array(srcW * srcH * 4);
    for (let i = 0; i < srcW * srcH; i++) {
      rgba[i * 4] = 255; // R
      rgba[i * 4 + 1] = 128; // G
      rgba[i * 4 + 2] = 0; // B
      rgba[i * 4 + 3] = 255;
    }

    const res = preprocessRgbaToNchw(rgba, srcW, srcH, inputSize, {
      interpolation: 'nearest',
    });
    expect(res.dims).toEqual([1, 3, 4, 4]);
    expect(res.letterbox.padX).toBe(0);
    expect(res.letterbox.padY).toBe(1);

    const plane = inputSize * inputSize;
    const expectedPad = 114 / 255;
    // Top padded row (y = 0)
    expect(res.data[0]).toBeCloseTo(expectedPad, 5);
    expect(res.data[plane]).toBeCloseTo(expectedPad, 5);
    expect(res.data[2 * plane]).toBeCloseTo(expectedPad, 5);

    // Active row (y = 1, x = 0)
    const activeIdx = 1 * inputSize + 0;
    expect(res.data[activeIdx]).toBeCloseTo(1, 5);
    expect(res.data[plane + activeIdx]).toBeCloseTo(128 / 255, 5);
    expect(res.data[2 * plane + activeIdx]).toBeCloseTo(0, 5);
  });

  it('detects output tensor formats and throws on invalid shapes', () => {
    expect(detectOutputFormat([1, 16, 8400], 12, 'auto')).toBe('raw-transposed');
    expect(detectOutputFormat([1, 8400, 16], 12, 'auto')).toBe('raw-row-major');
    expect(detectOutputFormat([1, 300, 6], 12, 'auto')).toBe('end2end-nms-free');
    expect(detectOutputFormat([300, 6], 12, 'yolov10')).toBe('end2end-nms-free');
    expect(detectOutputFormat([1, 16, 3549], 12, 'yolo11')).toBe('raw-transposed');
    expect(() => detectOutputFormat([1, 5, 100], 12, 'auto')).toThrow();
  });

  it('applies class-aware NMS preserving overlapping detections of different classes', () => {
    const dets: Detection[] = [
      {
        classId: CONSTRUCTION_PPE_CLASS_IDS.Person,
        className: 'Person',
        score: 0.92,
        bbox: { x1: 100, y1: 100, x2: 200, y2: 300 },
      },
      {
        classId: CONSTRUCTION_PPE_CLASS_IDS.Person,
        className: 'Person',
        score: 0.75,
        bbox: { x1: 104, y1: 102, x2: 202, y2: 298 },
      },
      {
        classId: CONSTRUCTION_PPE_CLASS_IDS.vest,
        className: 'vest',
        score: 0.88,
        bbox: { x1: 102, y1: 105, x2: 198, y2: 295 },
      },
    ];

    const kept = applyClassAwareNms(dets, 0.45, 50);
    expect(kept).toHaveLength(2);
    expect(kept.map((d) => d.className)).toEqual(['Person', 'vest']);
  });

  it('decodes raw transposed [1, 16, N] (YOLOv8n/YOLO11n) output with NMS and unletterbox', () => {
    const lb = computeLetterbox(1280, 720, 640); // scale=0.5, padX=0, padY=140
    const numClasses = CONSTRUCTION_PPE_CLASSES.length;
    const numAnchors = 4;
    const tensor = new Float32Array((4 + numClasses) * numAnchors);

    const writeAnchor = (
      idx: number,
      cx: number,
      cy: number,
      w: number,
      h: number,
      classId: number,
      score: number,
    ) => {
      tensor[0 * numAnchors + idx] = cx;
      tensor[1 * numAnchors + idx] = cy;
      tensor[2 * numAnchors + idx] = w;
      tensor[3 * numAnchors + idx] = h;
      tensor[(4 + classId) * numAnchors + idx] = score;
    };

    // Two overlapping Person boxes (should be suppressed to higher score)
    writeAnchor(0, 200, 290, 100, 200, CONSTRUCTION_PPE_CLASS_IDS.Person, 0.9);
    writeAnchor(1, 202, 292, 100, 200, CONSTRUCTION_PPE_CLASS_IDS.Person, 0.7);
    // Helmet inside head region
    writeAnchor(2, 200, 195, 40, 30, CONSTRUCTION_PPE_CLASS_IDS.helmet, 0.85);
    // Low confidence below threshold
    writeAnchor(3, 500, 300, 50, 50, CONSTRUCTION_PPE_CLASS_IDS.vest, 0.1);

    const decoded = decodeYoloOutput(tensor, [1, 16, numAnchors], lb, {
      confThreshold: 0.25,
      iouThreshold: 0.45,
    });

    expect(decoded.format).toBe('raw-transposed');
    expect(decoded.nmsApplied).toBe(true);
    expect(decoded.rawCandidateCount).toBe(3);
    expect(decoded.detections).toHaveLength(2);

    const person = decoded.detections.find((d) => d.className === 'Person')!;
    // Model [150..250] x [190..390] -> scale=0.5, padY=140 -> orig [300..500] x [100..500]
    expect(person.bbox.x1).toBeCloseTo(300, 3);
    expect(person.bbox.y1).toBeCloseTo(100, 3);
    expect(person.bbox.x2).toBeCloseTo(500, 3);
    expect(person.bbox.y2).toBeCloseTo(500, 3);
  });

  it('decodes raw row-major [1, N, 16] output identically', () => {
    const lb = computeLetterbox(640, 640, 640);
    const stride = 4 + CONSTRUCTION_PPE_CLASSES.length;
    const numAnchors = 2;
    const tensor = new Float32Array(numAnchors * stride);

    // Anchor 0: vest
    tensor[0] = 320;
    tensor[1] = 320;
    tensor[2] = 80;
    tensor[3] = 100;
    tensor[4 + CONSTRUCTION_PPE_CLASS_IDS.vest] = 0.82;

    const decoded = decodeYoloOutput(tensor, [1, numAnchors, stride], lb);
    expect(decoded.format).toBe('raw-row-major');
    expect(decoded.nmsApplied).toBe(true);
    expect(decoded.detections).toHaveLength(1);
    expect(decoded.detections[0]!.className).toBe('vest');
    expect(decoded.detections[0]!.bbox).toEqual({
      x1: 280,
      y1: 270,
      x2: 360,
      y2: 370,
    });
  });

  it('decodes YOLOv10n end-to-end [1, K, 6] output without applying NMS', () => {
    const lb = computeLetterbox(1280, 720, 640);
    const numRows = 4;
    const tensor = new Float32Array(numRows * 6);

    // Row 0: Person
    tensor.set([100, 200, 200, 400, 0.91, CONSTRUCTION_PPE_CLASS_IDS.Person], 0);
    // Row 1: Overlapping Person intentionally preserved because NMS is disabled for YOLOv10
    tensor.set([102, 202, 202, 402, 0.86, CONSTRUCTION_PPE_CLASS_IDS.Person], 6);
    // Row 2: Below threshold
    tensor.set([10, 10, 50, 50, 0.12, CONSTRUCTION_PPE_CLASS_IDS.helmet], 12);
    // Row 3: Zero-padding row from ONNX fixed K=300 export
    tensor.set([0, 0, 0, 0, 0, 0], 18);

    const decoded = decodeYoloOutput(tensor, [1, numRows, 6], lb, {
      architecture: 'auto',
      confThreshold: 0.25,
    });

    expect(decoded.format).toBe('end2end-nms-free');
    expect(decoded.nmsApplied).toBe(false);
    expect(decoded.detections).toHaveLength(2);
    expect(decoded.detections[0]!.score).toBeCloseTo(0.91, 5);
    expect(decoded.detections[0]!.bbox.y1).toBeCloseTo(120, 3); // (200 - 140) / 0.5
  });
});
