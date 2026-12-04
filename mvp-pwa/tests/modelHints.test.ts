import { describe, expect, it } from 'vitest';
import {
  CONSTRUCTION_PPE_CLASS_IDS,
  RECORDED_ABLATION_CSV_HEADER,
  inferModelHintsFromFilename,
  recordedAblationToCsv,
  runRecordedTemporalSweep,
  type BBox,
  type Detection,
  type RecordedDetectionFrame,
} from '../src/engine';

function det(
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

describe('modelHints & recorded temporal sweep', () => {
  it('infers architecture, precision, and input size hints from ONNX filenames', () => {
    expect(inferModelHintsFromFilename('yolov8n_ppe_640.onnx')).toEqual({
      modelId: 'yolov8n_ppe_640',
      architecture: 'yolov8',
      precision: 'fp32',
      inputSize: 640,
    });

    expect(inferModelHintsFromFilename('/models/yolov10n_fp16_416.onnx')).toEqual({
      modelId: 'yolov10n_fp16_416',
      architecture: 'yolov10',
      precision: 'fp16',
      inputSize: 416,
    });

    expect(inferModelHintsFromFilename('yolo11n_int8.onnx')).toEqual({
      modelId: 'yolo11n_int8',
      architecture: 'yolo11',
      precision: 'int8',
      inputSize: 640,
    });

    expect(inferModelHintsFromFilename('custom.onnx')).toEqual({
      modelId: 'custom',
      architecture: 'auto',
      precision: 'fp32',
      inputSize: 640,
    });
  });

  it('sweeps temporal thresholds over recorded detection frames and exports CSV', () => {
    const frames: RecordedDetectionFrame[] = [];
    // 50 frames at 100 ms: brief 200 ms flicker at t=500..600, then real violation t=1500..4900
    for (let i = 0; i < 50; i++) {
      const timestampMs = i * 100;
      const isFlicker = timestampMs === 500 || timestampMs === 600;
      const isSustained = timestampMs >= 1500;
      const detections: Detection[] = [
        det('Person', 0.92, { x1: 200, y1: 150, x2: 300, y2: 450 }),
        det('vest', 0.9, { x1: 215, y1: 210, x2: 285, y2: 330 }),
      ];
      if (!isFlicker && !isSustained) {
        detections.push(
          det('helmet', 0.89, { x1: 225, y1: 140, x2: 275, y2: 190 }),
        );
      }

      frames.push({
        frameIndex: i,
        timestampMs,
        frameWidth: 1280,
        frameHeight: 720,
        detections,
      });
    }

    const sweep = runRecordedTemporalSweep(frames, [0, 1000, 3000], {
      requiredPpe: ['helmet', 'vest'],
    });

    expect(sweep).toHaveLength(3);
    expect(sweep[0]!.rawAlertTriggers).toBe(2);
    expect(sweep[0]!.confirmedAlertTriggers).toBe(2);
    expect(sweep[0]!.alertReductionRate).toBe(0);

    expect(sweep[1]!.confirmedAlertTriggers).toBe(1);
    expect(sweep[1]!.alertReductionRate).toBe(0.5);
    expect(sweep[1]!.meanDetectionDelayMs).toBe(1000);

    expect(sweep[2]!.confirmedAlertTriggers).toBe(1);
    expect(sweep[2]!.meanDetectionDelayMs).toBe(3000);

    const csv = recordedAblationToCsv(sweep);
    const rows = csv.split('\n');
    expect(rows).toHaveLength(4);
    expect(rows[0]).toBe(RECORDED_ABLATION_CSV_HEADER);
  });
});
