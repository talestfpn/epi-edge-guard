import { describe, expect, it } from 'vitest';
import {
  float16BitsToFloat32,
  float16ToFloat32Array,
  float32ToFloat16Array,
  float32ToFloat16Bits,
} from '../src/engine';

describe('float16 IEEE-754 conversions', () => {
  it('handles zero, negative zero, infinities, and NaN accurately', () => {
    const posZero = float16BitsToFloat32(float32ToFloat16Bits(0));
    expect(posZero).toBe(0);
    expect(Object.is(posZero, -0)).toBe(false);

    const negZero = float16BitsToFloat32(float32ToFloat16Bits(-0));
    expect(Object.is(negZero, -0)).toBe(true);

    expect(float16BitsToFloat32(float32ToFloat16Bits(Infinity))).toBe(Infinity);
    expect(float16BitsToFloat32(float32ToFloat16Bits(-Infinity))).toBe(-Infinity);
    expect(float16BitsToFloat32(float32ToFloat16Bits(70000))).toBe(Infinity);
    expect(Number.isNaN(float16BitsToFloat32(float32ToFloat16Bits(NaN)))).toBe(
      true,
    );
  });

  it('round-trips normalized pixel values, negative numbers, 640, and subnormals', () => {
    const input = new Float32Array([
      0,
      114 / 255,
      0.5,
      1.0,
      -0.75,
      640,
      1e-5, // subnormal in binary16
      1e-9, // underflows to 0
    ]);

    const f16 = float32ToFloat16Array(input);
    expect(f16).toBeInstanceOf(Uint16Array);
    expect(f16).toHaveLength(input.length);

    const out = float16ToFloat32Array(f16);
    expect(out).toBeInstanceOf(Float32Array);

    expect(out[0]).toBe(0);
    expect(out[1]).toBeCloseTo(114 / 255, 3);
    expect(out[2]).toBe(0.5);
    expect(out[3]).toBe(1.0);
    expect(out[4]).toBe(-0.75);
    expect(out[5]).toBe(640);
    expect(out[6]).toBeCloseTo(1e-5, 6);
    expect(out[7]).toBe(0);
  });
});
