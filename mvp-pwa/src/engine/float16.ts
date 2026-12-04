const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

/**
 * Converts a single IEEE-754 binary32 number into IEEE-754 binary16 bit pattern
 * (`uint16`), handling zero, `-0`, subnormals, round-to-nearest-even, `Infinity`, and `NaN`.
 */
export function float32ToFloat16Bits(value: number): number {
  f32Scratch[0] = value;
  const x = u32Scratch[0]!;
  const sign = (x >>> 16) & 0x8000;
  const mantissa = x & 0x007fffff;
  const exp = (x >>> 23) & 0xff;

  if (exp === 0xff) {
    if (mantissa !== 0) {
      return sign | 0x7e00 | (mantissa >>> 13);
    }
    return sign | 0x7c00;
  }

  const newExp = exp - 127 + 15;
  if (newExp >= 31) {
    return sign | 0x7c00;
  }

  if (newExp <= 0) {
    if (newExp < -10) {
      return sign;
    }
    const fullMant = mantissa | 0x00800000;
    const shift = 14 - newExp;
    let halfMant = fullMant >>> shift;
    const remainder = fullMant & ((1 << shift) - 1);
    const halfway = 1 << (shift - 1);
    if (remainder > halfway || (remainder === halfway && (halfMant & 1) !== 0)) {
      halfMant += 1;
    }
    return sign | halfMant;
  }

  let half = sign | (newExp << 10) | (mantissa >>> 13);
  const roundBit = mantissa & 0x1000;
  const stickyBits = mantissa & 0x0fff;
  if (roundBit !== 0 && (stickyBits !== 0 || (half & 1) !== 0)) {
    half += 1;
  }
  return half & 0xffff;
}

/**
 * Converts an IEEE-754 binary16 bit pattern (`uint16`) back to a JavaScript number (`binary32`).
 */
export function float16BitsToFloat32(bits: number): number {
  const h = bits & 0xffff;
  const sign = (h & 0x8000) << 16;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x03ff;

  let f32Bits: number;
  if (exp === 0) {
    if (mant === 0) {
      f32Bits = sign;
    } else {
      let e = -1;
      let m = mant;
      do {
        e += 1;
        m <<= 1;
      } while ((m & 0x0400) === 0);
      m &= 0x03ff;
      f32Bits = sign | ((127 - 15 - e) << 23) | (m << 13);
    }
  } else if (exp === 0x1f) {
    f32Bits = sign | 0x7f800000 | (mant << 13);
  } else {
    f32Bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }

  u32Scratch[0] = f32Bits >>> 0;
  return f32Scratch[0]!;
}

/** Converts a `Float32Array` buffer to an IEEE-754 binary16 `Uint16Array`. */
export function float32ToFloat16Array(input: Float32Array): Uint16Array {
  const out = new Uint16Array(input.length);
  for (let i = 0; i < input.length; i++) {
    out[i] = float32ToFloat16Bits(input[i]!);
  }
  return out;
}

/** Converts an IEEE-754 binary16 `Uint16Array` buffer to a `Float32Array`. */
export function float16ToFloat32Array(input: Uint16Array): Float32Array {
  const out = new Float32Array(input.length);
  for (let i = 0; i < input.length; i++) {
    out[i] = float16BitsToFloat32(input[i]!);
  }
  return out;
}
