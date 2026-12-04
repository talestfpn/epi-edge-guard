import { clampBBox } from './geometry';
import type {
  BBox,
  LetterboxInfo,
  PreprocessOptions,
  PreprocessResult,
} from './types';

/**
 * Computes aspect-ratio-preserving letterbox resize and padding parameters
 * for a square YOLO model input (`inputSize x inputSize`).
 */
export function computeLetterbox(
  srcWidth: number,
  srcHeight: number,
  inputSize: number,
): LetterboxInfo {
  if (srcWidth <= 0 || srcHeight <= 0 || inputSize <= 0) {
    throw new Error(
      `Invalid dimensions for letterbox: src=${srcWidth}x${srcHeight}, inputSize=${inputSize}`,
    );
  }

  const scale = Math.min(inputSize / srcWidth, inputSize / srcHeight);
  const resizedWidth = Math.max(1, Math.round(srcWidth * scale));
  const resizedHeight = Math.max(1, Math.round(srcHeight * scale));
  const padX = Math.floor((inputSize - resizedWidth) / 2);
  const padY = Math.floor((inputSize - resizedHeight) / 2);

  return {
    srcWidth,
    srcHeight,
    inputSize,
    scale,
    resizedWidth,
    resizedHeight,
    padX,
    padY,
  };
}

/**
 * Converts an RGBA byte buffer into a normalized NCHW `Float32Array` (`[1, 3, S, S]`)
 * in `[0, 1]` using Ultralytics-compatible letterbox padding (default gray `114/255`).
 */
export function preprocessRgbaToNchw(
  rgba: Uint8Array | Uint8ClampedArray,
  srcWidth: number,
  srcHeight: number,
  inputSize: number,
  options?: PreprocessOptions,
): PreprocessResult {
  const expectedLength = srcWidth * srcHeight * 4;
  if (rgba.length < expectedLength) {
    throw new Error(
      `RGBA buffer too small: expected at least ${expectedLength} bytes, got ${rgba.length}`,
    );
  }

  const padValue = options?.padValue ?? 114;
  const interpolation = options?.interpolation ?? 'bilinear';
  const letterbox = computeLetterbox(srcWidth, srcHeight, inputSize);

  const planeSize = inputSize * inputSize;
  const data = new Float32Array(3 * planeSize);
  const padNorm = padValue / 255;
  data.fill(padNorm);

  const { resizedWidth, resizedHeight, padX, padY } = letterbox;
  const inv255 = 1 / 255;

  for (let dy = 0; dy < resizedHeight; dy++) {
    const outRowOffset = (padY + dy) * inputSize + padX;

    if (interpolation === 'nearest') {
      const sy = Math.min(
        srcHeight - 1,
        Math.floor(((dy + 0.5) * srcHeight) / resizedHeight),
      );
      const srcRowOffset = sy * srcWidth;

      for (let dx = 0; dx < resizedWidth; dx++) {
        const sx = Math.min(
          srcWidth - 1,
          Math.floor(((dx + 0.5) * srcWidth) / resizedWidth),
        );
        const rgbaIdx = (srcRowOffset + sx) * 4;
        const outIdx = outRowOffset + dx;

        data[outIdx] = rgba[rgbaIdx]! * inv255;
        data[planeSize + outIdx] = rgba[rgbaIdx + 1]! * inv255;
        data[2 * planeSize + outIdx] = rgba[rgbaIdx + 2]! * inv255;
      }
      continue;
    }

    const srcYFloat = Math.min(
      srcHeight - 1,
      Math.max(0, ((dy + 0.5) * srcHeight) / resizedHeight - 0.5),
    );
    const y0 = Math.floor(srcYFloat);
    const y1 = Math.min(srcHeight - 1, y0 + 1);
    const wy = srcYFloat - y0;
    const wy0 = 1 - wy;

    for (let dx = 0; dx < resizedWidth; dx++) {
      const srcXFloat = Math.min(
        srcWidth - 1,
        Math.max(0, ((dx + 0.5) * srcWidth) / resizedWidth - 0.5),
      );
      const x0 = Math.floor(srcXFloat);
      const x1 = Math.min(srcWidth - 1, x0 + 1);
      const wx = srcXFloat - x0;
      const wx0 = 1 - wx;

      const idx00 = (y0 * srcWidth + x0) * 4;
      const idx10 = (y0 * srcWidth + x1) * 4;
      const idx01 = (y1 * srcWidth + x0) * 4;
      const idx11 = (y1 * srcWidth + x1) * 4;

      const w00 = wx0 * wy0;
      const w10 = wx * wy0;
      const w01 = wx0 * wy;
      const w11 = wx * wy;

      const r =
        rgba[idx00]! * w00 +
        rgba[idx10]! * w10 +
        rgba[idx01]! * w01 +
        rgba[idx11]! * w11;
      const g =
        rgba[idx00 + 1]! * w00 +
        rgba[idx10 + 1]! * w10 +
        rgba[idx01 + 1]! * w01 +
        rgba[idx11 + 1]! * w11;
      const b =
        rgba[idx00 + 2]! * w00 +
        rgba[idx10 + 2]! * w10 +
        rgba[idx01 + 2]! * w01 +
        rgba[idx11 + 2]! * w11;

      const outIdx = outRowOffset + dx;
      data[outIdx] = r * inv255;
      data[planeSize + outIdx] = g * inv255;
      data[2 * planeSize + outIdx] = b * inv255;
    }
  }

  return {
    data,
    dims: [1, 3, inputSize, inputSize] as const,
    letterbox,
  };
}

/**
 * Maps a bounding box from model input coordinates (`[0, inputSize]`) back to
 * original image pixel coordinates, clamped to `[0, srcWidth] x [0, srcHeight]`.
 */
export function unletterboxBBox(bbox: BBox, letterbox: LetterboxInfo): BBox {
  const { padX, padY, scale, srcWidth, srcHeight } = letterbox;
  return clampBBox(
    {
      x1: (bbox.x1 - padX) / scale,
      y1: (bbox.y1 - padY) / scale,
      x2: (bbox.x2 - padX) / scale,
      y2: (bbox.y2 - padY) / scale,
    },
    srcWidth,
    srcHeight,
  );
}
