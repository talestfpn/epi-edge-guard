import type { Env } from 'onnxruntime-web/webgpu';
import type { DeviceMetadata } from '../engine';

export interface DeviceCapabilities {
  hasWebGpu: boolean;
  webGpuAdapterLabel: string | null;
  crossOriginIsolated: boolean;
  hardwareConcurrency: number | null;
  deviceMemoryGb: number | null;
  isSecureContext: boolean;
  hasCameraApi: boolean;
  userAgent: string;
}

interface GpuAdapterLike {
  info?: {
    vendor?: string;
    architecture?: string;
    device?: string;
    description?: string;
  };
}

interface NavigatorCapabilitiesProbe {
  gpu?: {
    requestAdapter?: () => Promise<GpuAdapterLike | null>;
  };
  deviceMemory?: number;
  hardwareConcurrency?: number;
  mediaDevices?: MediaDevices;
  userAgent?: string;
}

interface OrtEnvLike {
  env: {
    wasm: Pick<Env.WebAssemblyFlags, 'wasmPaths' | 'simd' | 'numThreads'>;
  };
}

/** Resolves the static base prefix for copied ONNX Runtime `.wasm` and `.mjs` assets. */
export function resolveOrtBasePath(): string {
  const base = import.meta.env.BASE_URL || '/';
  const normalizedBase = base.endsWith('/') ? base : `${base}/`;
  return `${normalizedBase}ort/`;
}

/**
 * Configures ONNX Runtime Web WASM paths, SIMD, and COOP/COEP-aware threading
 * before creating any `InferenceSession`.
 */
export function configureOrtEnvironment(ortModule: OrtEnvLike): void {
  ortModule.env.wasm.wasmPaths = resolveOrtBasePath();
  ortModule.env.wasm.simd = true;

  const isIsolated =
    typeof globalThis.crossOriginIsolated === 'boolean'
      ? globalThis.crossOriginIsolated
      : false;
  const cores =
    typeof navigator !== 'undefined' && Number.isFinite(navigator.hardwareConcurrency)
      ? navigator.hardwareConcurrency
      : 2;

  ortModule.env.wasm.numThreads = isIsolated
    ? Math.min(4, Math.max(1, cores))
    : 1;
}

/** Probes browser WebGPU adapter, COOP/COEP isolation, camera support, and hardware hints. */
export async function detectDeviceCapabilities(): Promise<DeviceCapabilities> {
  const nav =
    typeof navigator !== 'undefined'
      ? (navigator as unknown as NavigatorCapabilitiesProbe)
      : undefined;

  let hasWebGpu = false;
  let webGpuAdapterLabel: string | null = null;

  if (nav?.gpu?.requestAdapter) {
    try {
      const adapter = await nav.gpu.requestAdapter();
      if (adapter) {
        hasWebGpu = true;
        const info = adapter.info;
        const parts = [info?.vendor, info?.architecture, info?.description, info?.device]
          .filter((v): v is string => Boolean(v && v.trim()));
        webGpuAdapterLabel = parts.length > 0 ? parts.join(' · ') : 'WebGPU Adapter';
      }
    } catch {
      hasWebGpu = false;
      webGpuAdapterLabel = null;
    }
  }

  const crossOriginIsolated =
    typeof globalThis.crossOriginIsolated === 'boolean'
      ? globalThis.crossOriginIsolated
      : false;

  const isSecureContext =
    typeof globalThis.isSecureContext === 'boolean'
      ? globalThis.isSecureContext
      : false;

  const hardwareConcurrency =
    nav &&
    typeof nav.hardwareConcurrency === 'number' &&
    Number.isFinite(nav.hardwareConcurrency)
      ? nav.hardwareConcurrency
      : null;

  const deviceMemoryGb =
    nav && typeof nav.deviceMemory === 'number' && Number.isFinite(nav.deviceMemory)
      ? nav.deviceMemory
      : null;

  const hasCameraApi = Boolean(nav?.mediaDevices?.getUserMedia);
  const userAgent = nav?.userAgent ?? 'unknown';

  return {
    hasWebGpu,
    webGpuAdapterLabel,
    crossOriginIsolated,
    hardwareConcurrency,
    deviceMemoryGb,
    isSecureContext,
    hasCameraApi,
    userAgent,
  };
}

/** Maps runtime browser capabilities into the serializable benchmark `DeviceMetadata` shape. */
export function toDeviceMetadata(caps: DeviceCapabilities): DeviceMetadata {
  return {
    userAgent: caps.userAgent,
    hardwareConcurrency: caps.hardwareConcurrency,
    deviceMemoryGb: caps.deviceMemoryGb,
    crossOriginIsolated: caps.crossOriginIsolated,
  };
}
