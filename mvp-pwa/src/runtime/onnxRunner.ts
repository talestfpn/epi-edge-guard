import * as ort from 'onnxruntime-web/webgpu';
import {
  anonymizeWorkersInImageData,
  buildBenchmarkExport,
  decodeYoloOutput,
  float16ToFloat32Array,
  float32ToFloat16Array,
  inferModelHintsFromFilename,
  preprocessRgbaToNchw,
  type BBox,
  type BenchmarkExportPayload,
  type DecodedOutputFormat,
  type Detection,
  type DeviceMetadata,
  type ModelArchitecture,
  type ModelPrecision,
  type YoloDecodeOptions,
} from '../engine';
import { configureOrtEnvironment, detectDeviceCapabilities } from './ortConfig';

export type BackendPreference = 'auto' | 'webgpu' | 'wasm';
export type ActiveOrtBackend = 'webgpu' | 'wasm';

export interface LoadModelOptions {
  fileName: string;
  fileSizeBytes?: number;
  backendPreference?: BackendPreference;
  architecture?: ModelArchitecture;
  precision?: ModelPrecision;
  inputSizeOverride?: number;
}

export interface LoadedModelInfo {
  modelId: string;
  fileName: string;
  fileSizeBytes: number;
  backendUsed: ActiveOrtBackend;
  backendRequested: BackendPreference;
  fallbackReason: string | null;
  architecture: ModelArchitecture;
  precision: ModelPrecision;
  inputName: string;
  outputName: string;
  inputType: 'float32' | 'float16';
  inputSize: number;
  inputShape: ReadonlyArray<number | string>;
  outputShape: ReadonlyArray<number | string>;
}

export interface InferenceFrameTimings {
  preprocessMs: number;
  inferenceMs: number;
  postprocessMs: number;
  totalMs: number;
}

export interface InferenceFrameOutput {
  detections: Detection[];
  format: DecodedOutputFormat;
  nmsApplied: boolean;
  rawCandidateCount: number;
  timings: InferenceFrameTimings;
}

export interface BenchmarkRunOptions {
  warmupRuns: number;
  measuredRuns: number;
  device: DeviceMetadata;
  includeAnonymizationOverhead?: boolean;
  notes?: string;
  onProgress?: (progress: {
    phase: 'warmup' | 'measure';
    completed: number;
    total: number;
  }) => void;
}

function createSyntheticBenchmarkRgba(width: number, height: number): Uint8Array {
  const rgba = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      rgba[idx] = (x * 3 + y) & 255;
      rgba[idx + 1] = (x + y * 5) & 255;
      rgba[idx + 2] = (x * 7 + y * 2) & 255;
      rgba[idx + 3] = 255;
    }
  }
  return rgba;
}

function createSyntheticBenchmarkBoxes(width: number, height: number): BBox[] {
  return [
    { x1: width * 0.1, y1: height * 0.2, x2: width * 0.28, y2: height * 0.85 },
    { x1: width * 0.4, y1: height * 0.22, x2: width * 0.56, y2: height * 0.86 },
    { x1: width * 0.72, y1: height * 0.25, x2: width * 0.88, y2: height * 0.88 },
  ];
}

function parseInputSizeFromShape(
  shape: ReadonlyArray<number | string> | undefined,
  fallback: number,
): number {
  if (!shape || shape.length < 4) {
    return fallback;
  }
  const h = shape[2];
  const w = shape[3];
  if (typeof h === 'number' && Number.isFinite(h) && h > 0) {
    return h;
  }
  if (typeof w === 'number' && Number.isFinite(w) && w > 0) {
    return w;
  }
  return fallback;
}

/**
 * Browser ONNX Runtime Web runner supporting WebGPU with explicit WASM fallback,
 * FP32/FP16 input/output tensors, GPU tensor disposal, and latency benchmarking.
 */
export class OnnxYoloRunner {
  private session: ort.InferenceSession | null = null;
  private modelInfo: LoadedModelInfo | null = null;

  /** Returns metadata for the currently loaded ONNX model, or `null` if idle. */
  getLoadedModelInfo(): LoadedModelInfo | null {
    return this.modelInfo ? { ...this.modelInfo } : null;
  }

  /** Releases the active ONNX Runtime inference session and clears metadata. */
  async dispose(): Promise<void> {
    if (this.session) {
      const current = this.session;
      this.session = null;
      this.modelInfo = null;
      try {
        await current.release();
      } catch {
        // Ignore errors if the session was already released by the runtime.
      }
    } else {
      this.modelInfo = null;
    }
  }

  /** Loads an `.onnx` model from a remote or local `/models/*.onnx` URL. */
  async loadFromUrl(
    url: string,
    options: Omit<LoadModelOptions, 'fileName'> & { fileName?: string },
  ): Promise<LoadedModelInfo> {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(
        `Falha ao baixar o modelo em "${url}" (HTTP ${response.status}).`,
      );
    }
    const buffer = await response.arrayBuffer();
    const derivedName = options.fileName ?? (url.split('/').pop() || 'model.onnx');
    return this.loadFromBuffer(buffer, {
      ...options,
      fileName: derivedName,
      fileSizeBytes: buffer.byteLength,
    });
  }

  /**
   * Creates an ONNX Runtime session from an `.onnx` `ArrayBuffer`, trying WebGPU
   * first when requested (`auto` or `webgpu`) and tracking exact backend usage.
   */
  async loadFromBuffer(
    buffer: ArrayBuffer,
    options: LoadModelOptions,
  ): Promise<LoadedModelInfo> {
    configureOrtEnvironment(ort);
    await this.dispose();

    const hints = inferModelHintsFromFilename(options.fileName);
    const backendPreference = options.backendPreference ?? 'auto';
    const architecture = options.architecture ?? hints.architecture;
    const precision = options.precision ?? hints.precision;
    const rawBytes = new Uint8Array(buffer);

    let session: ort.InferenceSession | null = null;
    let backendUsed: ActiveOrtBackend = 'wasm';
    let fallbackReason: string | null = null;

    if (backendPreference === 'wasm') {
      session = await ort.InferenceSession.create(rawBytes.slice(), {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      backendUsed = 'wasm';
    } else if (backendPreference === 'webgpu') {
      const caps = await detectDeviceCapabilities();
      if (!caps.hasWebGpu) {
        throw new Error(
          'WebGPU indisponível neste navegador/dispositivo. Selecione "auto" ou "wasm".',
        );
      }
      session = await ort.InferenceSession.create(rawBytes.slice(), {
        executionProviders: ['webgpu'],
        graphOptimizationLevel: 'all',
      });
      backendUsed = 'webgpu';
    } else {
      const caps = await detectDeviceCapabilities();
      if (caps.hasWebGpu) {
        try {
          session = await ort.InferenceSession.create(rawBytes.slice(), {
            executionProviders: ['webgpu'],
            graphOptimizationLevel: 'all',
          });
          backendUsed = 'webgpu';
        } catch (err) {
          fallbackReason =
            err instanceof Error
              ? `WebGPU falhou ao inicializar (${err.message}); usando WASM.`
              : 'WebGPU falhou ao inicializar; usando WASM.';
        }
      } else {
        fallbackReason = 'WebGPU não disponível neste navegador; usando WASM.';
      }

      if (!session) {
        session = await ort.InferenceSession.create(rawBytes.slice(), {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
        backendUsed = 'wasm';
      }
    }

    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];
    if (!inputName || !outputName) {
      await session.release();
      throw new Error('Modelo ONNX inválido: entradas ou saídas ausentes.');
    }

    const inputMeta = session.inputMetadata[0];
    const outputMeta = session.outputMetadata[0];
    const inputTensorMeta = inputMeta?.isTensor ? inputMeta : undefined;
    const outputTensorMeta = outputMeta?.isTensor ? outputMeta : undefined;

    const inputType =
      inputTensorMeta?.type === 'float16' ? 'float16' : 'float32';
    const inputSize =
      options.inputSizeOverride ??
      parseInputSizeFromShape(inputTensorMeta?.shape, hints.inputSize);

    const info: LoadedModelInfo = {
      modelId: hints.modelId,
      fileName: options.fileName,
      fileSizeBytes: options.fileSizeBytes ?? buffer.byteLength,
      backendUsed,
      backendRequested: backendPreference,
      fallbackReason,
      architecture,
      precision:
        inputType === 'float16' && precision === 'fp32' ? 'fp16' : precision,
      inputName,
      outputName,
      inputType,
      inputSize,
      inputShape: inputTensorMeta?.shape ?? [1, 3, inputSize, inputSize],
      outputShape: outputTensorMeta?.shape ?? [],
    };

    this.session = session;
    this.modelInfo = info;
    return { ...info };
  }

  /**
   * Runs preprocessing, ONNX Runtime inference, and unified YOLO decoding on one
   * RGBA frame, always disposing input/output GPU tensors in a `finally` block.
   */
  async runOnRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    srcWidth: number,
    srcHeight: number,
    decodeOptions?: YoloDecodeOptions,
  ): Promise<InferenceFrameOutput> {
    if (!this.session || !this.modelInfo) {
      throw new Error('Nenhum modelo ONNX carregado no runner.');
    }

    const info = this.modelInfo;
    const tStart = performance.now();

    const prep = preprocessRgbaToNchw(rgba, srcWidth, srcHeight, info.inputSize);
    const inputTensor =
      info.inputType === 'float16'
        ? new ort.Tensor('float16', float32ToFloat16Array(prep.data), [...prep.dims])
        : new ort.Tensor('float32', prep.data, [...prep.dims]);

    const tPre = performance.now();
    let outputTensor: ort.Tensor | null = null;

    try {
      const outputs = await this.session.run({ [info.inputName]: inputTensor });
      const rawOutput = outputs[info.outputName];
      if (!rawOutput || !('getData' in rawOutput)) {
        throw new Error(`Saída ONNX "${info.outputName}" não é um tensor válido.`);
      }
      outputTensor = rawOutput as ort.Tensor;

      const downloaded = await outputTensor.getData(true);
      const tInf = performance.now();

      let outputFloat32: Float32Array;
      if (downloaded instanceof Float32Array) {
        outputFloat32 = downloaded;
      } else if (
        outputTensor.type === 'float16' &&
        downloaded instanceof Uint16Array
      ) {
        outputFloat32 = float16ToFloat32Array(downloaded);
      } else if (ArrayBuffer.isView(downloaded)) {
        const numeric = downloaded as unknown as ArrayLike<number>;
        outputFloat32 = Float32Array.from(numeric);
      } else {
        throw new Error(
          `Tipo de tensor de saída não suportado: "${outputTensor.type}".`,
        );
      }

      const decoded = decodeYoloOutput(
        outputFloat32,
        outputTensor.dims,
        prep.letterbox,
        {
          architecture: info.architecture,
          ...decodeOptions,
        },
      );
      const tPost = performance.now();

      return {
        detections: decoded.detections,
        format: decoded.format,
        nmsApplied: decoded.nmsApplied,
        rawCandidateCount: decoded.rawCandidateCount,
        timings: {
          preprocessMs: tPre - tStart,
          inferenceMs: tInf - tPre,
          postprocessMs: tPost - tInf,
          totalMs: tPost - tStart,
        },
      };
    } finally {
      inputTensor.dispose();
      outputTensor?.dispose();
    }
  }

  /**
   * Executes warmup passes followed by N real inference iterations on deterministic
   * synthetic pixel data to measure real browser P50/P95/FPS latency (`RQ1` and `RQ4`).
   */
  async runBenchmark(
    options: BenchmarkRunOptions,
  ): Promise<BenchmarkExportPayload> {
    if (!this.session || !this.modelInfo) {
      throw new Error('Carregue um modelo .onnx antes de executar o benchmark.');
    }

    const info = this.modelInfo;
    const warmupRuns = Math.max(0, Math.round(options.warmupRuns));
    const measuredRuns = Math.max(1, Math.round(options.measuredRuns));
    const rgba = createSyntheticBenchmarkRgba(info.inputSize, info.inputSize);
    const anonBoxes = createSyntheticBenchmarkBoxes(info.inputSize, info.inputSize);

    for (let i = 0; i < warmupRuns; i++) {
      await this.runOnRgba(rgba, info.inputSize, info.inputSize, {
        confThreshold: 0.25,
      });
      options.onProgress?.({
        phase: 'warmup',
        completed: i + 1,
        total: warmupRuns,
      });
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }

    const samplesMs: number[] = [];
    const totalMsSamples: number[] = [];
    const anonymizationOverheadMs: number[] = [];

    for (let i = 0; i < measuredRuns; i++) {
      const output = await this.runOnRgba(rgba, info.inputSize, info.inputSize, {
        confThreshold: 0.25,
      });
      samplesMs.push(output.timings.inferenceMs);
      totalMsSamples.push(output.timings.totalMs);

      if (options.includeAnonymizationOverhead) {
        const scratch = new Uint8ClampedArray(rgba);
        const anonResult = anonymizeWorkersInImageData(
          scratch,
          info.inputSize,
          info.inputSize,
          anonBoxes,
        );
        anonymizationOverheadMs.push(anonResult.durationMs);
      }

      options.onProgress?.({
        phase: 'measure',
        completed: i + 1,
        total: measuredRuns,
      });
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }

    const meanTotalMs =
      totalMsSamples.reduce((acc, v) => acc + v, 0) / totalMsSamples.length;
    const baseNote = options.notes?.trim() ?? '';
    const pipelineNote = `end_to_end_mean_ms=${meanTotalMs.toFixed(2)}`;
    const notes = baseNote ? `${baseNote} | ${pipelineNote}` : pipelineNote;

    return buildBenchmarkExport({
      modelId: info.modelId,
      architecture: info.architecture,
      precision: info.precision,
      inputSize: info.inputSize,
      backend: info.backendUsed,
      warmupRuns,
      samplesMs,
      anonymizationOverheadMs: options.includeAnonymizationOverhead
        ? anonymizationOverheadMs
        : undefined,
      device: options.device,
      notes,
    });
  }
}
