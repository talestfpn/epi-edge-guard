import { useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react';
import {
  Activity,
  Download,
  FileVideo,
  FlaskConical,
  Gauge,
  Play,
  Square,
} from 'lucide-react';
import {
  BENCHMARK_CSV_HEADER,
  CompliancePipeline,
  benchmarkExportToCsvRow,
  generateDeterministicScenario,
  recordedAblationToCsv,
  runRecordedTemporalSweep,
  runTemporalAblationOnScenario,
  type BenchmarkExportPayload,
  type ModelArchitecture,
  type PPEItemType,
  type RecordedAblationPoint,
  type RecordedDetectionFrame,
  type RiskZone,
  type TemporalAblationPoint,
} from '../engine';
import { extractRgbaFromMedia } from '../runtime/camera';
import { drawComplianceOverlay } from '../runtime/canvasRenderer';
import {
  downloadJson,
  downloadText,
  sanitizeFileToken,
} from '../runtime/download';
import type { LoadedModelInfo, OnnxYoloRunner } from '../runtime/onnxRunner';
import { toDeviceMetadata, type DeviceCapabilities } from '../runtime/ortConfig';

const SWEEP_THRESHOLDS_MS = [0, 500, 1000, 2000, 3000, 4000, 5000] as const;

export interface LabBenchmarkModeProps {
  runner: OnnxYoloRunner;
  loadedModel: LoadedModelInfo | null;
  capabilities: DeviceCapabilities | null;
  architecture: ModelArchitecture;
  confirmDurationMs: number;
  confThreshold: number;
  requiredPpe: PPEItemType[];
  riskZone: RiskZone;
}

export function LabBenchmarkMode(props: LabBenchmarkModeProps) {
  // Block 1: Real On-Device Latency Benchmark (RQ1 & RQ4)
  const [warmupRuns, setWarmupRuns] = useState(10);
  const [measuredRuns, setMeasuredRuns] = useState(50);
  const [includeLgpd, setIncludeLgpd] = useState(true);
  const [benchNotes, setBenchNotes] = useState('');
  const [isBenchmarking, setIsBenchmarking] = useState(false);
  const [benchProgress, setBenchProgress] = useState<string | null>(null);
  const [benchError, setBenchError] = useState<string | null>(null);
  const [benchResults, setBenchResults] = useState<BenchmarkExportPayload[]>([]);

  // Block 2: Recorded Video A/B Replay + Real Temporal Sweep (RQ2)
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoFileName, setVideoFileName] = useState<string>('');
  const [isReplaying, setIsReplaying] = useState(false);
  const [replayError, setReplayError] = useState<string | null>(null);
  const [recordedFrames, setRecordedFrames] = useState<RecordedDetectionFrame[]>([]);
  const [recordedAblation, setRecordedAblation] = useState<RecordedAblationPoint[] | null>(
    null,
  );

  // Block 3: Synthetic Logic Check (collapsible)
  const [syntheticResults, setSyntheticResults] = useState<TemporalAblationPoint[] | null>(
    null,
  );

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const scratchCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const replayStopRef = useRef(false);

  const syntheticScenario = useMemo(
    () => generateDeterministicScenario({ fps: 10, durationSec: 12 }),
    [],
  );

  useEffect(() => {
    return () => {
      replayStopRef.current = true;
      if (videoUrl) {
        URL.revokeObjectURL(videoUrl);
      }
    };
  }, [videoUrl]);

  const handleRunRealBenchmark = async () => {
    setBenchError(null);
    setIsBenchmarking(true);
    setBenchProgress('Preparando...');

    try {
      const device = props.capabilities
        ? toDeviceMetadata(props.capabilities)
        : {
            userAgent: navigator.userAgent,
            hardwareConcurrency: navigator.hardwareConcurrency ?? null,
            deviceMemoryGb: null,
            crossOriginIsolated: Boolean(globalThis.crossOriginIsolated),
          };

      const payload = await props.runner.runBenchmark({
        warmupRuns,
        measuredRuns,
        device,
        includeAnonymizationOverhead: includeLgpd,
        notes: benchNotes,
        onProgress: ({ phase, completed, total }) => {
          setBenchProgress(
            phase === 'warmup'
              ? `Aquecimento: ${completed}/${total}`
              : `Medição real: ${completed}/${total}`,
          );
        },
      });

      setBenchResults((prev) => [payload, ...prev]);
      setBenchProgress(null);
    } catch (err) {
      setBenchError(
        err instanceof Error ? err.message : 'Falha ao executar benchmark.',
      );
      setBenchProgress(null);
    } finally {
      setIsBenchmarking(false);
    }
  };

  const handleExportAllBenchmarkCsv = () => {
    if (benchResults.length === 0) {
      return;
    }
    const rows = benchResults.map(benchmarkExportToCsvRow);
    downloadText(
      `epi_edge_guard_benchmarks_${new Date().toISOString().slice(0, 10)}.csv`,
      [BENCHMARK_CSV_HEADER, ...rows].join('\n'),
      'text/csv;charset=utf-8',
    );
  };

  const handleVideoSelected = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) {
      return;
    }
    setReplayError(null);
    if (videoUrl) {
      URL.revokeObjectURL(videoUrl);
    }
    setVideoUrl(URL.createObjectURL(file));
    setVideoFileName(file.name);
    setRecordedFrames([]);
    setRecordedAblation(null);
    e.target.value = '';
  };

  const handleStartVideoReplay = async () => {
    const video = videoRef.current;
    const overlay = overlayCanvasRef.current;
    if (!video || !overlay) {
      return;
    }
    if (!props.loadedModel) {
      setReplayError('Carregue um modelo .onnx antes de rodar o replay de vídeo.');
      return;
    }

    setReplayError(null);
    setRecordedFrames([]);
    setRecordedAblation(null);
    replayStopRef.current = false;
    setIsReplaying(true);

    if (!scratchCanvasRef.current) {
      scratchCanvasRef.current = document.createElement('canvas');
    }

    const pipeline = new CompliancePipeline({
      riskZone: props.riskZone,
      requiredPpe: props.requiredPpe,
      hysteresis: { confirmDurationMs: props.confirmDurationMs },
    });

    const collected: RecordedDetectionFrame[] = [];
    let lastVideoTime = -1;
    let inFlight = false;

    video.currentTime = 0;
    await video.play();

    const step = async () => {
      if (replayStopRef.current || video.ended || video.paused) {
        setRecordedFrames(collected);
        setIsReplaying(false);
        return;
      }

      if (
        !inFlight &&
        video.readyState >= 2 &&
        video.videoWidth > 0 &&
        video.currentTime !== lastVideoTime &&
        scratchCanvasRef.current
      ) {
        inFlight = true;
        const currentVideoTimeSec = video.currentTime;
        lastVideoTime = currentVideoTimeSec;

        if (
          overlay.width !== video.videoWidth ||
          overlay.height !== video.videoHeight
        ) {
          overlay.width = video.videoWidth;
          overlay.height = video.videoHeight;
        }

        const extracted = extractRgbaFromMedia(video, scratchCanvasRef.current);
        if (extracted) {
          try {
            const inf = await props.runner.runOnRgba(
              extracted.rgba,
              extracted.width,
              extracted.height,
              {
                architecture: props.architecture,
                confThreshold: props.confThreshold,
              },
            );

            const timestampMs = Math.round(currentVideoTimeSec * 1000);
            collected.push({
              frameIndex: collected.length,
              timestampMs,
              frameWidth: extracted.width,
              frameHeight: extracted.height,
              detections: inf.detections,
            });

            const res = pipeline.processDetections(
              inf.detections,
              extracted.width,
              extracted.height,
              timestampMs,
            );

            const ctx = overlay.getContext('2d');
            if (ctx) {
              ctx.clearRect(0, 0, overlay.width, overlay.height);
              drawComplianceOverlay(ctx, {
                width: overlay.width,
                height: overlay.height,
                workers: res.hysteresisStep.workers,
                detections: inf.detections,
                riskZone: props.riskZone,
                confirmDurationMs: props.confirmDurationMs,
                showRawDetections: true,
              });
            }
          } catch (err) {
            setReplayError(
              err instanceof Error ? err.message : 'Erro no replay de vídeo.',
            );
            video.pause();
            setIsReplaying(false);
            inFlight = false;
            return;
          }
        }
        inFlight = false;
      }

      window.requestAnimationFrame(() => {
        void step();
      });
    };

    window.requestAnimationFrame(() => {
      void step();
    });
  };

  const handleStopReplay = () => {
    replayStopRef.current = true;
    videoRef.current?.pause();
    setIsReplaying(false);
  };

  const handleRunRecordedSweep = () => {
    if (recordedFrames.length === 0) {
      return;
    }
    const points = runRecordedTemporalSweep(
      recordedFrames,
      [...SWEEP_THRESHOLDS_MS],
      {
        riskZone: props.riskZone,
        requiredPpe: props.requiredPpe,
      },
    );
    setRecordedAblation(points);
  };

  return (
    <div className="space-y-5">
      {/* Block 1: Real Latency Benchmark */}
      <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="flex items-center gap-2 text-sky-300">
              <Gauge className="h-4 w-4" />
              <h2 className="text-sm font-semibold text-white">
                Benchmark Automatizado On-Device (RQ1 & RQ4)
              </h2>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Mede aquecimento + iterações reais no runtime ONNX ativo ({' '}
              {props.loadedModel
                ? `${props.loadedModel.modelId} · ${props.loadedModel.backendUsed.toUpperCase()}`
                : 'nenhum modelo carregado'}
              ) e exporta JSON/CSV pronto para os scripts do artigo.
            </p>
          </div>
          <button
            type="button"
            disabled={!props.loadedModel || isBenchmarking}
            onClick={() => void handleRunRealBenchmark()}
            className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-sky-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-sky-500 disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5" />
            {isBenchmarking
              ? benchProgress ?? 'Executando...'
              : 'Rodar Benchmark Real'}
          </button>
        </div>

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <label className="flex flex-col gap-1 text-xs">
            <span className="text-slate-400">Warmup (passes descartados)</span>
            <input
              type="number"
              min={0}
              max={100}
              value={warmupRuns}
              onChange={(e) => setWarmupRuns(Math.max(0, Number(e.target.value)))}
              className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-100"
            />
          </label>
          <label className="flex flex-col gap-1 text-xs">
            <span className="text-slate-400">Iterações medidas</span>
            <input
              type="number"
              min={5}
              max={500}
              value={measuredRuns}
              onChange={(e) => setMeasuredRuns(Math.max(5, Number(e.target.value)))}
              className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-100"
            />
          </label>
          <label className="flex flex-col gap-1 text-xs">
            <span className="text-slate-400">Identificação do aparelho / nota</span>
            <input
              type="text"
              value={benchNotes}
              onChange={(e) => setBenchNotes(e.target.value)}
              placeholder="Ex: RX 7600 Chrome / Moto G54"
              className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-100 placeholder:text-slate-500"
            />
          </label>
          <label className="flex cursor-pointer items-center gap-2 self-end rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={includeLgpd}
              onChange={(e) => setIncludeLgpd(e.target.checked)}
              className="accent-sky-500"
            />
            Medir overhead LGPD (RQ4)
          </label>
        </div>

        {benchError && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
            {benchError}
          </div>
        )}

        {benchResults.length > 0 ? (
          <div className="space-y-2">
            <div className="flex justify-end">
              <button
                type="button"
                onClick={handleExportAllBenchmarkCsv}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
              >
                <Download className="h-3.5 w-3.5" /> Exportar CSV Consolidado
              </button>
            </div>
            <div className="overflow-x-auto rounded-xl border border-slate-800">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950 text-slate-300">
                  <tr>
                    <th className="px-3 py-2">Modelo</th>
                    <th className="px-3 py-2">Backend</th>
                    <th className="px-3 py-2">Input</th>
                    <th className="px-3 py-2">P50 (ms)</th>
                    <th className="px-3 py-2">P95 (ms)</th>
                    <th className="px-3 py-2">Média ± DP</th>
                    <th className="px-3 py-2">FPS (P50)</th>
                    <th className="px-3 py-2">LGPD (ms)</th>
                    <th className="px-3 py-2">Exportar</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800 bg-slate-950/40">
                  {benchResults.map((item, idx) => (
                    <tr key={`${item.recordedAtIso}-${idx}`}>
                      <td className="px-3 py-2 font-mono text-slate-200">
                        {item.modelId} ({item.precision})
                      </td>
                      <td className="px-3 py-2 uppercase text-sky-300">
                        {item.backend}
                      </td>
                      <td className="px-3 py-2 font-mono text-slate-400">
                        {item.inputSize}
                      </td>
                      <td className="px-3 py-2 font-mono text-white">
                        {item.latency.p50Ms.toFixed(2)}
                      </td>
                      <td className="px-3 py-2 font-mono text-amber-300">
                        {item.latency.p95Ms.toFixed(2)}
                      </td>
                      <td className="px-3 py-2 font-mono text-slate-300">
                        {item.latency.meanMs.toFixed(2)} ± {item.latency.stdMs.toFixed(2)}
                      </td>
                      <td className="px-3 py-2 font-mono text-emerald-300">
                        {item.latency.fpsFromP50.toFixed(1)}
                      </td>
                      <td className="px-3 py-2 font-mono text-slate-300">
                        {item.anonymizationOverhead
                          ? item.anonymizationOverhead.meanMs.toFixed(2)
                          : '—'}
                      </td>
                      <td className="px-3 py-2">
                        <button
                          type="button"
                          onClick={() =>
                            downloadJson(
                              `mobile_benchmark_${sanitizeFileToken(item.modelId)}_${item.backend}.json`,
                              item,
                            )
                          }
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200 hover:bg-slate-800"
                        >
                          <Download className="h-3 w-3" /> JSON
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <div className="rounded-xl border border-dashed border-slate-800 p-4 text-center text-xs text-slate-400">
            Nenhum benchmark executado ainda. Carregue um arquivo <code>.onnx</code> acima e
            clique em <strong>Rodar Benchmark Real</strong> para coletar medições reais.
          </div>
        )}
      </section>

      {/* Block 2: Recorded Video A/B Replay + Temporal Sweep (RQ2) */}
      <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="flex items-center gap-2 text-sky-300">
              <Activity className="h-4 w-4" />
              <h2 className="text-sm font-semibold text-white">
                Replay de Vídeo A/B & Ablação Temporal Real (RQ2)
              </h2>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Reproduz o mesmo vídeo gravado em modelos diferentes e roda varredura de
              histerese (T = 0 a 5 s) sobre as detecções reais gravadas.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800">
              <FileVideo className="h-3.5 w-3.5" />
              <span>{videoFileName || 'Escolher Vídeo (.mp4/.webm)'}</span>
              <input
                type="file"
                accept="video/*"
                onChange={handleVideoSelected}
                className="sr-only"
              />
            </label>
            {!isReplaying ? (
              <button
                type="button"
                disabled={!videoUrl || !props.loadedModel}
                onClick={() => void handleStartVideoReplay()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
              >
                <Play className="h-3.5 w-3.5" /> Iniciar Replay
              </button>
            ) : (
              <button
                type="button"
                onClick={handleStopReplay}
                className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-3 py-2 text-xs font-semibold text-white"
              >
                <Square className="h-3.5 w-3.5" /> Parar Replay
              </button>
            )}
          </div>
        </div>

        {replayError && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
            {replayError}
          </div>
        )}

        {videoUrl && (
          <div className="relative aspect-video w-full overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
            <video
              ref={videoRef}
              src={videoUrl}
              playsInline
              muted
              controls={!isReplaying}
              className="h-full w-full object-contain"
            />
            <canvas
              ref={overlayCanvasRef}
              className="pointer-events-none absolute inset-0 h-full w-full object-contain"
            />
          </div>
        )}

        {recordedFrames.length > 0 && (
          <div className="space-y-3 border-t border-slate-800 pt-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="text-slate-300">
                <strong>{recordedFrames.length}</strong> frames reais processados com{' '}
                <code>{props.loadedModel?.modelId}</code>.
              </span>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={handleRunRecordedSweep}
                  className="rounded-xl bg-sky-600 px-3 py-1.5 font-semibold text-white hover:bg-sky-500"
                >
                  Rodar Ablação Temporal (T = 0..5s)
                </button>
                {recordedAblation && (
                  <>
                    <button
                      type="button"
                      onClick={() =>
                        downloadJson(
                          `ablation_replay_${sanitizeFileToken(props.loadedModel?.modelId ?? 'model')}.json`,
                          {
                            modelId: props.loadedModel?.modelId ?? 'unknown',
                            videoFileName,
                            framesCount: recordedFrames.length,
                            points: recordedAblation,
                          },
                        )
                      }
                      className="inline-flex items-center gap-1 rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-200"
                    >
                      <Download className="h-3.5 w-3.5" /> JSON
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        downloadText(
                          `ablation_replay_${sanitizeFileToken(props.loadedModel?.modelId ?? 'model')}.csv`,
                          recordedAblationToCsv(recordedAblation),
                          'text/csv;charset=utf-8',
                        )
                      }
                      className="inline-flex items-center gap-1 rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-200"
                    >
                      <Download className="h-3.5 w-3.5" /> CSV
                    </button>
                  </>
                )}
              </div>
            </div>

            {recordedAblation && (
              <div className="overflow-x-auto rounded-xl border border-slate-800">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-950 text-slate-300">
                    <tr>
                      <th className="px-3 py-2">Limiar T</th>
                      <th className="px-3 py-2">Alertas Brutos</th>
                      <th className="px-3 py-2">Confirmados</th>
                      <th className="px-3 py-2">Redução</th>
                      <th className="px-3 py-2">Atraso Médio</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800 bg-slate-950/40">
                    {recordedAblation.map((pt) => (
                      <tr key={pt.thresholdMs}>
                        <td className="px-3 py-2 font-mono">
                          {(pt.thresholdMs / 1000).toFixed(1)} s
                        </td>
                        <td className="px-3 py-2 font-mono text-slate-400">
                          {pt.rawAlertTriggers}
                        </td>
                        <td className="px-3 py-2 font-mono text-white">
                          {pt.confirmedAlertTriggers}
                        </td>
                        <td className="px-3 py-2 font-mono text-emerald-300">
                          {(pt.alertReductionRate * 100).toFixed(1)}%
                        </td>
                        <td className="px-3 py-2 font-mono text-sky-300">
                          {pt.meanDetectionDelayMs !== null
                            ? `${(pt.meanDetectionDelayMs / 1000).toFixed(2)} s`
                            : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Block 3: Collapsible Synthetic Logic Sanity Check */}
      <details className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
        <summary className="flex cursor-pointer items-center gap-2 text-xs font-semibold uppercase tracking-wider text-amber-300">
          <FlaskConical className="h-4 w-4" />
          Verificação Sintética de Lógica (Não é experimento real)
        </summary>
        <div className="mt-3 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
            <span>
              Cena sintética determinística ({syntheticScenario.length} frames) para validar
              a máquina de estados sem modelo ONNX.
            </span>
            <button
              type="button"
              onClick={() =>
                setSyntheticResults(
                  runTemporalAblationOnScenario(
                    syntheticScenario,
                    [...SWEEP_THRESHOLDS_MS],
                  ),
                )
              }
              className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 font-medium text-slate-200 hover:bg-slate-800"
            >
              Rodar Verificação Sintética
            </button>
          </div>
          {syntheticResults && (
            <div className="overflow-x-auto rounded-xl border border-slate-800">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950 text-slate-300">
                  <tr>
                    <th className="px-3 py-2">Limiar T</th>
                    <th className="px-3 py-2">Brutos</th>
                    <th className="px-3 py-2">Confirmados</th>
                    <th className="px-3 py-2">Falsos</th>
                    <th className="px-3 py-2">Supressão</th>
                    <th className="px-3 py-2">Atraso Médio</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800 bg-slate-950/40">
                  {syntheticResults.map((row) => (
                    <tr key={row.thresholdMs}>
                      <td className="px-3 py-1.5 font-mono">
                        {(row.thresholdMs / 1000).toFixed(1)} s
                      </td>
                      <td className="px-3 py-1.5 font-mono">{row.rawAlertTriggers}</td>
                      <td className="px-3 py-1.5 font-mono">
                        {row.confirmedAlertTriggers}
                      </td>
                      <td className="px-3 py-1.5 font-mono text-amber-300">
                        {row.falseAlerts}
                      </td>
                      <td className="px-3 py-1.5 font-mono text-emerald-300">
                        {(row.falseAlertSuppressionRate * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-1.5 font-mono text-sky-300">
                        {row.meanDetectionDelayMs !== null
                          ? `${(row.meanDetectionDelayMs / 1000).toFixed(2)} s`
                          : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </details>
    </div>
  );
}
