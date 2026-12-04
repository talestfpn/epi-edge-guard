import { useEffect, useMemo, useRef, useState, type PointerEvent } from 'react';
import {
  Camera,
  CameraOff,
  Check,
  Eye,
  Pause,
  Pencil,
  Play,
  RotateCcw,
  ShieldAlert,
  SwitchCamera,
  Trash2,
  Undo2,
} from 'lucide-react';
import {
  CompliancePipeline,
  createDefaultRiskZone,
  generateDeterministicScenario,
  type AlertEvent,
  type FrameTelemetry,
  type ModelArchitecture,
  type PPEItemType,
  type Point2D,
  type RiskZone,
} from '../engine';
import { extractRgbaFromMedia, startCameraStream, stopCameraStream } from '../runtime/camera';
import {
  drawComplianceOverlay,
  drawSyntheticSceneBackground,
} from '../runtime/canvasRenderer';
import type { LoadedModelInfo, OnnxYoloRunner } from '../runtime/onnxRunner';

type MonitoringSource = 'simulator' | 'camera';

export interface MonitoringModeProps {
  runner: OnnxYoloRunner;
  loadedModel: LoadedModelInfo | null;
  architecture: ModelArchitecture;
  confirmDurationMs: number;
  confThreshold: number;
  requiredPpe: PPEItemType[];
  riskZone: RiskZone;
  onChangeRiskZone: (zone: RiskZone) => void;
}

export function MonitoringMode(props: MonitoringModeProps) {
  const [source, setSource] = useState<MonitoringSource>('simulator');
  const [simPlaying, setSimPlaying] = useState(true);
  const [simFrameIndex, setSimFrameIndex] = useState(0);

  const [cameraActive, setCameraActive] = useState(false);
  const [isStartingCamera, setIsStartingCamera] = useState(false);
  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');
  const [cameraError, setCameraError] = useState<string | null>(null);

  const [showRawDetections, setShowRawDetections] = useState(true);
  const [showAnatomicalZones, setShowAnatomicalZones] = useState(false);

  const [isEditingZone, setIsEditingZone] = useState(false);
  const [draftPoints, setDraftPoints] = useState<Point2D[]>([]);

  const [telemetry, setTelemetry] = useState<FrameTelemetry | null>(null);
  const [recentEvents, setRecentEvents] = useState<AlertEvent[]>([]);
  const [lastLatencyMs, setLastLatencyMs] = useState<number | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const scratchCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const inFlightRef = useRef(false);

  const pipelineRef = useRef<CompliancePipeline>(
    new CompliancePipeline({
      riskZone: props.riskZone,
      requiredPpe: props.requiredPpe,
      hysteresis: { confirmDurationMs: props.confirmDurationMs },
    }),
  );

  const scenario = useMemo(
    () => generateDeterministicScenario({ fps: 10, durationSec: 12 }),
    [],
  );

  // Sync shared audit rules into pipeline
  useEffect(() => {
    pipelineRef.current.setRiskZone(props.riskZone);
  }, [props.riskZone]);

  useEffect(() => {
    pipelineRef.current.setRequiredPpe(props.requiredPpe);
  }, [props.requiredPpe]);

  useEffect(() => {
    pipelineRef.current.setHysteresisConfig({
      confirmDurationMs: props.confirmDurationMs,
    });
  }, [props.confirmDurationMs]);

  // Stop camera cleanly on unmount or when switching back to simulator
  useEffect(() => {
    if (source !== 'camera' && streamRef.current) {
      stopCameraStream(streamRef.current, videoRef.current);
      streamRef.current = null;
      setCameraActive(false);
    }
    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext('2d');
      ctx?.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
    pipelineRef.current.reset();
    setRecentEvents([]);
    setTelemetry(null);
    setLastLatencyMs(null);
  }, [source]);

  useEffect(() => {
    return () => {
      stopCameraStream(streamRef.current, videoRef.current);
      streamRef.current = null;
    };
  }, []);

  // Simulator playback loop (10 FPS)
  useEffect(() => {
    if (source !== 'simulator' || !simPlaying) {
      return;
    }
    const timer = window.setInterval(() => {
      setSimFrameIndex((prev) => {
        const next = prev + 1;
        if (next >= scenario.length) {
          pipelineRef.current.reset();
          return 0;
        }
        return next;
      });
    }, 100);
    return () => window.clearInterval(timer);
  }, [source, simPlaying, scenario.length]);

  // Render simulator frame
  useEffect(() => {
    if (source !== 'simulator') {
      return;
    }
    const frame = scenario[simFrameIndex];
    const canvas = canvasRef.current;
    if (!frame || !canvas) {
      return;
    }

    if (canvas.width !== frame.frameWidth || canvas.height !== frame.frameHeight) {
      canvas.width = frame.frameWidth;
      canvas.height = frame.frameHeight;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return;
    }

    const result = pipelineRef.current.processDetections(
      frame.detections,
      frame.frameWidth,
      frame.frameHeight,
      frame.timestampMs,
    );

    drawSyntheticSceneBackground(
      ctx,
      frame.frameWidth,
      frame.frameHeight,
      frame.detections,
      frame.timestampMs,
    );
    drawComplianceOverlay(ctx, {
      width: frame.frameWidth,
      height: frame.frameHeight,
      workers: result.hysteresisStep.workers,
      detections: frame.detections,
      riskZone: props.riskZone,
      confirmDurationMs: props.confirmDurationMs,
      showRawDetections,
      showAnatomicalZones,
      isEditingZone,
      draftZonePoints: draftPoints,
    });

    setTelemetry(result.hysteresisStep.telemetry);
    if (result.hysteresisStep.events.length > 0) {
      setRecentEvents((prev) =>
        [...result.hysteresisStep.events.reverse(), ...prev].slice(0, 15),
      );
    }
  }, [
    source,
    simFrameIndex,
    scenario,
    props.riskZone,
    props.confirmDurationMs,
    showRawDetections,
    showAnatomicalZones,
    isEditingZone,
    draftPoints,
  ]);

  // Live Camera RAF loop (latest-only drop-frame)
  useEffect(() => {
    if (source !== 'camera' || !cameraActive) {
      return;
    }

    let cancelled = false;
    let rafId = 0;

    if (!scratchCanvasRef.current) {
      scratchCanvasRef.current = document.createElement('canvas');
    }

    const tick = async () => {
      if (cancelled) {
        return;
      }

      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (
        video &&
        canvas &&
        video.readyState >= 2 &&
        video.videoWidth > 0 &&
        video.videoHeight > 0
      ) {
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }

        const ctx = canvas.getContext('2d');

        if (props.loadedModel && !inFlightRef.current && scratchCanvasRef.current) {
          const extracted = extractRgbaFromMedia(video, scratchCanvasRef.current);
          if (extracted) {
            inFlightRef.current = true;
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
              if (cancelled) {
                return;
              }
              const nowMs = performance.now();
              const res = pipelineRef.current.processDetections(
                inf.detections,
                extracted.width,
                extracted.height,
                nowMs,
              );

              setLastLatencyMs(inf.timings.totalMs);
              setTelemetry(res.hysteresisStep.telemetry);
              if (res.hysteresisStep.events.length > 0) {
                setRecentEvents((prev) =>
                  [...res.hysteresisStep.events.reverse(), ...prev].slice(0, 15),
                );
              }

              if (ctx) {
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                drawComplianceOverlay(ctx, {
                  width: canvas.width,
                  height: canvas.height,
                  workers: res.hysteresisStep.workers,
                  detections: inf.detections,
                  riskZone: props.riskZone,
                  confirmDurationMs: props.confirmDurationMs,
                  showRawDetections,
                  showAnatomicalZones,
                  isEditingZone,
                  draftZonePoints: draftPoints,
                });
              }
            } catch (err) {
              if (!cancelled) {
                setCameraError(
                  err instanceof Error ? err.message : 'Erro durante inferência.',
                );
              }
            } finally {
              inFlightRef.current = false;
            }
          }
        } else if (!props.loadedModel && ctx) {
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          drawComplianceOverlay(ctx, {
            width: canvas.width,
            height: canvas.height,
            workers: [],
            detections: [],
            riskZone: props.riskZone,
            confirmDurationMs: props.confirmDurationMs,
            isEditingZone,
            draftZonePoints: draftPoints,
          });
        }
      }

      if (!cancelled) {
        rafId = window.requestAnimationFrame(() => {
          void tick();
        });
      }
    };

    rafId = window.requestAnimationFrame(() => {
      void tick();
    });

    return () => {
      cancelled = true;
      window.cancelAnimationFrame(rafId);
    };
  }, [
    source,
    cameraActive,
    props.loadedModel,
    props.runner,
    props.architecture,
    props.confThreshold,
    props.riskZone,
    props.confirmDurationMs,
    showRawDetections,
    showAnatomicalZones,
    isEditingZone,
    draftPoints,
  ]);

  const handleStartCamera = async (nextFacing = facingMode) => {
    setCameraError(null);
    if (!videoRef.current) {
      return;
    }
    setIsStartingCamera(true);
    try {
      stopCameraStream(streamRef.current, videoRef.current);
      const stream = await startCameraStream(videoRef.current, {
        facingMode: nextFacing,
      });
      streamRef.current = stream;
      pipelineRef.current.reset();
      setRecentEvents([]);
      setCameraActive(true);
    } catch (err) {
      setCameraError(
        err instanceof Error ? err.message : 'Falha ao iniciar câmera.',
      );
      setCameraActive(false);
    } finally {
      setIsStartingCamera(false);
    }
  };

  const handleStopCamera = () => {
    stopCameraStream(streamRef.current, videoRef.current);
    streamRef.current = null;
    setCameraActive(false);
  };

  const handleSwitchCamera = () => {
    const next = facingMode === 'environment' ? 'user' : 'environment';
    setFacingMode(next);
    if (cameraActive) {
      void handleStartCamera(next);
    }
  };

  const handleCanvasPointerDown = (e: PointerEvent<HTMLCanvasElement>) => {
    if (!isEditingZone || !canvasRef.current) {
      return;
    }
    const rect = canvasRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      return;
    }
    const nx = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const ny = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
    setDraftPoints((prev) => [...prev, { x: nx, y: ny }]);
  };

  const handleCommitZone = () => {
    if (draftPoints.length < 3) {
      return;
    }
    props.onChangeRiskZone({
      id: 'custom-risk-zone',
      name: 'Zona Desenhada',
      enabled: true,
      normalized: true,
      points: draftPoints,
    });
    setIsEditingZone(false);
    setDraftPoints([]);
  };

  return (
    <div className="space-y-4">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-3">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setSource('simulator')}
            className={`rounded-xl px-3 py-1.5 text-xs font-medium transition ${
              source === 'simulator'
                ? 'bg-sky-600 text-white'
                : 'border border-slate-700 bg-slate-950 text-slate-300'
            }`}
          >
            Simulador Visual (Cena Sintética)
          </button>
          <button
            type="button"
            onClick={() => setSource('camera')}
            className={`rounded-xl px-3 py-1.5 text-xs font-medium transition ${
              source === 'camera'
                ? 'bg-sky-600 text-white'
                : 'border border-slate-700 bg-slate-950 text-slate-300'
            }`}
          >
            Câmera ao Vivo (Tripé)
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {source === 'simulator' ? (
            <>
              <button
                type="button"
                onClick={() => setSimPlaying((p) => !p)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
              >
                {simPlaying ? (
                  <>
                    <Pause className="h-3.5 w-3.5" /> Pausar
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" /> Retomar
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={() => {
                  pipelineRef.current.reset();
                  setRecentEvents([]);
                  setSimFrameIndex(0);
                }}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
              >
                <RotateCcw className="h-3.5 w-3.5" /> Reiniciar
              </button>
            </>
          ) : (
            <>
              {!cameraActive ? (
                <button
                  type="button"
                  disabled={isStartingCamera}
                  onClick={() => void handleStartCamera()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
                >
                  <Camera className="h-3.5 w-3.5" />{' '}
                  {isStartingCamera ? 'Iniciando...' : 'Iniciar Câmera'}
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handleStopCamera}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-500"
                >
                  <CameraOff className="h-3.5 w-3.5" /> Parar Câmera
                </button>
              )}
              <button
                type="button"
                onClick={handleSwitchCamera}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
              >
                <SwitchCamera className="h-3.5 w-3.5" />
                {facingMode === 'environment' ? 'Traseira' : 'Frontal'}
              </button>
            </>
          )}
        </div>
      </div>

      {source === 'camera' && !props.loadedModel && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
          Nenhum modelo <code>.onnx</code> carregado. A câmera exibe o enquadramento e a Zona
          de Risco; carregue um modelo no painel acima para rodar detecções reais.
        </div>
      )}

      {cameraError && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
          {cameraError}
        </div>
      )}

      {/* Viewport */}
      <div className="relative aspect-[4/3] w-full overflow-hidden rounded-2xl border border-slate-800 bg-slate-950 sm:aspect-video">
        <video
          ref={videoRef}
          playsInline
          muted
          autoPlay
          className={`h-full w-full object-contain transition-opacity ${
            source === 'camera'
              ? cameraActive
                ? 'opacity-100'
                : 'opacity-0'
              : 'hidden'
          }`}
        />
        <canvas
          ref={canvasRef}
          onPointerDown={handleCanvasPointerDown}
          className={`absolute inset-0 h-full w-full object-contain ${
            isEditingZone ? 'cursor-crosshair touch-none' : ''
          }`}
        />
        {source === 'camera' && !cameraActive && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 p-4 text-center">
            <Camera className="h-8 w-8 text-slate-600" />
            <p className="text-sm text-slate-300">
              Clique em <strong>Iniciar Câmera</strong> para posicionar o tripé.
            </p>
          </div>
        )}
      </div>

      {/* Zone Editor & Visual Toggles */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-800 bg-slate-900/60 p-3 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          {!isEditingZone ? (
            <button
              type="button"
              onClick={() => {
                setDraftPoints([]);
                setIsEditingZone(true);
              }}
              className="inline-flex items-center gap-1.5 rounded-xl border border-sky-500/50 bg-sky-500/15 px-3 py-1.5 font-medium text-sky-200 hover:bg-sky-500/25"
            >
              <Pencil className="h-3.5 w-3.5" /> Desenhar Zona de Risco
            </button>
          ) : (
            <>
              <span className="text-sky-300">
                Toque no quadro para marcar vértices ({draftPoints.length})
              </span>
              <button
                type="button"
                disabled={draftPoints.length < 3}
                onClick={handleCommitZone}
                className="inline-flex items-center gap-1 rounded-xl bg-emerald-600 px-3 py-1.5 font-medium text-white disabled:opacity-40"
              >
                <Check className="h-3.5 w-3.5" /> Concluir
              </button>
              <button
                type="button"
                disabled={draftPoints.length === 0}
                onClick={() => setDraftPoints((p) => p.slice(0, -1))}
                className="inline-flex items-center gap-1 rounded-xl border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-200 disabled:opacity-40"
              >
                <Undo2 className="h-3.5 w-3.5" /> Desfazer
              </button>
              <button
                type="button"
                onClick={() => {
                  setIsEditingZone(false);
                  setDraftPoints([]);
                }}
                className="rounded-xl border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-300"
              >
                Cancelar
              </button>
            </>
          )}

          <button
            type="button"
            onClick={() => props.onChangeRiskZone(createDefaultRiskZone())}
            className="rounded-xl border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-300 hover:bg-slate-800"
          >
            Zona Padrão
          </button>
          <button
            type="button"
            onClick={() =>
              props.onChangeRiskZone({
                ...props.riskZone,
                enabled: !props.riskZone.enabled,
              })
            }
            className={`rounded-xl border px-2.5 py-1.5 ${
              props.riskZone.enabled
                ? 'border-amber-500/40 bg-amber-500/10 text-amber-200'
                : 'border-slate-700 bg-slate-950 text-slate-400'
            }`}
          >
            {props.riskZone.enabled ? 'Zona: Ativa' : 'Zona: Desativada'}
          </button>
          <button
            type="button"
            onClick={() =>
              props.onChangeRiskZone({
                ...props.riskZone,
                enabled: false,
                points: [],
              })
            }
            className="inline-flex items-center gap-1 rounded-xl border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-400 hover:text-rose-300"
          >
            <Trash2 className="h-3.5 w-3.5" /> Limpar
          </button>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setShowRawDetections((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-xl border px-2.5 py-1.5 ${
              showRawDetections
                ? 'border-sky-500/40 bg-sky-500/15 text-sky-200'
                : 'border-slate-700 bg-slate-950 text-slate-400'
            }`}
          >
            <Eye className="h-3.5 w-3.5" /> Mostrar EPIs
          </button>
          <button
            type="button"
            onClick={() => setShowAnatomicalZones((v) => !v)}
            className={`rounded-xl border px-2.5 py-1.5 ${
              showAnatomicalZones
                ? 'border-sky-500/40 bg-sky-500/15 text-sky-200'
                : 'border-slate-700 bg-slate-950 text-slate-400'
            }`}
          >
            Zonas Anatômicas
          </button>
        </div>
      </div>

      {/* Live Telemetry Cards */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <TelemetryCard
          label="Trabalhadores na Zona"
          value={telemetry ? String(telemetry.activeWorkersInZone) : '0'}
          sublabel={
            telemetry
              ? `${telemetry.compliantWorkers} conformes · ${telemetry.confirmedViolatingWorkers} infração(ões)`
              : 'Aguardando frames'
          }
        />
        <TelemetryCard
          label="Alertas Brutos (T = 0s)"
          value={telemetry ? String(telemetry.rawAlertTriggersCumulative) : '0'}
          sublabel={`${telemetry?.rawViolationFramesCumulative ?? 0} frames brutos`}
        />
        <TelemetryCard
          label={`Confirmados (T = ${(props.confirmDurationMs / 1000).toFixed(1)}s)`}
          value={
            telemetry ? String(telemetry.confirmedAlertTriggersCumulative) : '0'
          }
          sublabel={
            telemetry
              ? `${(telemetry.falseAlertSuppressionRate * 100).toFixed(0)}% de redução vs. T=0s`
              : '—'
          }
        />
        <TelemetryCard
          label="Inferência On-Device"
          value={lastLatencyMs !== null ? `${lastLatencyMs.toFixed(1)} ms` : '—'}
          sublabel={
            lastLatencyMs !== null && lastLatencyMs > 0
              ? `${(1000 / lastLatencyMs).toFixed(1)} FPS (${props.loadedModel?.backendUsed.toUpperCase()})`
              : source === 'simulator'
                ? 'Simulador determinístico (10 FPS)'
                : 'Carregue um .onnx para medir'
          }
        />
      </div>

      {/* Recent Alert Events */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
        <div className="flex items-center gap-2 text-sm font-semibold text-white">
          <ShieldAlert className="h-4 w-4 text-amber-400" />
          Eventos de Alerta (Histerese Temporal)
        </div>
        {recentEvents.length === 0 ? (
          <p className="mt-2 text-xs text-slate-400">
            Nenhum evento confirmado ou recuperado registrado ainda nesta sessão.
          </p>
        ) : (
          <ul className="mt-2 space-y-1.5 text-xs">
            {recentEvents.map((evt) => (
              <li
                key={evt.id}
                className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-1.5"
              >
                <span
                  className={
                    evt.type === 'confirmed_violation'
                      ? 'font-medium text-rose-300'
                      : 'font-medium text-emerald-300'
                  }
                >
                  {evt.type === 'confirmed_violation'
                    ? `Infração confirmada — Trabalhador #${evt.trackId}`
                    : `Recuperado — Trabalhador #${evt.trackId}`}
                  {evt.missingItems.length > 0
                    ? ` (${evt.missingItems.join(', ')})`
                    : ''}
                </span>
                <span className="font-mono text-slate-400">
                  t={(evt.timestampMs / 1000).toFixed(1)}s
                  {evt.detectionDelayMs !== null
                    ? ` · atraso ${(evt.detectionDelayMs / 1000).toFixed(2)}s`
                    : ''}
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

function TelemetryCard({
  label,
  value,
  sublabel,
}: {
  label: string;
  value: string;
  sublabel: string;
}) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-3.5">
      <p className="text-xs text-slate-400">{label}</p>
      <p className="mt-1 font-mono text-2xl font-semibold text-white">{value}</p>
      <p className="mt-0.5 text-xs text-slate-400">{sublabel}</p>
    </div>
  );
}
