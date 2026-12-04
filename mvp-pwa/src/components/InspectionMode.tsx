import { useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react';
import {
  Camera,
  CameraOff,
  Download,
  FileImage,
  Lock,
  ScanEye,
  ShieldCheck,
} from 'lucide-react';
import {
  CompliancePipeline,
  buildInspectionReport,
  generateDeterministicScenario,
  inspectionReportToCsv,
  type InspectionReport,
  type ModelArchitecture,
  type PPEItemType,
  type RiskZone,
} from '../engine';
import { extractRgbaFromMedia, startCameraStream, stopCameraStream } from '../runtime/camera';
import {
  captureInspectionSnapshot,
  drawSyntheticSceneBackground,
} from '../runtime/canvasRenderer';
import {
  downloadDataUrl,
  downloadJson,
  downloadText,
  sanitizeFileToken,
} from '../runtime/download';
import type { LoadedModelInfo, OnnxYoloRunner } from '../runtime/onnxRunner';

type InspectionSource = 'camera' | 'image' | 'simulator';

export interface InspectionModeProps {
  runner: OnnxYoloRunner;
  loadedModel: LoadedModelInfo | null;
  architecture: ModelArchitecture;
  confThreshold: number;
  requiredPpe: PPEItemType[];
  riskZone: RiskZone;
}

export function InspectionMode(props: InspectionModeProps) {
  const [source, setSource] = useState<InspectionSource>('camera');
  const [cameraActive, setCameraActive] = useState(false);
  const [isStartingCamera, setIsStartingCamera] = useState(false);
  const [uploadedImageUrl, setUploadedImageUrl] = useState<string | null>(null);
  const [anonymizeFaces, setAnonymizeFaces] = useState(true);
  const [drawOverlayOnSnapshot, setDrawOverlayOnSnapshot] = useState(true);
  const [notes, setNotes] = useState('');
  const [isCapturing, setIsCapturing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [snapshotUrl, setSnapshotUrl] = useState<string | null>(null);
  const [report, setReport] = useState<InspectionReport | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const simCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const scratchCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  // Frame at t=5000 ms (50): Worker A compliant, Worker B without helmet, Worker C outside zone
  const sampleSimFrame = useMemo(() => {
    const frames = generateDeterministicScenario({ fps: 10, durationSec: 12 });
    return frames[50] ?? frames[0]!;
  }, []);

  useEffect(() => {
    if (source !== 'camera' && streamRef.current) {
      stopCameraStream(streamRef.current, videoRef.current);
      streamRef.current = null;
      setCameraActive(false);
    }
  }, [source]);

  useEffect(() => {
    return () => {
      stopCameraStream(streamRef.current, videoRef.current);
      streamRef.current = null;
      if (uploadedImageUrl) {
        URL.revokeObjectURL(uploadedImageUrl);
      }
    };
  }, [uploadedImageUrl]);

  useEffect(() => {
    if (source !== 'simulator' || !simCanvasRef.current) {
      return;
    }
    const canvas = simCanvasRef.current;
    canvas.width = sampleSimFrame.frameWidth;
    canvas.height = sampleSimFrame.frameHeight;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      drawSyntheticSceneBackground(
        ctx,
        sampleSimFrame.frameWidth,
        sampleSimFrame.frameHeight,
        sampleSimFrame.detections,
        sampleSimFrame.timestampMs,
      );
    }
  }, [source, sampleSimFrame]);

  const handleToggleCamera = async () => {
    setError(null);
    if (cameraActive) {
      stopCameraStream(streamRef.current, videoRef.current);
      streamRef.current = null;
      setCameraActive(false);
      return;
    }
    if (!videoRef.current) {
      return;
    }
    setIsStartingCamera(true);
    try {
      const stream = await startCameraStream(videoRef.current, {
        facingMode: 'environment',
      });
      streamRef.current = stream;
      setCameraActive(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erro ao abrir câmera.');
    } finally {
      setIsStartingCamera(false);
    }
  };

  const handleUploadPhoto = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) {
      return;
    }
    setError(null);
    if (uploadedImageUrl) {
      URL.revokeObjectURL(uploadedImageUrl);
    }
    setUploadedImageUrl(URL.createObjectURL(file));
    setSource('image');
    e.target.value = '';
  };

  const handleCaptureInspection = async () => {
    setError(null);
    setIsCapturing(true);

    try {
      if (!scratchCanvasRef.current) {
        scratchCanvasRef.current = document.createElement('canvas');
      }

      const pipeline = new CompliancePipeline({
        riskZone: props.riskZone,
        requiredPpe: props.requiredPpe,
        hysteresis: { confirmDurationMs: 0 },
      });

      if (source === 'simulator') {
        const canvas = simCanvasRef.current;
        if (!canvas) {
          throw new Error('Canvas do simulador indisponível.');
        }
        const res = pipeline.processDetections(
          sampleSimFrame.detections,
          sampleSimFrame.frameWidth,
          sampleSimFrame.frameHeight,
          sampleSimFrame.timestampMs,
        );
        const snap = captureInspectionSnapshot({
          source: canvas,
          workers: res.hysteresisStep.workers,
          detections: sampleSimFrame.detections,
          riskZone: props.riskZone,
          confirmDurationMs: 0,
          anonymizeFaces,
          drawOverlayOnSnapshot,
        });
        const built = buildInspectionReport({
          workers: res.hysteresisStep.workers,
          requiredPpe: props.requiredPpe,
          modelId: 'simulador-sintetico',
          backend: 'simulator',
          lgpdAnonymized: anonymizeFaces,
          anonymizationDurationMs: snap.anonymizationDurationMs,
          notes: notes
            ? `${notes} (Cena sintética)`
            : 'Captura sintética para verificação de fluxo LGPD',
        });
        setSnapshotUrl(snap.dataUrl);
        setReport(built);
        return;
      }

      if (!props.loadedModel) {
        throw new Error(
          'Carregue um modelo .onnx no painel superior para auditar câmera ou foto real.',
        );
      }

      const mediaEl = source === 'camera' ? videoRef.current : imgRef.current;
      if (!mediaEl) {
        throw new Error('Nenhuma fonte visual pronta para captura.');
      }

      const extracted = extractRgbaFromMedia(mediaEl, scratchCanvasRef.current);
      if (!extracted) {
        throw new Error(
          source === 'camera'
            ? 'Inicie a câmera antes de capturar a vistoria.'
            : 'Selecione uma imagem antes de capturar a vistoria.',
        );
      }

      const inf = await props.runner.runOnRgba(
        extracted.rgba,
        extracted.width,
        extracted.height,
        {
          architecture: props.architecture,
          confThreshold: props.confThreshold,
        },
      );

      const res = pipeline.processDetections(
        inf.detections,
        extracted.width,
        extracted.height,
        Date.now(),
      );

      const snap = captureInspectionSnapshot({
        source: mediaEl,
        workers: res.hysteresisStep.workers,
        detections: inf.detections,
        riskZone: props.riskZone,
        confirmDurationMs: 0,
        anonymizeFaces,
        drawOverlayOnSnapshot,
      });

      const built = buildInspectionReport({
        workers: res.hysteresisStep.workers,
        requiredPpe: props.requiredPpe,
        modelId: props.loadedModel.modelId,
        backend: props.loadedModel.backendUsed,
        lgpdAnonymized: anonymizeFaces,
        anonymizationDurationMs: snap.anonymizationDurationMs,
        notes,
      });

      setSnapshotUrl(snap.dataUrl);
      setReport(built);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Falha ao capturar vistoria.',
      );
    } finally {
      setIsCapturing(false);
    }
  };

  const filePrefix = report
    ? `vistoria_${sanitizeFileToken(report.modelId)}_${report.recordedAtIso.slice(0, 19).replace(/[:T]/g, '-')}`
    : 'vistoria_lgpd';

  return (
    <div className="space-y-4">
      {/* Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-3">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setSource('camera')}
            className={`rounded-xl px-3 py-1.5 text-xs font-medium transition ${
              source === 'camera'
                ? 'bg-sky-600 text-white'
                : 'border border-slate-700 bg-slate-950 text-slate-300'
            }`}
          >
            Câmera na Mão
          </button>
          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-800">
            <FileImage className="h-3.5 w-3.5" />
            <span>Enviar Foto</span>
            <input
              type="file"
              accept="image/*"
              onChange={handleUploadPhoto}
              className="sr-only"
            />
          </label>
          <button
            type="button"
            onClick={() => setSource('simulator')}
            className={`rounded-xl px-3 py-1.5 text-xs font-medium transition ${
              source === 'simulator'
                ? 'bg-sky-600 text-white'
                : 'border border-slate-700 bg-slate-950 text-slate-300'
            }`}
          >
            Cena Sintética (Teste LGPD)
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs">
          <label className="flex cursor-pointer items-center gap-1.5 text-emerald-300">
            <input
              type="checkbox"
              checked={anonymizeFaces}
              onChange={(e) => setAnonymizeFaces(e.target.checked)}
              className="accent-emerald-500"
            />
            <Lock className="h-3.5 w-3.5" />
            Anonimização facial LGPD
          </label>
          <label className="flex cursor-pointer items-center gap-1.5 text-slate-300">
            <input
              type="checkbox"
              checked={drawOverlayOnSnapshot}
              onChange={(e) => setDrawOverlayOnSnapshot(e.target.checked)}
              className="accent-sky-500"
            />
            Caixas no snapshot
          </label>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Preview + Capture CTA */}
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">Fonte de Captura</h2>
            {source === 'camera' && (
              <button
                type="button"
                disabled={isStartingCamera}
                onClick={() => void handleToggleCamera()}
                className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium disabled:opacity-50 ${
                  cameraActive
                    ? 'bg-rose-600 text-white'
                    : 'bg-emerald-600 text-white'
                }`}
              >
                {cameraActive ? (
                  <>
                    <CameraOff className="h-3.5 w-3.5" /> Parar Câmera
                  </>
                ) : (
                  <>
                    <Camera className="h-3.5 w-3.5" />{' '}
                    {isStartingCamera ? 'Iniciando...' : 'Ligar Câmera'}
                  </>
                )}
              </button>
            )}
          </div>

          <div className="relative aspect-[4/3] w-full overflow-hidden rounded-xl border border-slate-800 bg-slate-950 sm:aspect-video">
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
            {source === 'image' && uploadedImageUrl && (
              <img
                ref={imgRef}
                src={uploadedImageUrl}
                alt="Foto para vistoria"
                className="h-full w-full object-contain"
              />
            )}
            <canvas
              ref={simCanvasRef}
              className={`h-full w-full object-contain ${
                source === 'simulator' ? 'block' : 'hidden'
              }`}
            />
            {source === 'camera' && !cameraActive && (
              <div className="absolute inset-0 flex items-center justify-center p-4 text-center text-xs text-slate-400">
                Ligue a câmera traseira para apontar para a equipe e congelar a vistoria.
              </div>
            )}
            {source === 'image' && !uploadedImageUrl && (
              <div className="absolute inset-0 flex items-center justify-center p-4 text-center text-xs text-slate-400">
                Selecione uma foto acima para executar a auditoria offline.
              </div>
            )}
          </div>

          <input
            type="text"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Observação da frente de serviço (opcional, entra no CSV/JSON)..."
            className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
          />

          <button
            type="button"
            disabled={isCapturing}
            onClick={() => void handleCaptureInspection()}
            className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-sky-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-sky-500 disabled:opacity-50"
          >
            <ScanEye className="h-4 w-4" />
            {isCapturing ? 'Processando vistoria...' : 'Capturar Vistoria (LGPD)'}
          </button>
        </div>

        {/* Snapshot Result */}
        <div className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">
              Snapshot Anonimizado & Relatório
            </h2>
            {report?.anonymizationDurationMs !== null &&
              report?.anonymizationDurationMs !== undefined && (
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-xs text-emerald-300">
                  <ShieldCheck className="h-3.5 w-3.5" />
                  LGPD: {report.anonymizationDurationMs.toFixed(2)} ms
                </span>
              )}
          </div>

          {snapshotUrl && report ? (
            <div className="space-y-3">
              <img
                src={snapshotUrl}
                alt="Snapshot da vistoria"
                className="aspect-video w-full rounded-xl border border-slate-800 bg-slate-950 object-contain"
              />

              <div className="grid grid-cols-3 gap-2 text-center text-xs">
                <div className="rounded-xl border border-slate-800 bg-slate-950 p-2">
                  <p className="text-slate-400">Na Zona</p>
                  <p className="font-mono text-lg font-semibold text-white">
                    {report.summary.workersInZone}
                  </p>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-950 p-2">
                  <p className="text-slate-400">Conformes</p>
                  <p className="font-mono text-lg font-semibold text-emerald-300">
                    {report.summary.compliantWorkers}
                  </p>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-950 p-2">
                  <p className="text-slate-400">Taxa</p>
                  <p className="font-mono text-lg font-semibold text-sky-300">
                    {(report.summary.complianceRate * 100).toFixed(0)}%
                  </p>
                </div>
              </div>

              {report.checklist.length > 0 && (
                <div className="overflow-x-auto rounded-xl border border-slate-800">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-950 text-slate-400">
                      <tr>
                        <th className="px-2.5 py-2">ID</th>
                        <th className="px-2.5 py-2">Zona</th>
                        <th className="px-2.5 py-2">Status</th>
                        <th className="px-2.5 py-2">Faltando</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800 bg-slate-950/40">
                      {report.checklist.map((row) => (
                        <tr key={row.trackId}>
                          <td className="px-2.5 py-1.5 font-mono">#{row.trackId}</td>
                          <td className="px-2.5 py-1.5">
                            {row.inRiskZone ? 'Dentro' : 'Fora'}
                          </td>
                          <td
                            className={`px-2.5 py-1.5 font-medium ${
                              !row.inRiskZone
                                ? 'text-slate-400'
                                : row.compliant
                                  ? 'text-emerald-300'
                                  : 'text-rose-300'
                            }`}
                          >
                            {!row.inRiskZone
                              ? 'Isento'
                              : row.compliant
                                ? 'Conforme'
                                : 'Não Conforme'}
                          </td>
                          <td className="px-2.5 py-1.5 text-slate-300">
                            {row.missingItems.join(', ') || '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => downloadDataUrl(`${filePrefix}.png`, snapshotUrl)}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
                >
                  <Download className="h-3.5 w-3.5" /> Foto LGPD (.png)
                </button>
                <button
                  type="button"
                  onClick={() => downloadJson(`${filePrefix}.json`, report)}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
                >
                  <Download className="h-3.5 w-3.5" /> Relatório (.json)
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadText(
                      `${filePrefix}.csv`,
                      inspectionReportToCsv(report),
                      'text/csv;charset=utf-8',
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
                >
                  <Download className="h-3.5 w-3.5" /> Checklist (.csv)
                </button>
              </div>
            </div>
          ) : (
            <div className="flex aspect-video items-center justify-center rounded-xl border border-dashed border-slate-800 p-6 text-center text-xs text-slate-400">
              Capture uma vistoria para gerar o snapshot com rostos pixelizados (LGPD) e o
              checklist exportável offline.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
