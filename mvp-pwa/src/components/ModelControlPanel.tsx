import { useState, type ChangeEvent } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  FolderOpen,
  HardDriveUpload,
  Loader2,
  SlidersHorizontal,
} from 'lucide-react';
import {
  PPE_ITEM_TYPES,
  type ModelArchitecture,
  type ModelPrecision,
  type PPEItemType,
} from '../engine';
import type { DeviceCapabilities } from '../runtime/ortConfig';
import type { BackendPreference, LoadedModelInfo } from '../runtime/onnxRunner';

const PPE_LABELS: Record<PPEItemType, string> = {
  helmet: 'Capacete',
  vest: 'Colete',
  goggles: 'Óculos',
  gloves: 'Luvas',
  boots: 'Botas',
};

export interface ModelControlPanelProps {
  capabilities: DeviceCapabilities | null;
  loadedModel: LoadedModelInfo | null;
  isLoadingModel: boolean;
  modelError: string | null;
  backendPreference: BackendPreference;
  architecture: ModelArchitecture;
  precision: ModelPrecision;
  confirmDurationMs: number;
  confThreshold: number;
  requiredPpe: PPEItemType[];
  onLoadFile: (file: File) => void;
  onLoadFromUrl: (url: string) => void;
  onChangeBackendPreference: (pref: BackendPreference) => void;
  onChangeArchitecture: (arch: ModelArchitecture) => void;
  onChangePrecision: (prec: ModelPrecision) => void;
  onChangeConfirmDurationMs: (ms: number) => void;
  onChangeConfThreshold: (conf: number) => void;
  onToggleRequiredPpe: (item: PPEItemType) => void;
}

export function ModelControlPanel(props: ModelControlPanelProps) {
  const [expanded, setExpanded] = useState(true);
  const [modelUrl, setModelUrl] = useState('/models/yolo11n_ppe_640.onnx');

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      props.onLoadFile(file);
      e.target.value = '';
    }
  };

  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/70">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left"
      >
        <div className="flex flex-wrap items-center gap-2">
          <Cpu className="h-4 w-4 text-sky-400" />
          <span className="text-sm font-semibold text-white">
            Motor ONNX & Regras de Auditoria
          </span>
          {props.loadedModel ? (
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-xs font-medium text-emerald-300">
              <CheckCircle2 className="h-3 w-3" />
              {props.loadedModel.modelId} ({props.loadedModel.backendUsed.toUpperCase()} ·{' '}
              {props.loadedModel.inputSize}px · {props.loadedModel.precision.toUpperCase()})
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-0.5 text-xs font-medium text-amber-300">
              <AlertTriangle className="h-3 w-3" />
              Sem modelo .onnx carregado
            </span>
          )}
        </div>
        {expanded ? (
          <ChevronUp className="h-4 w-4 shrink-0 text-slate-400" />
        ) : (
          <ChevronDown className="h-4 w-4 shrink-0 text-slate-400" />
        )}
      </button>

      {expanded && (
        <div className="space-y-4 border-t border-slate-800 px-4 py-4">
          {/* Hardware & Security Badges */}
          {props.capabilities && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <StatusBadge
                ok={props.capabilities.hasWebGpu}
                label={
                  props.capabilities.hasWebGpu
                    ? `WebGPU: ${props.capabilities.webGpuAdapterLabel ?? 'Disponível'}`
                    : 'WebGPU indisponível (usará WASM)'
                }
              />
              <StatusBadge
                ok={props.capabilities.crossOriginIsolated}
                label={
                  props.capabilities.crossOriginIsolated
                    ? 'COOP/COEP ativo (WASM threads)'
                    : 'Single-thread WASM (sem COOP/COEP)'
                }
              />
              {props.capabilities.hardwareConcurrency !== null && (
                <span className="rounded-md border border-slate-700 bg-slate-950 px-2 py-0.5 text-slate-300">
                  {props.capabilities.hardwareConcurrency} núcleos CPU
                </span>
              )}
              {!props.capabilities.isSecureContext && (
                <span className="rounded-md border border-rose-500/40 bg-rose-500/10 px-2 py-0.5 text-rose-300">
                  Contexto HTTP inseguro: câmera mobile exige npm run dev:mobile
                </span>
              )}
            </div>
          )}

          {/* ONNX Loading */}
          <div className="grid gap-3 md:grid-cols-2">
            <label className="flex cursor-pointer items-center justify-center gap-2 rounded-xl border border-dashed border-sky-500/50 bg-sky-500/10 px-4 py-2.5 text-sm font-medium text-sky-200 transition hover:bg-sky-500/20">
              {props.isLoadingModel ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <HardDriveUpload className="h-4 w-4" />
              )}
              <span>
                {props.isLoadingModel
                  ? 'Carregando sessão ONNX...'
                  : 'Selecionar arquivo .onnx do dispositivo'}
              </span>
              <input
                type="file"
                accept=".onnx"
                onChange={handleFileChange}
                disabled={props.isLoadingModel}
                className="sr-only"
              />
            </label>

            <div className="flex gap-2">
              <input
                type="text"
                value={modelUrl}
                onChange={(e) => setModelUrl(e.target.value)}
                placeholder="/models/yolo11n_ppe_640.onnx"
                className="min-w-0 flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
              />
              <button
                type="button"
                disabled={props.isLoadingModel || !modelUrl.trim()}
                onClick={() => props.onLoadFromUrl(modelUrl.trim())}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:opacity-50"
              >
                <FolderOpen className="h-3.5 w-3.5" />
                Carregar URL
              </button>
            </div>
          </div>

          {props.loadedModel?.fallbackReason && (
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
              <strong>Fallback automático:</strong> {props.loadedModel.fallbackReason}
            </div>
          )}

          {props.modelError && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              {props.modelError}
            </div>
          )}

          {props.loadedModel && (
            <div className="grid gap-2 rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-xs text-slate-300 sm:grid-cols-4">
              <div>
                <span className="text-slate-500">Arquivo:</span>{' '}
                <span className="font-mono text-slate-200">
                  {props.loadedModel.fileName}
                </span>
              </div>
              <div>
                <span className="text-slate-500">Tamanho:</span>{' '}
                <span className="font-mono text-slate-200">
                  {(props.loadedModel.fileSizeBytes / (1024 * 1024)).toFixed(2)} MB
                </span>
              </div>
              <div>
                <span className="text-slate-500">Entrada:</span>{' '}
                <span className="font-mono text-slate-200">
                  {props.loadedModel.inputType} [{props.loadedModel.inputShape.join('×')}]
                </span>
              </div>
              <div>
                <span className="text-slate-500">Saída:</span>{' '}
                <span className="font-mono text-slate-200">
                  [{props.loadedModel.outputShape.join('×') || 'dinâmica'}]
                </span>
              </div>
            </div>
          )}

          {/* Shared Controls */}
          <div className="grid gap-4 border-t border-slate-800/80 pt-3 sm:grid-cols-2 lg:grid-cols-4">
            <label className="flex flex-col gap-1 text-xs">
              <span className="text-slate-400">Backend de Inferência</span>
              <select
                value={props.backendPreference}
                disabled={props.isLoadingModel}
                onChange={(e) =>
                  props.onChangeBackendPreference(e.target.value as BackendPreference)
                }
                className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
              >
                <option value="auto">Automático (WebGPU → WASM)</option>
                <option value="webgpu">Forçar WebGPU</option>
                <option value="wasm">Forçar WASM</option>
              </select>
            </label>

            <label className="flex flex-col gap-1 text-xs">
              <span className="text-slate-400">Arquitetura YOLO</span>
              <select
                value={props.architecture}
                onChange={(e) =>
                  props.onChangeArchitecture(e.target.value as ModelArchitecture)
                }
                className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
              >
                <option value="auto">Auto (por shape do tensor)</option>
                <option value="yolov8">YOLOv8n (com NMS)</option>
                <option value="yolov10">YOLOv10n (NMS-free)</option>
                <option value="yolo11">YOLO11n (com NMS)</option>
              </select>
            </label>

            <label className="flex flex-col gap-1 text-xs">
              <span className="text-slate-400">Precisão (etiqueta de exportação)</span>
              <select
                value={props.precision}
                onChange={(e) =>
                  props.onChangePrecision(e.target.value as ModelPrecision)
                }
                className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
              >
                <option value="fp32">FP32</option>
                <option value="fp16">FP16</option>
                <option value="int8">INT8</option>
              </select>
            </label>

            <div className="flex flex-col gap-1 text-xs">
              <div className="flex items-center justify-between text-slate-400">
                <span>Histerese Temporal (T)</span>
                <span className="font-mono font-semibold text-sky-300">
                  {(props.confirmDurationMs / 1000).toFixed(1)} s
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={5000}
                step={500}
                value={props.confirmDurationMs}
                onChange={(e) => props.onChangeConfirmDurationMs(Number(e.target.value))}
                className="mt-2 accent-sky-500"
              />
            </div>
          </div>

          <div className="flex flex-col gap-3 border-t border-slate-800/80 pt-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 text-xs text-slate-400">
                <SlidersHorizontal className="h-3.5 w-3.5" />
                EPIs obrigatórios:
              </span>
              {PPE_ITEM_TYPES.map((item) => {
                const active = props.requiredPpe.includes(item);
                return (
                  <button
                    key={item}
                    type="button"
                    onClick={() => props.onToggleRequiredPpe(item)}
                    className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                      active
                        ? 'border-sky-500/60 bg-sky-500/20 text-sky-200'
                        : 'border-slate-700 bg-slate-950 text-slate-400 hover:border-slate-600'
                    }`}
                  >
                    {PPE_LABELS[item]}
                  </button>
                );
              })}
            </div>

            <label className="flex items-center gap-3 text-xs text-slate-400">
              <span>Confiança mín.:</span>
              <input
                type="range"
                min={0.15}
                max={0.75}
                step={0.05}
                value={props.confThreshold}
                onChange={(e) => props.onChangeConfThreshold(Number(e.target.value))}
                className="w-28 accent-sky-500"
              />
              <span className="w-10 font-mono text-slate-200">
                {props.confThreshold.toFixed(2)}
              </span>
            </label>
          </div>
        </div>
      )}
    </section>
  );
}

function StatusBadge({ ok, label }: { ok: boolean; label: string }) {
  return (
    <span
      className={`rounded-md border px-2 py-0.5 ${
        ok
          ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
          : 'border-slate-700 bg-slate-950 text-slate-400'
      }`}
    >
      {label}
    </span>
  );
}
