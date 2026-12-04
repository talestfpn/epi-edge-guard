import { useEffect, useRef, useState } from 'react';
import { FlaskConical, ScanEye, ShieldCheck, Video } from 'lucide-react';
import {
  DEFAULT_REQUIRED_PPE,
  createDefaultRiskZone,
  inferModelHintsFromFilename,
  type ModelArchitecture,
  type ModelPrecision,
  type PPEItemType,
  type RiskZone,
} from './engine';
import { InspectionMode } from './components/InspectionMode';
import { LabBenchmarkMode } from './components/LabBenchmarkMode';
import { ModelControlPanel } from './components/ModelControlPanel';
import { MonitoringMode } from './components/MonitoringMode';
import {
  OnnxYoloRunner,
  type BackendPreference,
  type LoadedModelInfo,
} from './runtime/onnxRunner';
import {
  detectDeviceCapabilities,
  type DeviceCapabilities,
} from './runtime/ortConfig';

type AppTab = 'monitoring' | 'inspection' | 'lab';

interface CachedModelSource {
  buffer: ArrayBuffer;
  fileName: string;
  fileSizeBytes: number;
}

export function App() {
  const [activeTab, setActiveTab] = useState<AppTab>('monitoring');

  const runnerRef = useRef<OnnxYoloRunner | null>(null);
  if (!runnerRef.current) {
    runnerRef.current = new OnnxYoloRunner();
  }
  const cachedSourceRef = useRef<CachedModelSource | null>(null);

  const [capabilities, setCapabilities] = useState<DeviceCapabilities | null>(null);
  const [loadedModel, setLoadedModel] = useState<LoadedModelInfo | null>(null);
  const [isLoadingModel, setIsLoadingModel] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);

  const [backendPreference, setBackendPreference] =
    useState<BackendPreference>('auto');
  const [architecture, setArchitecture] = useState<ModelArchitecture>('auto');
  const [precision, setPrecision] = useState<ModelPrecision>('fp32');
  const [confirmDurationMs, setConfirmDurationMs] = useState(3000);
  const [confThreshold, setConfThreshold] = useState(0.35);
  const [requiredPpe, setRequiredPpe] = useState<PPEItemType[]>([
    ...DEFAULT_REQUIRED_PPE,
  ]);
  const [riskZone, setRiskZone] = useState<RiskZone>(() => createDefaultRiskZone());

  useEffect(() => {
    void detectDeviceCapabilities().then(setCapabilities);
    return () => {
      void runnerRef.current?.dispose();
    };
  }, []);

  const loadModelSource = async (
    source: CachedModelSource,
    opts: {
      backendPref: BackendPreference;
      arch: ModelArchitecture;
      prec: ModelPrecision;
    },
  ) => {
    const runner = runnerRef.current;
    if (!runner) {
      return;
    }

    setIsLoadingModel(true);
    setModelError(null);
    try {
      const info = await runner.loadFromBuffer(source.buffer, {
        fileName: source.fileName,
        fileSizeBytes: source.fileSizeBytes,
        backendPreference: opts.backendPref,
        architecture: opts.arch,
        precision: opts.prec,
      });
      cachedSourceRef.current = source;
      setLoadedModel(info);
      setArchitecture(info.architecture);
      setPrecision(info.precision);
    } catch (err) {
      setModelError(
        err instanceof Error ? err.message : 'Erro ao carregar modelo ONNX.',
      );
      setLoadedModel(null);
    } finally {
      setIsLoadingModel(false);
    }
  };

  const handleLoadFile = async (file: File) => {
    const hints = inferModelHintsFromFilename(file.name);
    const buffer = await file.arrayBuffer();
    await loadModelSource(
      { buffer, fileName: file.name, fileSizeBytes: file.size },
      {
        backendPref: backendPreference,
        arch: hints.architecture,
        prec: hints.precision,
      },
    );
  };

  const handleLoadFromUrl = async (url: string) => {
    setIsLoadingModel(true);
    setModelError(null);
    try {
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(
          `Não foi possível carregar "${url}" (HTTP ${res.status}). Coloque o arquivo em mvp-pwa/public/models/ ou envie pelo seletor local.`,
        );
      }
      const buffer = await res.arrayBuffer();
      const fileName = url.split('/').pop() || 'model.onnx';
      const hints = inferModelHintsFromFilename(fileName);
      await loadModelSource(
        { buffer, fileName, fileSizeBytes: buffer.byteLength },
        {
          backendPref: backendPreference,
          arch: hints.architecture,
          prec: hints.precision,
        },
      );
    } catch (err) {
      setModelError(
        err instanceof Error ? err.message : 'Erro ao baixar modelo ONNX.',
      );
      setIsLoadingModel(false);
    }
  };

  const handleChangeBackendPreference = (pref: BackendPreference) => {
    setBackendPreference(pref);
    const cached = cachedSourceRef.current;
    if (cached) {
      void loadModelSource(cached, {
        backendPref: pref,
        arch: architecture,
        prec: precision,
      });
    }
  };

  const handleChangeArchitecture = (arch: ModelArchitecture) => {
    setArchitecture(arch);
    const cached = cachedSourceRef.current;
    if (cached) {
      void loadModelSource(cached, {
        backendPref: backendPreference,
        arch,
        prec: precision,
      });
    }
  };

  const handleChangePrecision = (prec: ModelPrecision) => {
    setPrecision(prec);
    const cached = cachedSourceRef.current;
    if (cached) {
      void loadModelSource(cached, {
        backendPref: backendPreference,
        arch: architecture,
        prec,
      });
    }
  };

  const handleToggleRequiredPpe = (item: PPEItemType) => {
    setRequiredPpe((prev) => {
      if (prev.includes(item)) {
        // Keep at least one item active to prevent an empty compliance rule
        return prev.length > 1 ? prev.filter((p) => p !== item) : prev;
      }
      return [...prev, item];
    });
  };

  return (
    <div className="min-h-screen bg-slate-950 pb-10 text-slate-100">
      <header className="sticky top-0 z-20 border-b border-slate-800 bg-slate-900/85 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-col gap-3 px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-3">
            <img
              src="/icon.svg"
              alt="EPI Edge Guard"
              className="h-9 w-9 rounded-xl shadow-sm"
            />
            <div>
              <h1 className="text-base font-semibold tracking-tight text-white">
                EPI Edge Guard
              </h1>
              <p className="text-xs text-slate-400">
                Auditoria de EPIs 100% on-device · WebGPU / WASM · LGPD
              </p>
            </div>
          </div>

          <nav className="grid grid-cols-3 gap-1.5 rounded-xl border border-slate-800 bg-slate-950 p-1">
            <TabButton
              active={activeTab === 'monitoring'}
              onClick={() => setActiveTab('monitoring')}
              icon={<Video className="h-3.5 w-3.5" />}
              label="Tripé"
            />
            <TabButton
              active={activeTab === 'inspection'}
              onClick={() => setActiveTab('inspection')}
              icon={<ScanEye className="h-3.5 w-3.5" />}
              label="Vistoria"
            />
            <TabButton
              active={activeTab === 'lab'}
              onClick={() => setActiveTab('lab')}
              icon={<FlaskConical className="h-3.5 w-3.5" />}
              label="Lab A/B"
            />
          </nav>
        </div>
      </header>

      <main className="mx-auto flex max-w-6xl flex-col gap-5 px-4 pt-5">
        <ModelControlPanel
          capabilities={capabilities}
          loadedModel={loadedModel}
          isLoadingModel={isLoadingModel}
          modelError={modelError}
          backendPreference={backendPreference}
          architecture={architecture}
          precision={precision}
          confirmDurationMs={confirmDurationMs}
          confThreshold={confThreshold}
          requiredPpe={requiredPpe}
          onLoadFile={(file) => void handleLoadFile(file)}
          onLoadFromUrl={(url) => void handleLoadFromUrl(url)}
          onChangeBackendPreference={handleChangeBackendPreference}
          onChangeArchitecture={handleChangeArchitecture}
          onChangePrecision={handleChangePrecision}
          onChangeConfirmDurationMs={setConfirmDurationMs}
          onChangeConfThreshold={setConfThreshold}
          onToggleRequiredPpe={handleToggleRequiredPpe}
        />

        {activeTab === 'monitoring' && (
          <MonitoringMode
            runner={runnerRef.current}
            loadedModel={loadedModel}
            architecture={architecture}
            confirmDurationMs={confirmDurationMs}
            confThreshold={confThreshold}
            requiredPpe={requiredPpe}
            riskZone={riskZone}
            onChangeRiskZone={setRiskZone}
          />
        )}

        {activeTab === 'inspection' && (
          <InspectionMode
            runner={runnerRef.current}
            loadedModel={loadedModel}
            architecture={architecture}
            confThreshold={confThreshold}
            requiredPpe={requiredPpe}
            riskZone={riskZone}
          />
        )}

        {activeTab === 'lab' && (
          <LabBenchmarkMode
            runner={runnerRef.current}
            loadedModel={loadedModel}
            capabilities={capabilities}
            architecture={architecture}
            confirmDurationMs={confirmDurationMs}
            confThreshold={confThreshold}
            requiredPpe={requiredPpe}
            riskZone={riskZone}
          />
        )}

        <footer className="flex items-center justify-between border-t border-slate-900 pt-4 text-xs text-slate-500">
          <span className="inline-flex items-center gap-1.5">
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-500" />
            Processamento 100% local no navegador (nenhum vídeo ou rosto é enviado a
            servidores)
          </span>
          <span>POLI-UPE · MIT</span>
        </footer>
      </main>
    </div>
  );
}

function TabButton({
  active,
  onClick,
  icon,
  label,
}: {
  active: boolean;
  onClick: () => void;
  icon: React.ReactNode;
  label: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`inline-flex items-center justify-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
        active
          ? 'bg-sky-600 text-white shadow-sm'
          : 'text-slate-400 hover:text-slate-200'
      }`}
    >
      {icon}
      <span>{label}</span>
    </button>
  );
}

export default App;
