export interface StartCameraOptions {
  facingMode?: 'environment' | 'user';
  idealWidth?: number;
  idealHeight?: number;
}

function translateCameraError(error: unknown): Error {
  if (!(error instanceof Error)) {
    return new Error('Erro desconhecido ao acessar a câmera.');
  }

  switch (error.name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
      return new Error(
        'Permissão da câmera negada. Autorize o acesso à câmera nas configurações do navegador.',
      );
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return new Error('Nenhuma câmera foi encontrada neste dispositivo.');
    case 'NotReadableError':
    case 'TrackStartError':
      return new Error(
        'A câmera está em uso por outro aplicativo ou indisponível no momento.',
      );
    case 'OverconstrainedError':
      return new Error(
        'Não foi possível iniciar a câmera com a resolução/lente solicitada.',
      );
    default:
      return new Error(`Falha ao abrir a câmera: ${error.message}`);
  }
}

/**
 * Starts a live camera stream on `videoEl`, translating secure-context and
 * mobile browser permission errors into clear Portuguese guidance.
 */
export async function startCameraStream(
  videoEl: HTMLVideoElement,
  options?: StartCameraOptions,
): Promise<MediaStream> {
  if (typeof globalThis.isSecureContext === 'boolean' && !globalThis.isSecureContext) {
    throw new Error(
      'O acesso à câmera exige HTTPS (ou localhost). No celular via Wi-Fi, execute "npm run dev:mobile" e acesse via https://.',
    );
  }

  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error(
      'API de câmera (getUserMedia) indisponível neste navegador.',
    );
  }

  const facingMode = options?.facingMode ?? 'environment';
  const idealWidth = options?.idealWidth ?? 1280;
  const idealHeight = options?.idealHeight ?? 720;

  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: facingMode },
        width: { ideal: idealWidth },
        height: { ideal: idealHeight },
      },
    });
  } catch (err) {
    throw translateCameraError(err);
  }

  videoEl.playsInline = true;
  videoEl.muted = true;
  videoEl.autoplay = true;
  videoEl.setAttribute('playsinline', 'true');
  videoEl.setAttribute('muted', 'true');
  videoEl.srcObject = stream;

  await new Promise<void>((resolve) => {
    if (videoEl.readyState >= 1 && videoEl.videoWidth > 0) {
      resolve();
      return;
    }
    let settled = false;
    const finish = () => {
      if (settled) {
        return;
      }
      settled = true;
      window.clearTimeout(timeoutId);
      videoEl.removeEventListener('loadedmetadata', finish);
      videoEl.removeEventListener('canplay', finish);
      resolve();
    };
    const timeoutId = window.setTimeout(finish, 2500);
    videoEl.addEventListener('loadedmetadata', finish);
    videoEl.addEventListener('canplay', finish);
  });

  try {
    await videoEl.play();
  } catch (err) {
    stopCameraStream(stream, videoEl);
    throw translateCameraError(err);
  }
  return stream;
}

/** Stops all media tracks in `stream` and detaches `videoEl` cleanly. */
export function stopCameraStream(
  stream: MediaStream | null,
  videoEl?: HTMLVideoElement | null,
): void {
  if (stream) {
    for (const track of stream.getTracks()) {
      track.stop();
    }
  }
  if (videoEl) {
    videoEl.pause();
    videoEl.srcObject = null;
  }
}

export interface ExtractedRgbaFrame {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
}

/**
 * Extracts raw RGBA pixels from a video, image, or canvas element using a
 * reusable offscreen scratch canvas to avoid per-frame DOM allocations.
 */
export function extractRgbaFromMedia(
  source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
  scratchCanvas: HTMLCanvasElement,
): ExtractedRgbaFrame | null {
  let width = 0;
  let height = 0;

  if (source instanceof HTMLVideoElement) {
    if (source.readyState < 2 || source.videoWidth <= 0 || source.videoHeight <= 0) {
      return null;
    }
    width = source.videoWidth;
    height = source.videoHeight;
  } else if (source instanceof HTMLImageElement) {
    if (!source.complete || source.naturalWidth <= 0 || source.naturalHeight <= 0) {
      return null;
    }
    width = source.naturalWidth;
    height = source.naturalHeight;
  } else {
    if (source.width <= 0 || source.height <= 0) {
      return null;
    }
    width = source.width;
    height = source.height;
  }

  if (scratchCanvas.width !== width || scratchCanvas.height !== height) {
    scratchCanvas.width = width;
    scratchCanvas.height = height;
  }

  const ctx = scratchCanvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    return null;
  }

  ctx.drawImage(source, 0, 0, width, height);
  const imageData = ctx.getImageData(0, 0, width, height);
  return {
    rgba: imageData.data,
    width,
    height,
  };
}
