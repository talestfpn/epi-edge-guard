import {
  anonymizeWorkersInImageData,
  computeAnatomicalRegion,
  resolveRiskZonePoints,
  type CompliancePhase,
  type Detection,
  type PPEItemType,
  type Point2D,
  type RiskZone,
  type WorkerComplianceState,
} from '../engine';

const PHASE_COLORS: Record<CompliancePhase, string> = {
  compliant: '#10b981',
  pending_violation: '#f59e0b',
  confirmed_violation: '#ef4444',
  recovering: '#ef4444',
  outside_zone: '#94a3b8',
};

const PHASE_LABELS_PT: Record<CompliancePhase, string> = {
  compliant: 'CONFORME',
  pending_violation: 'PENDENTE',
  confirmed_violation: 'INFRAÇÃO',
  recovering: 'RECUPERANDO',
  outside_zone: 'FORA ZONA',
};

const PPE_LABELS_PT: Record<PPEItemType, string> = {
  helmet: 'Capacete',
  vest: 'Colete',
  goggles: 'Óculos',
  gloves: 'Luvas',
  boots: 'Botas',
};

export interface DrawOverlayOptions {
  width: number;
  height: number;
  workers: readonly WorkerComplianceState[];
  detections: readonly Detection[];
  riskZone: RiskZone | null;
  confirmDurationMs: number;
  showRawDetections?: boolean;
  showAnatomicalZones?: boolean;
  isEditingZone?: boolean;
  draftZonePoints?: readonly Point2D[];
}

function drawRoundedLabel(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  bgColor: string,
  textColor = '#ffffff',
): void {
  ctx.font = '600 12px ui-sans-serif, system-ui, -apple-system, sans-serif';
  const paddingX = 6;
  const metrics = ctx.measureText(text);
  const boxW = metrics.width + paddingX * 2;
  const boxH = 20;
  const clampedX = Math.max(2, x);
  const clampedY = Math.max(2, y);

  ctx.fillStyle = bgColor;
  ctx.fillRect(clampedX, clampedY, boxW, boxH);
  ctx.fillStyle = textColor;
  ctx.fillText(text, clampedX + paddingX, clampedY + 14);
}

/**
 * Renders an illustrative construction site synthetic backdrop + silhouettes for
 * the deterministic visual simulator (always labeled as synthetic).
 */
export function drawSyntheticSceneBackground(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  detections: readonly Detection[],
  timestampMs: number,
): void {
  const sky = ctx.createLinearGradient(0, 0, 0, height);
  sky.addColorStop(0, '#0f172a');
  sky.addColorStop(0.55, '#1e293b');
  sky.addColorStop(1, '#111827');
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, width, height);

  // Subtle floor grid
  const floorY = Math.round(height * 0.32);
  ctx.fillStyle = 'rgba(30, 41, 59, 0.75)';
  ctx.fillRect(0, floorY, width, height - floorY);

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
  ctx.lineWidth = 1;
  for (let x = 0; x < width; x += 64) {
    ctx.beginPath();
    ctx.moveTo(x, floorY);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let y = floorY; y < height; y += 48) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  // Silhouettes from synthetic detections
  for (const det of detections) {
    const { x1, y1, x2, y2 } = det.bbox;
    const w = x2 - x1;
    const h = y2 - y1;
    if (det.className === 'Person') {
      // Torso & legs silhouette
      ctx.fillStyle = det.score < 0.5 ? 'rgba(148, 163, 184, 0.35)' : '#475569';
      ctx.fillRect(x1 + w * 0.15, y1 + h * 0.22, w * 0.7, h * 0.75);
      // Head
      ctx.fillStyle = '#cbd5e1';
      ctx.beginPath();
      ctx.arc(x1 + w / 2, y1 + h * 0.13, w * 0.18, 0, Math.PI * 2);
      ctx.fill();
    } else if (det.className === 'vest') {
      ctx.fillStyle = 'rgba(234, 179, 8, 0.85)';
      ctx.fillRect(x1, y1, w, h);
    } else if (det.className === 'helmet') {
      ctx.fillStyle = 'rgba(249, 115, 22, 0.92)';
      ctx.beginPath();
      ctx.ellipse(
        x1 + w / 2,
        y1 + h * 0.65,
        w * 0.5,
        h * 0.55,
        0,
        Math.PI,
        Math.PI * 2,
      );
      ctx.fill();
    }
  }

  // Visible synthetic watermark banner
  drawRoundedLabel(
    ctx,
    `SIMULADOR DETERMINÍSTICO — CENA SINTÉTICA (${(timestampMs / 1000).toFixed(1)}s)`,
    width - 420,
    12,
    'rgba(217, 119, 6, 0.9)',
  );
}

/**
 * Draws the Risk Zone polygon, anatomical debug sub-regions, raw PPE detections,
 * worker tracking boxes, foot points, and Temporal Hysteresis progress bars.
 */
export function drawComplianceOverlay(
  ctx: CanvasRenderingContext2D,
  options: DrawOverlayOptions,
): void {
  const { width, height, riskZone } = options;

  // 1. Active Risk Zone
  if (riskZone && riskZone.points.length >= 3 && (riskZone.enabled || options.isEditingZone)) {
    const pts = resolveRiskZonePoints(riskZone, width, height);
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(pts[0]!.x, pts[0]!.y);
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i]!.x, pts[i]!.y);
    }
    ctx.closePath();
    ctx.fillStyle = riskZone.enabled
      ? 'rgba(245, 158, 11, 0.14)'
      : 'rgba(148, 163, 184, 0.08)';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 5]);
    ctx.strokeStyle = riskZone.enabled ? '#f59e0b' : '#64748b';
    ctx.stroke();
    ctx.restore();

    drawRoundedLabel(
      ctx,
      riskZone.enabled ? `Zona de Risco: ${riskZone.name}` : 'Zona de Risco (Desativada)',
      pts[0]!.x,
      pts[0]!.y - 22,
      'rgba(15, 23, 42, 0.8)',
      riskZone.enabled ? '#fcd34d' : '#94a3b8',
    );
  }

  // 2. Interactive Zone Draft Vertices
  if (options.isEditingZone && options.draftZonePoints && options.draftZonePoints.length > 0) {
    const draftPx = options.draftZonePoints.map((pt) => ({
      x: pt.x * width,
      y: pt.y * height,
    }));
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(draftPx[0]!.x, draftPx[0]!.y);
    for (let i = 1; i < draftPx.length; i++) {
      ctx.lineTo(draftPx[i]!.x, draftPx[i]!.y);
    }
    if (draftPx.length >= 3) {
      ctx.closePath();
      ctx.fillStyle = 'rgba(56, 189, 248, 0.16)';
      ctx.fill();
    }
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.restore();

    draftPx.forEach((pt, idx) => {
      ctx.fillStyle = '#0284c7';
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.fillStyle = '#ffffff';
      ctx.font = '700 11px ui-sans-serif, system-ui, sans-serif';
      ctx.fillText(String(idx + 1), pt.x - 3.5, pt.y + 4);
    });
  }

  // 3. Raw PPE Detections
  if (options.showRawDetections) {
    for (const det of options.detections) {
      if (det.className === 'Person') {
        continue;
      }
      const isNegative = det.className.startsWith('no_');
      const color = isNegative ? '#fb7185' : '#38bdf8';
      const w = det.bbox.x2 - det.bbox.x1;
      const h = det.bbox.y2 - det.bbox.y1;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(det.bbox.x1, det.bbox.y1, w, h);
      ctx.restore();
      drawRoundedLabel(
        ctx,
        `${det.className} ${(det.score * 100).toFixed(0)}%`,
        det.bbox.x1,
        det.bbox.y1 - 19,
        'rgba(15, 23, 42, 0.78)',
        color,
      );
    }
  }

  // 4. Workers + Anatomical Debug + Hysteresis Progress
  for (const worker of options.workers) {
    const { observation, phase, confirmationProgress, nonCompliantAccumMs } = worker;
    const { personBBox, footPoint, missingItems, requiredPpe } = observation;
    const color = PHASE_COLORS[phase];
    const w = personBBox.x2 - personBBox.x1;
    const h = personBBox.y2 - personBBox.y1;

    if (options.showAnatomicalZones) {
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
      ctx.lineWidth = 1;
      for (const item of requiredPpe) {
        const reg = computeAnatomicalRegion(personBBox, item);
        ctx.strokeRect(reg.x1, reg.y1, reg.x2 - reg.x1, reg.y2 - reg.y1);
      }
      ctx.restore();
    }

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = phase === 'confirmed_violation' ? 3 : 2;
    ctx.strokeRect(personBBox.x1, personBBox.y1, w, h);
    ctx.restore();

    // Foot point marker
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(footPoint.x, footPoint.y, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    const missingText =
      missingItems.length > 0
        ? ` | Sem: ${missingItems.map((m) => PPE_LABELS_PT[m]).join(', ')}`
        : '';
    const label = `#${worker.trackId} ${PHASE_LABELS_PT[phase]}${missingText}`;
    drawRoundedLabel(
      ctx,
      label,
      personBBox.x1,
      personBBox.y1 - 22,
      color,
      '#0f172a',
    );

    if (phase === 'pending_violation' && options.confirmDurationMs > 0) {
      const barW = Math.max(80, Math.min(180, w));
      const barH = 14;
      const barX = personBBox.x1;
      const barY = Math.min(height - barH - 4, personBBox.y2 + 6);

      ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
      ctx.fillRect(barX, barY, barW, barH);
      ctx.fillStyle = '#f59e0b';
      ctx.fillRect(
        barX + 1,
        barY + 1,
        Math.max(0, (barW - 2) * Math.min(1, confirmationProgress)),
        barH - 2,
      );
      ctx.fillStyle = '#ffffff';
      ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
      ctx.fillText(
        `${(nonCompliantAccumMs / 1000).toFixed(1)}s / ${(options.confirmDurationMs / 1000).toFixed(1)}s`,
        barX + 6,
        barY + 10.5,
      );
    }
  }
}

export interface CaptureInspectionSnapshotOptions {
  source: HTMLVideoElement | HTMLCanvasElement | HTMLImageElement;
  workers: readonly WorkerComplianceState[];
  detections: readonly Detection[];
  riskZone: RiskZone | null;
  confirmDurationMs: number;
  anonymizeFaces: boolean;
  drawOverlayOnSnapshot: boolean;
}

export interface CapturedInspectionSnapshot {
  dataUrl: string;
  width: number;
  height: number;
  anonymizationDurationMs: number | null;
  anonymizedRegionsCount: number;
}

/**
 * Captures a PNG inspection snapshot at native resolution, optionally applying
 * on-device LGPD facial pixelation BEFORE drawing compliance overlays (`RQ4`).
 */
export function captureInspectionSnapshot(
  options: CaptureInspectionSnapshotOptions,
): CapturedInspectionSnapshot {
  const { source } = options;
  let width = 0;
  let height = 0;

  if (source instanceof HTMLVideoElement) {
    width = source.videoWidth;
    height = source.videoHeight;
  } else if (source instanceof HTMLImageElement) {
    width = source.naturalWidth;
    height = source.naturalHeight;
  } else {
    width = source.width;
    height = source.height;
  }

  if (width <= 0 || height <= 0) {
    throw new Error('Fonte visual sem dimensões válidas para captura.');
  }

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;

  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Contexto 2D indisponível para gerar snapshot.');
  }

  ctx.drawImage(source, 0, 0, width, height);

  let anonymizationDurationMs: number | null = null;
  let anonymizedRegionsCount = 0;

  if (options.anonymizeFaces && options.workers.length > 0) {
    const imgData = ctx.getImageData(0, 0, width, height);
    const anonResult = anonymizeWorkersInImageData(
      imgData.data,
      width,
      height,
      options.workers.map((w) => w.observation.personBBox),
    );
    ctx.putImageData(imgData, 0, 0);
    anonymizationDurationMs = anonResult.durationMs;
    anonymizedRegionsCount = anonResult.regionsCount;
  }

  if (options.drawOverlayOnSnapshot) {
    drawComplianceOverlay(ctx, {
      width,
      height,
      workers: options.workers,
      detections: options.detections,
      riskZone: options.riskZone,
      confirmDurationMs: options.confirmDurationMs,
      showRawDetections: true,
    });
  }

  return {
    dataUrl: canvas.toDataURL('image/png'),
    width,
    height,
    anonymizationDurationMs,
    anonymizedRegionsCount,
  };
}
