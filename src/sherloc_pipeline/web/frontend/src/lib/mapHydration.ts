import type { DisplayPoint, LayerValue, MapDomainResult, ScalarLayer, Transform } from './types/map';

// Keep the full band list for point inspection. Only the strongest identified
// band supplies a color, and a weak band retains the server's display status.
export function hydrationValue(result: MapDomainResult, classId: string | null): LayerValue {
  const best = result.peaks
    .filter(p => classId === null ? p.assignment !== 'unidentified' : p.assignment === classId)
    .sort((a, b) => b.snr - a.snr)[0];
  const status = !best && result.status === 'measured' ? 'missing' : result.status;
  return {
    value: best?.snr ?? null,
    status: status as LayerValue['status'],
    uncertainty: null,
    metadata: best ? { assignment: best.assignment, center_cm1: best.center_cm1 } : {},
    hydration: result,
  };
}

// An entire scan may lack a detection and still have gaps to show.
export function hasMapValues(layer: ScalarLayer): boolean {
  return layer.values.some(v => v.hydration || (v.status === 'measured' && v.value !== null));
}

export function unavailable(status: string): boolean {
  return status === 'not_assessed' || status === 'not_measured';
}

// Draw in screen coordinates so the cross remains legible on either image,
// at any zoom and with rings or Voronoi cells.
export function drawHydrationGaps(
  ctx: CanvasRenderingContext2D, layers: ScalarLayer[], points: DisplayPoint[], transform: Transform, opacity: number,
) {
  const layer = layers.find(l => l.domain === 'hydration');
  if (!layer) return;
  ctx.save();
  ctx.globalAlpha = opacity;
  ctx.lineCap = 'round';
  for (let i = 0; i < layer.values.length && i < points.length; i++) {
    if (!unavailable(layer.values[i].status)) continue;
    const x = transform.x + transform.scale * points[i].x;
    const y = transform.y + transform.scale * points[i].y;
    ctx.beginPath();
    ctx.moveTo(x - 5, y - 5);
    ctx.lineTo(x + 5, y + 5);
    ctx.moveTo(x + 5, y - 5);
    ctx.lineTo(x - 5, y + 5);
    ctx.strokeStyle = '#352306';
    ctx.lineWidth = 5;
    ctx.stroke();
    ctx.strokeStyle = '#ffbf36';
    ctx.lineWidth = 2.5;
    ctx.stroke();
  }
  ctx.restore();
}
