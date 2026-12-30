import type { ComparisonRow } from './compareTypes';

export const palette = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#000000'];
export const strokes = ['solid', 'longdash', 'dashdot', 'dot'] as const;

export function stroke(slot: number) {
  return strokes[Math.floor(slot / palette.length) % strokes.length];
}

export function lineSample(slot: number) {
  return { solid: 'none', longdash: '9,3', dashdot: '7.5,3,1.5,3', dot: '1.5,2.25' }[stroke(slot)];
}

export function median(values: number[]) {
  const ordered = [...values].sort((a,b) => a-b);
  const i = Math.floor(ordered.length / 2);
  return ordered.length % 2 ? ordered[i] : (ordered[i-1] + ordered[i]) / 2;
}

export function tickInterval(span: number) {
  const raw = span / 6;
  const power = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map(n => n * power).find(step => step >= raw);
}

export function stack(rows: ComparisonRow[]) {
  const axes = rows.map(row => row.result.x);
  let low = Math.max(640, ...axes.map(x => Math.min(...x)));
  let high = Math.min(4200, ...axes.map(x => Math.max(...x)));
  const union = low >= high || axes.some(axis => !axis.some(x => low <= x && x <= high));
  if (union) {
    low = Math.min(...axes.map(x => Math.min(...x)));
    high = Math.max(...axes.map(x => Math.max(...x)));
  }
  const spans = rows.map(({ result: { x, y } }) => {
    const visible = y.filter((_, i) => low <= x[i] && x[i] <= high);
    return { min: Math.min(...visible), max: Math.max(...visible) };
  });
  const span = Math.max(...spans.map(s => s.max - s.min));
  const gap = 0.2 * (span || Math.max(...spans.map(s => Math.abs(s.min))) || 1);
  const offsets = rows.map(() => 0);
  for (let i = rows.length - 2; i >= 0; i--) {
    offsets[i] = offsets[i + 1] + spans[i + 1].max - spans[i].min + gap;
  }
  const bottom = spans[spans.length - 1].min;
  const top = spans[0].max + offsets[0];
  const pad = 0.05 * (top - bottom || 1);
  return { low, high, bottom: bottom - pad, top: top + pad, offsets, union };
}

// Plotly interprets a subset of HTML in names and labels.
export function plotText(value: string) {
  return value.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}
