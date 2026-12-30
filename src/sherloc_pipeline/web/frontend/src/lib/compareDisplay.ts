import type { Bounds, ComparisonRow } from './compareTypes';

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

export function stack(rows: ComparisonRow[], range?: Bounds) {
  const nm = rows[0].request.recipe.region === 'R123';
  const axes = rows.map(row => row.result.x);
  let low = range?.[0] ?? Math.max(nm ? 276 : 640, ...axes.map(x => Math.min(...x)));
  let high = range?.[1] ?? Math.min(nm ? 357 : 4200, ...axes.map(x => Math.max(...x)));
  const union = !range && (low >= high || axes.some(axis => !axis.some(x => low <= x && x <= high)));
  if (union) {
    low = Math.min(...axes.map(x => Math.min(...x)));
    high = Math.max(...axes.map(x => Math.max(...x)));
  }
  const spans = rows.flatMap(({ result: { x, y, fit_y } }, index) => {
    const visible = y.filter((_, i) => low <= x[i] && x[i] <= high);
    fit_y?.forEach((value, i) => {
      if (value != null && low <= x[i] && x[i] <= high) visible.push(value);
    });
    return visible.length ? [{ index, min: Math.min(...visible), max: Math.max(...visible) }] : [];
  });
  const offsets = rows.map(() => 0);
  const absent = rows.flatMap((_, i) => spans.some(s => s.index === i) ? [] : [i]);
  const span = Math.max(0, ...spans.map(s => s.max - s.min));
  const gap = 0.2 * (span || Math.max(0, ...spans.map(s => Math.abs(s.min))) || 1);
  for (let i = spans.length - 2; i >= 0; i--) {
    const next = spans[i + 1];
    offsets[spans[i].index] = offsets[next.index] + next.max - spans[i].min + gap;
  }
  const bottom = spans.at(-1)?.min ?? 0;
  const top = spans.length ? spans[0].max + offsets[spans[0].index] : 1;
  const pad = 0.05 * (top - bottom || 1);
  return { low, high, bottom: bottom - pad, top: top + pad, offsets, union, absent };
}

// Plotly interprets a subset of HTML in names and labels.
export function plotText(value: string) {
  return value.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}
