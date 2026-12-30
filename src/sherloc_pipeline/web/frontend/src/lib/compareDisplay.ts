import type { Bounds, ComparisonRow, DisplayMode, FigureOptions, Match, RowResult } from './compareTypes';
import { referenceWarnings } from './compareReferences';
import { checkStrokes, rowLabels, validAxis, validStyle } from './compareFormat';
export { palette, strokes, stroke, lineSample } from './compareFormat';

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

export function formatValue(n: number, digits = 6) {
  return String(Number(n.toPrecision(digits)));
}

export interface Measurement {
  left: number;
  right: number;
  peak: number;
  position: number;
  height: number;
}

type Signal = Pick<RowResult, 'x' | 'y'> & { axis: Pick<RowResult['axis'], 'break_before'> };

export function measure({ x, y, axis }: Signal, [lo, hi]: Bounds): Measurement | null {
  const indices = x.flatMap((v,i) => lo <= v && v <= hi ? [i] : []);
  if (indices.length < 3 || !(lo < hi)) return null;
  const left = indices[0], right = indices[indices.length - 1];
  const starts = [0, ...axis.break_before, x.length];
  if (indices.length !== right - left + 1 || !starts.slice(1).some((end,i) => {
    const start = starts[i];
    return start <= left && right < end && x[start] <= lo && hi <= x[end - 1];
  })) return null;
  if (indices.some(i => !Number.isFinite(y[i]) || (i !== left && x[i] <= x[i - 1]))) return null;
  const values = y.slice(left, right + 1);
  const highest = Math.max(...values);
  if (highest === y[left] || highest === y[right] || values.indexOf(highest) !== values.lastIndexOf(highest)) {
    return null;
  }
  let peak = left, height = 0, tied = false;
  for (let i = left + 1; i < right; i++) {
    const chord = y[left] + (y[right] - y[left]) * (x[i] - x[left]) / (x[right] - x[left]);
    const h = y[i] - chord;
    if (h > height) {
      peak = i;
      height = h;
      tied = false;
    } else if (h === height) tied = true;
  }
  if (tied || !Number.isFinite(height) || height <= 0 || y[peak-1] >= y[peak] || y[peak+1] >= y[peak]) return null;
  return { left, right, peak, position: x[peak], height };
}

export function measureAll(rows: ComparisonRow[], match: Match) {
  const measurements = rows.map(r => measure(r.result, match.interval));
  const anchor = measurements[rows.findIndex(r => r.request.row_id === match.anchor_id)];
  if (rows.length < 2 || !anchor || measurements.some(m => !m)) {
    return { measurements, scales: null };
  }
  const scales = measurements.map(m => anchor.height / m!.height);
  if (scales.some(s => s <= 0 || !Number.isFinite(s))) return { measurements, scales: null };
  return { measurements, scales };
}

// Do not infer a point in a gap. Equal distances choose the earlier native
// index, and the readout retains every index at the chosen coordinate.
export function nearest({ x, axis }: Signal, query: number) {
  const starts = [0, ...axis.break_before, x.length];
  let best = Infinity;
  let position: number | undefined;
  for (let k = 1; k < starts.length; k++) {
    const start = starts[k - 1], end = starts[k];
    let low = Infinity, high = -Infinity;
    for (let i = start; i < end; i++) {
      low = Math.min(low, x[i]);
      high = Math.max(high, x[i]);
    }
    if (query < low || query > high) continue;
    for (let i = start; i < end; i++) {
      const distance = Math.abs(query - x[i]);
      if (distance < best) {
        best = distance;
        position = x[i];
      }
    }
  }
  return x.flatMap((v,i) => v === position ? [i] : []);
}

function extent(values: number[]) {
  let min = Infinity, max = -Infinity;
  for (const v of values) {
    min = Math.min(min, v);
    max = Math.max(max, v);
  }
  return { min, max };
}

// The stretches that at least one segment covers, in order and apart from each other.
function union(segments: number[][]) {
  const merged: number[][] = [];
  for (const [a,b] of [...segments].sort((p,q) => p[0] - q[0])) {
    const last = merged[merged.length - 1];
    if (last && a <= last[1]) last[1] = Math.max(last[1], b);
    else merged.push([a,b]);
  }
  return merged;
}

// Whether some stretch of the range lies within a continuous segment of every row.
function commonCoverage(rows: ComparisonRow[], low: number, high: number) {
  let shared = [[low, high]];
  for (const { result: { x, axis } } of rows) {
    const starts = [0, ...axis.break_before, x.length];
    const segments = union(starts.slice(1).map((end,k) => {
      const { min, max } = extent(x.slice(starts[k], end));
      return [min,max];
    }));
    shared = shared.flatMap(([a,b]) => segments.map(([c,d]) => [Math.max(a,c), Math.min(b,d)]))
      .filter(([a,b]) => a < b);
  }
  return rows.length < 2 || shared.length > 0;
}

export type Geometry = ReturnType<typeof stack>;

export function stack(rows: ComparisonRow[], range?: Bounds, mode: DisplayMode = 'stack', match?: Match, options: FigureOptions = {}) {
  const nm = rows[0]?.request.recipe.region === 'R123';
  const axes = rows.map(row => extent(row.result.x));
  let low = range?.[0] ?? Math.max(nm ? 276 : 640, ...axes.map(a => a.min));
  let high = range?.[1] ?? Math.min(nm ? 357 : 4200, ...axes.map(a => a.max));
  if (!range && (low >= high || rows.some(r => !r.result.x.some(x => low <= x && x <= high)))) {
    low = Math.min(...axes.map(a => a.min));
    high = Math.max(...axes.map(a => a.max));
  }
  const horizontal = options.x_axis ?? {};
  const vertical = options.y_axis ?? {};
  low = horizontal.minimum ?? low;
  high = horizontal.maximum ?? high;
  const common = commonCoverage(rows, low, high);
  const labels = rowLabels(rows);
  const warnings = [...checkStrokes(rows, mode, labels),...referenceWarnings(rows.map(r => r.result))];
  const measured = match && measureAll(rows, match);
  const scales = measured?.scales ?? rows.map(r => r.displayScale ?? 1);
  let valid = (!match || !!measured?.scales) && low < high && Number.isFinite(high - low);
  const spans = rows.flatMap(({ result: { x, y, fit_y } }, index) => {
    const values: number[] = [];
    for (let i = 0; i < x.length; i++) {
      if (low <= x[i] && x[i] <= high) {
        values.push(y[i] * scales[index]);
        const model = fit_y?.[i];
        if (model != null) values.push(model * scales[index]);
      }
    }
    return values.length ? [{ index, ...extent(values) }] : [];
  });
  const automatic = rows.map(() => 0);
  const absent = rows.flatMap((_, i) => spans.some(s => s.index === i) ? [] : [i]);
  const span = Math.max(0, ...spans.map(s => s.max - s.min));
  const gap = 0.2 * (span || Math.max(0, ...spans.map(s => Math.abs(s.min))) || 1);
  for (let i = spans.length - 2; i >= 0; i--) {
    const next = spans[i + 1];
    automatic[spans[i].index] = automatic[next.index] + next.max - spans[i].min + gap;
  }
  const offsets = rows.map((r, i) => {
    const adjusted = automatic[i] + (r.adjustment ?? 0);
    const scaled = (v: number | null) => v == null || Number.isFinite(v * scales[i] + adjusted);
    if (scales[i] <= 0 || !Number.isFinite(scales[i]) || !r.result.y.every(scaled)
      || (r.result.fit_y && !r.result.fit_y.every(scaled))) valid = false;
    return mode === 'overlay' ? 0 : adjusted;
  });
  const bounds = spans.map(({ index, min, max }) => ({ min: min + offsets[index], max: max + offsets[index] }));
  const overlap = mode === 'stack' && bounds.some((b,i) => i > 0 && bounds[i - 1].min <= b.max);
  const min = spans.length ? Math.min(...bounds.map(b => b.min)) : 0;
  const max = spans.length ? Math.max(...bounds.map(b => b.max)) : 1;
  const pad = 0.05 * (max - min || 1);
  const bottom = vertical.minimum ?? min - pad;
  const top = vertical.maximum ?? max + pad;
  if (!validAxis(horizontal,low,high) || !validAxis(vertical,bottom,top)
    || !rows.every(r => validStyle(r.style)) || new Set(labels).size !== labels.length
    || (nm && options.reverse_x)) valid = false;
  const cropped = bounds.some(b => b.min < bottom || b.max > top);
  const hidden = bounds.some(b => b.max < bottom || b.min > top);
  if (cropped) warnings.push('Intensity cropped');
  if (overlap) warnings.push('Stacked spectra overlap or cross in the current range.');
  if ((overlap || mode === 'overlay') && rows.filter(r => r.result.fit_y).length > 1) {
    warnings.push('Overlapping fits may be difficult to distinguish.');
  }
  const relative = !!match || rows.some(r => r.displayScale != null);
  const unit = rows[0]?.result.y_unit;
  const comparable = (unit === 'counts' || unit === 'au') && rows.every(r =>
    r.result.y_unit === unit && !!r.result.reference === !!rows[0].result.reference);
  const yUnit = comparable ? (unit === 'au' ? 'a.u.' : unit) : 'source units';
  const xTitle = horizontal.title ?? (nm ? 'Wavelength' : 'Raman shift');
  const xSuffix = nm ? ' (nm)' : ' (cm⁻¹)';
  const yTitle = vertical.title ?? (relative ? 'Relative intensity' : 'Intensity');
  const ySuffix = relative ? (mode === 'stack' ? ' (offset)' : '')
    : ' (' + yUnit + (mode === 'stack' ? ', offset)' : ')');
  const label = vertical.visible === false ? '' : yTitle + ySuffix;
  const xLabel = horizontal.visible === false ? '' : xTitle + xSuffix;
  return {
    low, high, bottom, top, automatic, offsets, scales, gap, overlap, common, absent,
    mode, label, xLabel, relative, xTitle, yTitle, xSuffix, ySuffix, labels, options, warnings, cropped, hidden, comparable, valid, measurements: measured?.measurements, match,
  };
}

// Plotly interprets a subset of HTML in names and labels.
export function plotText(value: string) {
  return value.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}
