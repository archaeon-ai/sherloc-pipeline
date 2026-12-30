import { referenceKey } from './compareReferences';
import type { AxisOptions, ComparisonRow, DisplayMode, Pattern, RowResult, RowStyle } from './compareTypes';

export const palette = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#000000'];
export const strokes = ['solid', 'longdash', 'dashdot', 'dot'] as const;
export const lineNames = { solid: 'Solid', longdash: 'Long dash', dot: 'Dot', dashdot: 'Dash-dot' };

export function stroke(slot: number, mode: DisplayMode = 'stack') {
  const shift = mode === 'overlay' ? slot % palette.length : 0;
  return strokes[(Math.floor(slot / palette.length) + shift) % strokes.length];
}

export function dashPattern(line: Pattern) {
  return { solid: 'none', longdash: '9,3', dashdot: '7.5,3,1.5,3', dot: '1.5,2.25' }[line];
}

export function lineSample(slot: number, mode: DisplayMode = 'stack') {
  return dashPattern(stroke(slot,mode));
}

export function colorOf(row: ComparisonRow) {
  return row.style?.color?.toUpperCase() ?? palette[(row.paletteSlot ?? 0) % palette.length];
}

export function styleOf(row: ComparisonRow, mode: DisplayMode) {
  const line = row.style?.line ?? stroke(row.paletteSlot ?? 0,mode);
  const width = row.style?.width_pt ?? row.result.defaults?.figure?.trace_width_pt;
  // The screen uses two CSS pixels per point, independent of the physical export size.
  return { line, color:colorOf(row), dash:dashPattern(line), width:width ? 2 * width : 1.5 };
}

export function rowLabels(rows: ComparisonRow[]) {
  // An automatic name takes its library trace, if only one row shows it, or the slot number
  // when its label is repeated or a typed name already uses it. Format refuses to type the
  // name another row has.
  const automatic = rows.map((r,i) => r.result.label || String(i+1));
  const typed = rows.map(r => r.style?.name?.trim());
  const traces = rows.map(r => r.result.reference && referenceKey(r.result.reference));
  return automatic.map((label,i) => {
    const repeated = automatic.indexOf(label) !== automatic.lastIndexOf(label);
    const trace = traces[i];
    const suffix = trace && traces.indexOf(trace) === traces.lastIndexOf(trace) ? trace : rows[i].paletteSlot + 1;
    const settled = repeated || typed.includes(label) ? label + ' · ' + suffix : label;
    return typed[i] || settled;
  });
}

export function contrastAgainstWhite(color: string) {
  const [r,g,b] = [1,3,5].map(i => {
    const channel = parseInt(color.slice(i,i+2),16) / 255;
    return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  });
  return 1.05 / (0.2126*r + 0.7152*g + 0.0722*b + 0.05);
}

export function checkStrokes(rows: ComparisonRow[], mode: DisplayMode, labels: string[]) {
  const warnings: string[] = [];
  const seen = new Set<string>();
  for (const [i,row] of rows.entries()) {
    const {color,line} = styleOf(row,mode);
    if (contrastAgainstWhite(color) < 3) warnings.push(labels[i] + ' · Low contrast against white');
    const key = color+line;
    if (seen.has(key)) warnings.push(labels[i] + ' · Repeated color and line pattern');
    seen.add(key);
  }
  if (mode === 'overlay' && rows.length > 20) warnings.push('More than 20 spectra. Consider Stack.');
  return warnings;
}

export const validText = (value?: string, limit = 160) => value == null ||
  (value.trim().length > 0 && value.length <= limit && !/[\p{Cc}\p{Cf}\p{Cs}]/u.test(value));

export function validStyle(style?: RowStyle) {
  if (!style) return true;
  // A kept generated name can be longer than what Format lets a user type.
  return validText(style.name,512) && (!style.color || /^#[a-f0-9]{6}$/i.test(style.color))
    && (style.width_pt == null || (style.width_pt >= 0.3 && style.width_pt <= 3));
}

export function validAxis(axis: AxisOptions, low: number, high: number) {
  if (!validText(axis.title) || !(low < high) || !Number.isFinite(high-low)) return false;
  const step = axis.interval;
  return step == null || (Number.isFinite(step) && step > 0 && (high-low) / step <= 501);
}

export function formatTicks(low: number, high: number, step: number) {
  if (!(step > 0) || !Number.isFinite(step) || (high-low) / step > 501) return undefined;
  const first = Math.ceil(low / step - 1e-10);
  const last = Math.floor(high / step + 1e-10);
  if (last-first > 500 || !Number.isSafeInteger(first) || !Number.isSafeInteger(last)) return undefined;
  const [fraction, exp] = String(step).split('e');
  const digits = Math.max(0, (fraction.split('.')[1]?.length ?? 0) - Number(exp ?? 0));
  const tickvals = Array.from({length:Math.max(0,last-first+1)},(_,i) => (i+first)*step);
  const ticktext = tickvals.map(v => digits > 9 || Math.abs(v)>=1e10
    ? Number(v.toPrecision(12)).toExponential().toUpperCase() : v.toFixed(digits));
  return { tickmode:'array' as const, tickvals, ticktext };
}

export function unitLabel(result: RowResult) {
  if (result.y_unit === 'other') return result.provenance.intensity_unit || 'other';
  return result.y_unit === 'au' ? 'a.u.' : result.y_unit;
}
