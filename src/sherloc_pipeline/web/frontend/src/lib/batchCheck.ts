import type { BandBatchCheck, BatchGate, RisingBaselineCheck, StoredBand } from './types';

// Plain-text lines for the Workbench's "batch rules at this point" box and the
// stored-bands panel. Kept free of component state so they can be tested.

function num(v: number | null, digits: number): string {
  return v === null || !Number.isFinite(v) ? 'n/a' : v.toFixed(digits);
}

export function risingBaselineLine(rb: RisingBaselineCheck): string {
  if (rb.status === 'off' || rb.status === 'not_computed') return `Rising baseline: not computed. ${rb.note}`;
  const values = `relative rise ${num(rb.rise_rel, 3)} (limit ${rb.rr_cut}), rise ${num(rb.rise_noise, 1)} noise units (limit ${rb.rise_noise_min})`;
  return rb.status === 'flagged'
    ? `Rising baseline: flagged, ${values}. The batch does not assess hydration at this point.`
    : `Rising baseline: not flagged, ${values}.`;
}

export function gateLine(g: BatchGate): string {
  const limit = g.comparison === '>' ? `must exceed ${g.threshold}` : `minimum ${g.threshold}`;
  const value = g.value === null && g.note ? g.note : num(g.value, g.name.startsWith('fit R') ? 3 : 2);
  return `${g.name}: ${value} (${limit}): ${g.passes ? 'passes' : 'fails'}`;
}

export function bandLine(b: BandBatchCheck): string {
  const where = `Band at ${num(b.center_cm1, 0)} cm⁻¹`;
  if (b.kept) return `${where}: the batch would store it`;
  return b.reasons.length
    ? `${where}: not stored (${b.reasons.join('; ')})`
    : `${where}: not stored (a point-level rule above fails)`;
}

export function storedBandLine(b: StoredBand): string {
  const parts = [
    `${num(b.center_cm1, 1)} cm⁻¹`,
    `FWHM ${num(b.fwhm_cm1, 1)}`,
    `SNR ${num(b.snr, 2)}`,
  ];
  if (b.kept_by) parts.push(`kept by ${b.kept_by === 'both' ? 'AICc and F-test' : b.kept_by === 'aicc' ? 'AICc only' : b.kept_by}`);
  if (b.aicc_gain !== null) parts.push(`AICc gain ${num(b.aicc_gain, 1)}`);
  if (b.fwhm_at_cap) parts.push('FWHM at the width cap');
  if (b.cr_mask_review) parts.push('overlaps a cosmic-ray mask');
  if (!b.shown) parts.push('below the display threshold');
  return `${b.mineral_assignment ?? 'unassigned'}: ${parts.join(', ')}`;
}

// Where each domain's stored bands are drawn: the band sum plus a straight line
// fitted by least squares to (spectrum - bands) over this range. For hydration
// this is the batch's own model (its line is fitted jointly over the same
// range). Minerals and organics were fitted above an asPLS baseline, so their
// drawn position on the spectrum is approximate; centers and widths are exact.
export const STORED_BAND_RANGE: Record<string, [number, number]> = {
  minerals: [700, 1200],
  organics: [1250, 1850],
  hydration: [2800, 3900],
};

function gaussian(x: number, center: number, amplitude: number, fwhm: number): number {
  const u = (x - center) / fwhm;
  return amplitude * Math.exp(-4 * Math.LN2 * u * u);
}

// The stored bands of one domain drawn on the spectrum: null outside the range.
export function storedBandsCurve(
  wavenumber: number[],
  intensity: number[],
  bands: StoredBand[],
  range: [number, number],
): (number | null)[] | null {
  const drawable = bands.filter((b) => b.center_cm1 !== null && b.fwhm_cm1 !== null && b.fwhm_cm1 > 0);
  if (!drawable.length || wavenumber.length !== intensity.length) return null;
  const sum = wavenumber.map((x) =>
    drawable.reduce((acc, b) => acc + gaussian(x, b.center_cm1 as number, b.amplitude, b.fwhm_cm1 as number), 0));
  const idx = wavenumber.map((x, i) => (x >= range[0] && x <= range[1] ? i : -1)).filter((i) => i >= 0);
  if (idx.length < 2) return null;
  // Least-squares line through (x, intensity - sum) over the range.
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (const i of idx) {
    const x = wavenumber[i], y = intensity[i] - sum[i];
    sx += x; sy += y; sxx += x * x; sxy += x * y;
  }
  const n = idx.length;
  const den = n * sxx - sx * sx;
  const slope = den === 0 ? 0 : (n * sxy - sx * sy) / den;
  const icpt = (sy - slope * sx) / n;
  return wavenumber.map((x, i) => (x >= range[0] && x <= range[1] ? sum[i] + icpt + slope * x : null));
}
