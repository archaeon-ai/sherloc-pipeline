import { describe, expect, it } from 'vitest';
import { bandLine, gateLine, risingBaselineLine, storedBandLine, storedBandsCurve } from './batchCheck';
import type { StoredBand } from './types';

function band(overrides: Partial<StoredBand> = {}): StoredBand {
  return {
    fit_modality: 'hydration', center_cm1: 3400, amplitude: 10, fwhm_cm1: 200, area: null, snr: 2.5,
    fit_quality: 0.6, mineral_assignment: 'OH_str', kept_by: 'aicc', aicc_gain: 3.2, step_p: 0.04,
    fwhm_at_cap: true, cr_mask_review: false, shown: false, ...overrides,
  };
}

describe('batch rules lines', () => {
  it('says the batch does not assess a flagged point', () => {
    const line = risingBaselineLine({ status: 'flagged', rise_rel: 1.5, rise_noise: 9.2, b_lowA: 1, rr_cut: 0.923, rise_noise_min: 2, note: '' });
    expect(line).toContain('flagged, relative rise 1.500 (limit 0.923), rise 9.2 noise units (limit 2)');
    expect(line).toContain('does not assess hydration');
  });

  it('passes the reason through when the rule was not computed', () => {
    expect(risingBaselineLine({ status: 'not_computed', rise_rel: null, rise_noise: null, b_lowA: null, rr_cut: 0.923, rise_noise_min: 2, note: 'Why.' }))
      .toBe('Rising baseline: not computed. Why.');
  });

  it('formats gates and bands', () => {
    expect(gateLine({ name: 'fit R²', value: 0.2, threshold: 0.25, comparison: '>=', passes: false, note: '' }))
      .toBe('fit R²: 0.200 (minimum 0.25): fails');
    expect(gateLine({ name: 'fit R² storage floor', value: 0.25, threshold: 0.25, comparison: '>', passes: false, note: '' }))
      .toBe('fit R² storage floor: 0.250 (must exceed 0.25): fails');
    expect(gateLine({ name: 'pre-fit signal-to-noise', value: null, threshold: 2, comparison: '>=', passes: false, note: 'only 9 channel(s)' }))
      .toBe('pre-fit signal-to-noise: only 9 channel(s) (minimum 2): fails');
    expect(bandLine({ center_cm1: 2900, kept: false, reasons: ['center outside 3000-3900 cm-1'] }))
      .toBe('Band at 2900 cm⁻¹: not stored (center outside 3000-3900 cm-1)');
    expect(bandLine({ center_cm1: 3400, kept: true, reasons: [] })).toBe('Band at 3400 cm⁻¹: the batch would store it');
    expect(bandLine({ center_cm1: 3400, kept: false, reasons: [] })).toContain('a point-level rule above fails');
  });

  it('describes a stored band with its selection fields', () => {
    expect(storedBandLine(band())).toBe(
      'OH_str: 3400.0 cm⁻¹, FWHM 200.0, SNR 2.50, kept by AICc only, AICc gain 3.2, FWHM at the width cap, below the display threshold');
  });
});

describe('stored bands curve', () => {
  const x = Array.from({ length: 201 }, (_, i) => 2700 + i * 7);

  it('draws the bands plus the least-squares line, and nothing outside the range', () => {
    const gauss = (v: number) => 10 * Math.exp(-4 * Math.LN2 * ((v - 3400) / 200) ** 2);
    const y = x.map((v) => 50 + 0.01 * v + gauss(v));
    const curve = storedBandsCurve(x, y, [band()], [2800, 3900])!;
    x.forEach((v, i) => {
      if (v < 2800 || v > 3900) expect(curve[i]).toBeNull();
      else expect(curve[i]).toBeCloseTo(y[i], 6);
    });
  });

  it('returns null without drawable bands', () => {
    expect(storedBandsCurve(x, x, [], [2800, 3900])).toBeNull();
    expect(storedBandsCurve(x, x, [band({ fwhm_cm1: null })], [2800, 3900])).toBeNull();
  });
});
