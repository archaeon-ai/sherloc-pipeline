import { describe, expect, it, vi, beforeEach } from 'vitest';
import { fireEvent, render, waitFor } from '@testing-library/svelte';
import type { FitResponse, HydrationBatchCheck } from '../lib/types';

const { postFit } = vi.hoisted(() => ({ postFit: vi.fn() }));
vi.mock('../lib/api', async (orig) => ({ ...(await orig<typeof import('../lib/api')>()), postFit }));

import RamanFitStep from './RamanFitStep.svelte';

const CHECK: HydrationBatchCheck = {
  outcome: 'not_assessed',
  summary: 'The batch would not assess hydration at this point.',
  rising_baseline: { status: 'flagged', rise_rel: 1.4, rise_noise: 8, b_lowA: 1, rr_cut: 0.923, rise_noise_min: 2, note: '' },
  prefit_snr: { name: 'pre-fit signal-to-noise', value: 9, threshold: 2, comparison: '>=', passes: true, note: '' },
  r2: { name: 'fit R²', value: 0.8, threshold: 0.25, comparison: '>=', passes: true, note: '' },
  r2_storage_floor: { name: 'fit R² storage floor', value: 0.8, threshold: 0, comparison: '>', passes: true, note: '' },
  bands: [{ center_cm1: 3400, kept: false, reasons: [] }],
  setting_differences: [],
  input_note: 'The rules read the row the Workbench fitted.',
  store_note: 'The store does not record whether the batch assessed hydration at a point.',
};

function response(check: HydrationBatchCheck | null): FitResponse {
  const n = 4;
  return {
    schema_version: '1.0.0', peaks: [], n_peaks: 1, r_squared: 0.8, model_selection_method: 'aicc',
    residual: Array(n).fill(0), baseline: Array(n).fill(0), corrected: Array(n).fill(1), wavenumber: [2800, 3000, 3200, 3400],
    provenance: { params_used: {}, calibration_version: null, config_hash: null, wavenumber_unit: 'cm-1', intensity_unit: null } as never,
    hydration_batch_check: check,
  };
}

describe('RamanFitStep hydration batch rules', () => {
  beforeEach(() => postFit.mockReset());

  it('sends the row before the baseline step and shows what the batch would do, keeping the fit', async () => {
    postFit.mockResolvedValue(response(CHECK));
    const unbaselined = [5, 6, 7, 8];
    const { getByText, getByTestId, component } = render(RamanFitStep, {
      props: { wavenumber: [2800, 3000, 3200, 3400], intensity: [1, 1, 1, 1], unbaselinedIntensity: unbaselined,
               initialDomain: 'hydration', collapsed: false },
    });
    const applied = vi.fn();
    component.$on('apply', applied);
    await fireEvent.click(getByText('Fit Spectrum'));
    await waitFor(() => expect(getByTestId('hydration-batch-check')).toBeTruthy());
    const body = postFit.mock.calls[0][0];
    expect(body.unbaselined_intensity).toBe(unbaselined);
    expect(body.params.fitting.domain).toBe('hydration');
    const text = getByTestId('hydration-batch-check').textContent!;
    expect(text).toContain('would not assess hydration');
    expect(text).toContain('Rising baseline: flagged');
    expect(text).toContain('fit R² storage floor: 0.800 (must exceed 0): passes');
    expect(text).toContain('does not record whether the batch assessed');
    expect(applied).toHaveBeenCalledTimes(1);  // warn and mark: the fit is still applied
  });

  it('does not send the row for other domains and shows no box', async () => {
    postFit.mockResolvedValue(response(null));
    const { getByText, queryByTestId } = render(RamanFitStep, {
      props: { wavenumber: [700, 800, 900, 1000], intensity: [1, 1, 1, 1], unbaselinedIntensity: [5, 6, 7, 8], collapsed: false },
    });
    await fireEvent.click(getByText('Fit Spectrum'));
    await waitFor(() => expect(postFit).toHaveBeenCalled());
    expect(postFit.mock.calls[0][0].unbaselined_intensity).toBeUndefined();
    expect(queryByTestId('hydration-batch-check')).toBeNull();
  });
});
