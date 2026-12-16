import { fireEvent, render, screen } from '@testing-library/svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import * as api from '../lib/api';
import FittingWorkspace from './FittingWorkspace.svelte';

describe('Fitting workspace model selection', () => {
  beforeEach(() => {
    vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(new Response(JSON.stringify({ scan: { target: 'Sample' } })))
      .mockResolvedValueOnce(new Response(JSON.stringify({
        wavenumber: [800, 900, 1000], intensity: [10, 15, 11],
      })));
    render(FittingWorkspace, { props: { scanId: 'sample' } });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('starts on AICc and offers both methods', async () => {
    const select = await screen.findByRole<HTMLSelectElement>('combobox', { name: 'Model Selection' });
    expect(Array.from(select.options, option => [option.value, option.label])).toEqual([
      ['f-test', 'F-test'],
      ['aicc', 'AICc'],
    ]);
    expect(select).toHaveValue('aicc');
  });

  it.each(['aicc', 'f-test'])('sends %s in the mineral fit request', async method => {
    const postFit = vi.spyOn(api, 'postFit').mockReturnValue(new Promise(() => {}));
    const fitButton = await screen.findByRole('button', { name: 'Fit Spectrum' });
    if (method === 'f-test') {
      await fireEvent.change(screen.getByRole('combobox', { name: 'Model Selection' }), {
        target: { value: method },
      });
    }
    await fireEvent.click(fitButton);
    expect(postFit.mock.calls[0]?.[0].params?.fitting).toMatchObject({
      domain: 'minerals', model_selection: method,
    });
  });
});

describe('Fitting workspace fit R²', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it.each([[0.8, true], [null, false]])('shows the Peak Results R² only when there is one (r_squared=%s)', async (r2, shown) => {
    vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(new Response(JSON.stringify({ scan: { target: 'Sample' } })))
      .mockResolvedValueOnce(new Response(JSON.stringify({ wavenumber: [800, 900, 1000], intensity: [10, 15, 11] })));
    vi.spyOn(api, 'postFit').mockResolvedValue({
      schema_version: '1', peaks: [], n_peaks: 0, r_squared: r2, model_selection_method: 'aicc',
      residual: [0, 0, 0], baseline: [0, 0, 0], corrected: [10, 15, 11], wavenumber: [800, 900, 1000],
      provenance: { params_used: {}, config_hash: null, calibration_version: null, wavenumber_unit: 'cm-1', intensity_unit: null },
    } as never);
    render(FittingWorkspace, { props: { scanId: 'sample' } });
    await fireEvent.click(await screen.findByRole('button', { name: 'Fit Spectrum' }));
    await screen.findByText('Peak Results');
    const text = document.body.textContent!.replace(/\s+/g, ' ');
    if (shown) expect(text).toContain('R² = 0.8000 | aicc');
    else expect(text).not.toContain('R² =');
  });
});
