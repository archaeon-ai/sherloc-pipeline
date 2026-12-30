import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/svelte';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { tick } from 'svelte';
import * as api from '../lib/api';
import type { FitResponse, ProcessingSnapshot } from '../lib/types';
import ProcessingChain from './ProcessingChain.svelte';
import DespikeStep from './DespikeStep.svelte';
import RamanFitStep from './RamanFitStep.svelte';

const wavenumber = [700, 900, 1100, 1200];
const wavelength = [277, 299, 310, 338];
const raw = [10, 12, 8, 6];
const subtracted = [9, 10, 5, 2];
const corrected = [8, 9, 4, 1];
const profiles = [
  ['minerals', [700,1200], [22,90], 3, 5],
  ['organics', [1250,1850], [40,200], 2, 2],
  ['hydration', [2800,3900], [50,300], 2, 2],
  ['fluorescence', [276,357], [7,35], 10, 4],
] as const;

function reply(hydration = false): FitResponse {
  return {
    schema_version: '1.0.0', peaks: [], n_peaks: 0, model_selection_method: 'aicc',
    r_squared: hydration ? null : 0.8,
    corrected: hydration ? [6,7,2,-1] : corrected, baseline: Array(4).fill(hydration ? 2 : 0),
    residual: [5,3,2,-1], wavenumber, provenance: { params_used: {} } as FitResponse['provenance'],
  };
}

beforeEach(() => {
  vi.spyOn(api, 'postFit').mockResolvedValue(reply());
  vi.spyOn(api, 'postBackground').mockImplementation(async body => ({
    schema_version: '1.0.0', subtracted, background_scaled: [1,2,3,4],
    scale_used: 1 / 3, bg_type: body.bg_type,
  }));
  vi.spyOn(api, 'postBaseline').mockImplementation(async body => ({
    schema_version: '1.0.0', corrected, baseline: [1,1,1,1], raw: body.intensity,
    wavenumber: body.wavenumber, params_used: body.params!,
  }));
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

it.each(profiles)('posts the exact %s settings and routes only the applicable pre-baseline row',
  async (domain, range, widths, snr, count) => {
    const { component, container } = render(RamanFitStep, {
      props: { wavenumber, wavelength, intensity: corrected, unbaselinedIntensity: subtracted, collapsed: false },
    });
    const apply = vi.fn();
    component.$on('apply', apply);
    await fireEvent.change(container.querySelector('#rf-domain')!, { target: { value: domain } });
    await fireEvent.click(screen.getByText('Fit Spectrum'));
    await waitFor(() => expect(apply).toHaveBeenCalledOnce());
    const request = vi.mocked(api.postFit).mock.calls[0][0];
    expect(JSON.parse(JSON.stringify(request))).toEqual({
      wavenumber: domain === 'fluorescence' ? wavelength : wavenumber, intensity: corrected,
      ...(domain === 'hydration' ? { unbaselined_intensity: subtracted } : {}),
      params: { fitting: {
        domain, wavenumber_range: range, max_peaks: count, min_snr: snr,
        fwhm_bounds: widths, model_selection: 'aicc',
      } },
    });
    expect(request.params?.baseline).toBeUndefined();
    expect(apply.mock.calls[0][0].detail.fitCurve).toEqual([3,6,2,2]);
  },
);

it('applies the live despike to the given unmodified starting intensity exactly once', async () => {
  const params = { window_size: 7, zscore_threshold: 6, max_iterations: 1, sulfate_guard: true };
  const request = vi.spyOn(api, 'postDespike').mockResolvedValue({
    schema_version: '1', despiked: subtracted, params_used: params,
    spike_mask: [true,false,false,false], n_spikes: 1,
  });
  const { component } = render(DespikeStep, { props: { wavenumber, intensity: raw, method: 'modz' } });
  const apply = vi.fn();
  component.$on('apply', apply);
  component.runModz();
  await waitFor(() => expect(apply).toHaveBeenCalledOnce());
  expect(request).toHaveBeenCalledOnce();
  expect(request).toHaveBeenCalledWith({ wavenumber, intensity: raw, params });
  expect(apply.mock.calls[0][0].detail).toMatchObject({
    despiked: subtracted, spikeMask: [true,false,false,false], nSpikes: 1, params,
  });
});

it.each(['as','fs'])('routes %s through one baseline then adds the hydration line exactly once', async bg => {
  vi.mocked(api.postFit).mockResolvedValue(reply(true));
  const { component, container } = render(ProcessingChain, {
    props: { wavenumber, intensity: raw, scanPpp: 300, initialDomain: 'hydration' },
  });
  const snapshots: ProcessingSnapshot[] = [];
  component.$on('stateUpdate', event => snapshots.push(event.detail));
  const headers = container.querySelectorAll('.step-header');
  await fireEvent.click(headers[1]);
  await fireEvent.click(container.querySelector('input[value="' + bg + '"]')!);
  await waitFor(() => expect(snapshots.at(-1)?.stage).toBe('bg_subtracted'));
  expect(api.postBackground).toHaveBeenCalledWith({
    wavenumber, intensity: raw, bg_type: bg, scale: 'auto', scan_ppp: 300,
  });
  await fireEvent.click(headers[2].querySelector('input[type="checkbox"]')!);
  await waitFor(() => expect(snapshots.at(-1)?.stage).toBe('baseline_corrected'));
  expect(api.postBaseline).toHaveBeenCalledWith({
    wavenumber, intensity: subtracted, params: { method: 'aspls', lam: 1e6, max_iter: 10 },
  });
  await fireEvent.click(headers[3]);
  await fireEvent.click(screen.getByText('Fit Spectrum'));
  await waitFor(() => expect(snapshots.at(-1)?.stage).toBe('raman_fitted'));
  expect(api.postBaseline).toHaveBeenCalledOnce();
  expect(api.postFit).toHaveBeenCalledOnce();
  const request = vi.mocked(api.postFit).mock.calls[0][0];
  expect(request.intensity).toEqual(corrected);
  expect(request.unbaselined_intensity).toEqual(subtracted);
  expect(request.params?.baseline).toBeUndefined();
  const fit = snapshots.at(-1)!;
  expect(fit.raman.intensity).toEqual(corrected);
  expect(fit.artifacts).toMatchObject({
    fitCurve: [3,6,2,2], baseline: [2,2,2,2], residual: [5,3,2,-1],
    fitRangeUnit: 'cm-1', fitRange: [2800,3900], rSquared: null,
  });
  expect(fit.processingChain?.map(step => step.step)).toEqual(['bg_subtract','baseline','raman_fit']);
});

it('a flagged hydration check suppresses the fit even with returned arrays', async () => {
  const fit = reply(true);
  fit.hydration_batch_check = { rising_baseline: { status: 'flagged' } } as FitResponse['hydration_batch_check'];
  vi.mocked(api.postFit).mockResolvedValue(fit);
  const { component } = render(RamanFitStep, {
    props: { wavenumber, intensity: raw, collapsed: false, initialDomain: 'hydration' },
  });
  const apply = vi.fn();
  component.$on('apply', apply);
  await fireEvent.click(screen.getByText('Fit Spectrum'));
  await tick();
  expect(await screen.findByTestId('hydration-refused')).toBeVisible();
  expect(apply).not.toHaveBeenCalled();
  expect(screen.queryByTestId('hydration-batch-check')).toBeNull();
});
