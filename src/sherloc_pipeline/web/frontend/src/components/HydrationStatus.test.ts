import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/svelte';
import { afterEach, expect, it, vi } from 'vitest';
import { tick } from 'svelte';
import * as api from '../lib/api';
import type { FitResponse, HydrationBatchCheck } from '../lib/types';
import HydrationStatus from './HydrationStatus.svelte';
import RamanFitStep from './RamanFitStep.svelte';

const gate = { name: 'gate', value: 4, threshold: 3, comparison: '>=' as const, passes: true, note: '' };
const axis = [3200, 3210, 3220, 3230, 3240];
const props = { wavenumber: axis, intensity: [4, 5, 8, 5, 4], initialDomain: 'hydration', collapsed: false };

function check(): HydrationBatchCheck {
  return {
    outcome: 'stored', screening_note: 'Screened.', summary: 'Point decision',
    rising_baseline: { status: 'off', note: 'Off', rise_noise_min: 2, rr_cut: 1, b_lowA: null, rise_noise: null, rise_rel: null },
    prefit_snr: { ...gate, name: 'pre-fit' }, r2: { ...gate, name: 'fit R²' },
    r2_storage_floor: { ...gate, name: 'floor', comparison: '>' },
    input_note: 'Posted spectrum.', store_note: '', setting_differences: ['Different widths'],
    bands: [
      { center_cm1: 3220.08, kept: true, reasons: [], fitted_channels: gate, height_over_error: gate },
      { center_cm1: 3240, kept: false, reasons: ['Low height'], fitted_channels: { ...gate, passes: false },
        height_over_error: { ...gate, passes: false, value: null } },
    ],
  };
}

function response(rising: boolean): FitResponse {
  const rules = check();
  if (rising) rules.rising_baseline.status = 'flagged';
  return {
    schema_version: '1.0.0', peaks: [], n_peaks: 0, model_selection_method: 'aicc',
    r_squared: null, corrected: axis, baseline: axis, residual: axis, wavenumber: axis,
    hydration_batch_check: rules, provenance: { params_used: {} } as FitResponse['provenance'],
  };
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

it('groups adjacent stored intervals and displays signed decisions with their thresholds', async () => {
  const { rerender } = render(HydrationStatus, { props: { check: null, stored: [], wavenumber: axis } });
  expect(screen.queryByRole('region')).toBeNull();
  await rerender({ check: null, stored: [0, 1, 2, 4], wavenumber: axis });
  expect(screen.getByText(/Stored result/)).toHaveTextContent('3200.0–3220.0, 3240.0 cm⁻¹');
  await rerender({ check: check(), stored: null, wavenumber: axis });
  expect(screen.queryByText(/Stored result/)).toBeNull();
  expect(screen.queryByText('Point decision')).toBeNull();
  expect(screen.getByText('3220.1 cm⁻¹')).toBeVisible();
  expect(screen.getByText('Would store')).not.toHaveClass('caution');
  expect(screen.getByText('Would reject')).toHaveClass('caution');
  expect(screen.getByText('Low height')).toBeVisible();
  expect(screen.getByText(/standard error unavailable/)).toHaveClass('caution');
  expect(screen.getByText(/standard error 4.00/)).not.toHaveClass('caution');
  expect(screen.getAllByText(/Fitted channels/)[0]).not.toHaveClass('caution');
  expect(screen.getAllByText(/Fitted channels/)[1]).toHaveClass('caution');
  await fireEvent.click(screen.getByText('Point rules and fit settings'));
  for (const name of [/Rising baseline/, /pre-fit/, /fit R²/, /floor/, /Different widths/, /Posted spectrum/]) {
    expect(screen.getByText(name)).toBeVisible();
  }
});

it.each(['r2', 'r2_storage_floor', 'prefit_snr'] as const)('reports failed %s even with apparent peaks', key => {
  const rules = check();
  rules[key].passes = false;
  render(HydrationStatus, { props: { check: rules, stored: [], wavenumber: axis } });
  expect(screen.getByText('Point decision')).toBeVisible();
});

it('reports an unmeasured fit window without any bands', () => {
  const rules = check();
  rules.bands = [];
  rules.outcome = 'not_measured';
  render(HydrationStatus, { props: { check: rules, stored: null, wavenumber: axis } });
  expect(screen.getByText('Point decision')).toHaveClass('caution');
});

it('does not invent band tests without screening', () => {
  const rules = check();
  rules.screening_note = 'O-H bands are not screened for cosmic rays.';
  rules.bands = [{ center_cm1: 3300, kept: true, reasons: [] }];
  render(HydrationStatus, { props: { check: rules, stored: null, wavenumber: axis } });
  expect(screen.getByText(/not screened/)).toBeVisible();
  expect(screen.queryByText(/Fitted channels/)).toBeNull();
  expect(screen.queryByText(/standard error/)).toBeNull();
});

it.each(['generation', 'row', 'domain'] as const)('drops a refusal after a %s change', async which => {
  vi.spyOn(api, 'postFit').mockResolvedValue(response(true));
  const { rerender } = render(RamanFitStep, { props });
  await fireEvent.click(screen.getByText('Fit Spectrum'));
  const note = /hydration not assessed/;
  expect(await screen.findByText(note)).toBeVisible();
  if (which === 'domain') {
    await fireEvent.change(screen.getByLabelText('Domain'), { target: { value: 'organics' } });
    await fireEvent.change(screen.getByLabelText('Domain'), { target: { value: 'hydration' } });
  } else {
    await rerender({ ...props, ...(which === 'generation' ? { inputGeneration: 2 } : { intensity: [...props.intensity] }) });
  }
  expect(screen.queryByText(note)).toBeNull();
});

it('shows only the decision it is given, on the hydration domain, and none beside a refusal', async () => {
  // The Workbench owns the decision (ProcessingWorkbench.test.ts); a reply alone displays nothing.
  vi.spyOn(api, 'postFit').mockResolvedValueOnce(response(false)).mockResolvedValue(response(true));
  const { component, rerender } = render(RamanFitStep, { props });
  const applied = vi.fn();
  component.$on('apply', applied);
  await fireEvent.click(screen.getByText('Fit Spectrum'));
  await waitFor(() => expect(applied).toHaveBeenCalledOnce());
  expect(screen.queryByText('Screened.')).toBeNull();
  await rerender({ ...props, hydrationCheck: applied.mock.calls[0][0].detail.batchCheck });
  expect(screen.getByText('Screened.')).toBeVisible();
  await fireEvent.change(screen.getByLabelText('Domain'), { target: { value: 'organics' } });
  expect(screen.queryByText('Screened.')).toBeNull();
  await fireEvent.change(screen.getByLabelText('Domain'), { target: { value: 'hydration' } });
  expect(screen.getByText('Screened.')).toBeVisible();
  await fireEvent.click(screen.getByText('Fit Spectrum'));
  expect(await screen.findByText(/hydration not assessed/)).toBeVisible();
  expect(screen.queryByText('Would store')).toBeNull();
});

it.each(['generation', 'row', 'domain'] as const)('discards a late decision after a %s change', async which => {
  let deliver!: (reply: FitResponse) => void;
  const post = vi.spyOn(api, 'postFit').mockReturnValue(new Promise(resolve => { deliver = resolve; }));
  const { component, rerender } = render(RamanFitStep, { props });
  const applied = vi.fn();
  component.$on('apply', applied);
  await fireEvent.click(screen.getByText('Fit Spectrum'));
  await waitFor(() => expect(post).toHaveBeenCalledOnce());
  if (which === 'domain') {
    await fireEvent.change(screen.getByLabelText('Domain'), { target: { value: 'organics' } });
  } else {
    await rerender({ ...props, ...(which === 'generation' ? { inputGeneration: 3 } : { intensity: [1, 1, 1, 1, 1] }) });
  }
  deliver(response(false));
  await tick();
  await screen.findByText('Fit Spectrum');
  expect(applied).not.toHaveBeenCalled();
});

it('offers the stored interval only on the hydration domain', async () => {
  render(RamanFitStep, { props: { ...props, hydrationUnmeasured: [1, 2] } });
  expect(screen.getByText(/3210.0–3220.0 cm⁻¹/)).toBeVisible();
  await fireEvent.change(screen.getByLabelText('Domain'), { target: { value: 'minerals' } });
  expect(screen.queryByText(/Stored result/)).toBeNull();
});

it('keeps the screening notice on a rising baseline without applying its peaks', async () => {
  const result = response(true);
  result.hydration_batch_check!.screening_note = 'O-H bands are not screened for cosmic rays.';
  vi.spyOn(api, 'postFit').mockResolvedValue(result);
  const { component } = render(RamanFitStep, { props });
  const applied = vi.fn();
  component.$on('apply', applied);
  await fireEvent.click(screen.getByText('Fit Spectrum'));
  expect(await screen.findByText(/hydration not assessed/)).toBeVisible();
  expect(screen.getByText(/not screened for cosmic rays/)).toBeVisible();
  expect(screen.queryByText('Would store')).toBeNull();
  expect(applied).not.toHaveBeenCalled();
});

it('does not round a failing height up to the cutoff', () => {
  const rules = check();
  rules.bands[1].height_over_error = { ...gate, threshold: 4, value: 3.999, passes: false };
  rules.bands[0].height_over_error = { ...gate, threshold: 4, value: 4, passes: true };
  render(HydrationStatus, { props: { check: rules, stored: [], wavenumber: axis } });
  expect(screen.getByText(/standard error < 4/)).toHaveClass('caution');
  expect(screen.getByText(/standard error 4.00/)).not.toHaveClass('caution');
});
