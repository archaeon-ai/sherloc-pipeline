import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/svelte';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';
import * as api from '../../lib/api';
import { pointSelection } from '../../lib/compareSelection';
import {
  addSelections, applyRecipe, cancelProcessing, clearComparison, comparison,
  exportRequest, moveRow, processing, removeRow,
} from '../../lib/compareStore';
import type { ComparisonFit, ComparisonRow, ComparisonScan, Recipe, RowRequest, RowResult } from '../../lib/compareTypes';
import { buildFitParams } from '../../lib/processingChainRun';
import type { FitResponse } from '../../lib/types';
import RamanFitStep from '../RamanFitStep.svelte';
import Compare from './Compare.svelte';
import Fit from './Fit.svelte';
import FitValues from './FitValues.svelte';

const graph = vi.hoisted(() => ({ react: vi.fn(), purge: vi.fn() }));
vi.mock('plotly.js-basic-dist-min', () => graph);

const raw: Recipe = { region: 'R1', level: 'norm', despike_method: 'none' };
const minerals = { ...raw, fitting: buildFitParams('minerals') };
const shift = [620,700,900,1200,1450];
const wavelength = [265,278,295,345,365];
const signal = [4,0,12,6,5];

function result(request: RowRequest, status: ComparisonFit['status'] = 'applied', pruned = false) {
  const { fitting, region } = request.recipe;
  const nm = region === 'R123';
  const model = !!fitting && status === 'applied';
  const peaks = model && !pruned ? [{ center_cm1: nm ? 295 : 900, fwhm_cm1: 28.5, amplitude: 12, snr: 4 }] : [];
  return {
    row_id: request.row_id, revision: request.revision, source_digest: 'source',
    result_digest: fitting ? 'fitted' : 'unscaled', native_digest: 'native',
    label: 'Synthetic ' + request.row_id, x: nm ? wavelength : shift, y: signal, y_unit: 'counts',
    axis: { unit: nm ? 'nm' : 'cm-1', break_before: [] },
    fit: !fitting ? null : {
      status, request: { fitting }, peaks, n_peaks: peaks.length, r_squared: model ? 0.94 : null,
    },
    ...(model ? { fit_y: [null,0,12,4,null] } : {}),
    selection: {}, provenance: {}, steps: [], warnings: [], synthetic: true, path: ['norm'],
    defaults: { baseline: { method: 'aspls', lam: 1e6, max_iter: 10 }, modz: {} },
  } as unknown as RowResult;
}

const resolve = vi.fn(async (r: RowRequest) => result(r));
async function seed(region: Recipe['region'] = 'R1') {
  const scan = { id: 'synthetic', target: 'Synthetic A', synthetic: true } as ComparisonScan['scan'];
  await addSelections([0,1].map(i => pointSelection(scan,i,region)),new AbortController().signal,resolve);
  resolve.mockClear();
}

const button = (name: string | RegExp) => screen.getByRole('button', { name });

beforeEach(() => {
  clearComparison();
  vi.clearAllMocks();
  vi.spyOn(api, 'resolveComparisonRow').mockImplementation(resolve);
});

afterEach(() => {
  cleanup();
  clearComparison();
  vi.restoreAllMocks();
});

it.each(['minerals','organics','hydration','fluorescence'] as const)(
  'sends the same %s profile as the Workbench and binds it to one committed signal', async domain => {
    const post = vi.spyOn(api, 'postFit').mockResolvedValue({
      n_peaks: 0, peaks: [], corrected: signal, residual: signal, baseline: signal, r_squared: null,
    } as unknown as FitResponse);
    const workbench = render(RamanFitStep, {
      props: { wavenumber: shift, wavelength, intensity: signal, collapsed: false },
    });
    await fireEvent.change(workbench.container.querySelector('#rf-domain')!, { target: { value: domain } });
    await fireEvent.click(screen.getByText('Fit Spectrum'));
    await waitFor(() => expect(post).toHaveBeenCalledOnce());
    const profile = post.mock.calls[0][0].params?.fitting;
    workbench.unmount();

    const nm = domain === 'fluorescence';
    await seed(nm ? 'R123' : 'R1');
    render(Compare);
    await fireEvent.click(button('Process'));
    const select = screen.getByLabelText('Domain');
    if (nm) expect(select).toBeDisabled();
    else await fireEvent.change(select, { target: { value: domain } });
    expect(screen.queryByLabelText('Model selection') != null).toBe(!nm && domain !== 'hydration');
    await fireEvent.click(button('Fit Spectrum'));
    await waitFor(() => expect(screen.getByRole('table', { name:'Fit values' })).toBeVisible());
    expect(screen.getByRole('columnheader',{name: nm ? 'Center (nm)' : 'Center (cm⁻¹)'})).toBeVisible();
    expect(resolve).toHaveBeenCalledOnce();
    const request = resolve.mock.calls[0][0];
    expect(request.row_id).toBe('r1');
    expect(request.recipe.fitting).toEqual(profile);
    expect(request.expected_input_digest).toBe('unscaled');
    expect(request).not.toHaveProperty('intensity');
    expect(post).toHaveBeenCalledOnce();
    expect(screen.queryByText(/Batch rules|Stored bands/i)).toBeNull();
    expect(exportRequest(get(comparison)).rows.map(r => r.result_digest)).toEqual(['fitted','unscaled']);
  },
);

it('draws a pruned model from supported values, with its real zero, on the same offset as the signal', async () => {
  await seed();
  await applyRecipe('r1',false,minerals,async r => result(r,'applied',true));
  render(Compare);
  await waitFor(() => expect(graph.react).toHaveBeenCalled());
  const [signalTrace,model] = graph.react.mock.calls.at(-1)![1];
  const offset = signalTrace.y[1];
  expect(offset).toBeGreaterThan(0);
  expect(model.legendgroup).toBe(signalTrace.legendgroup);
  expect(model.y).toEqual([NaN,offset,12+offset,4+offset,NaN]);
  expect(model.connectgaps).toBe(false);
  expect(screen.getByText(/No peaks were reported/)).toBeVisible();
  expect(screen.queryByRole('table',{name:'Fit values'})).toBeNull();
});

it.each([
  ['refused','Rising baseline: hydration not assessed.'],
  ['skipped','Fit skipped.'],
  ['empty','No peaks were reported in this fit range.'],
] as const)('retains the signal and disposition for a %s fit', async (status, message) => {
  await seed();
  const hydration = { ...raw, fitting: buildFitParams('hydration') };
  await applyRecipe('r1',false,hydration,async r => result(r,status));
  render(Compare);
  await fireEvent.click(button('Process'));
  expect(screen.getByText(message)).toBeVisible();
  expect(screen.queryByRole('table',{name:'Fit values'})).toBeNull();
  expect(get(comparison).rows[0].result.y).toEqual(signal);
  expect(get(comparison).rows[0].result.fit_y).toBeUndefined();
  expect(button('Export')).toBeEnabled();
});

it('withholds the old model through failure and cancellation, and can fit the original input again', async () => {
  await seed();
  await applyRecipe('r1',false,minerals,resolve);
  await applyRecipe('r1',false,minerals,async r => result(r,'failed'));
  expect(get(processing)?.error).toMatch(/Fit unavailable/);
  expect(get(comparison).rows[0].result.fit_y).toBeUndefined();
  expect(() => exportRequest(get(comparison))).toThrow();
  cancelProcessing();
  expect(exportRequest(get(comparison)).rows[0].result_digest).toBe('unscaled');
  await applyRecipe('r1',false,minerals,resolve);
  expect(get(comparison).rows[0].request.expected_input_digest).toBe('unscaled');
  await applyRecipe('r1',true,raw,resolve);
  expect(get(comparison).rows.every(r => !r.request.recipe.fitting && !r.result.fit_y)).toBe(true);
  await expect(applyRecipe('r1',true,minerals,resolve)).rejects.toThrow(/one selected/);
});

it('keeps the fit on its own row across a move and discards completions after removal', async () => {
  await seed();
  const first = applyRecipe('r1',false,minerals,resolve);
  moveRow('r1',1);
  await first;
  expect(get(comparison).rows.map(r => r.result.fit?.status)).toEqual([undefined,'applied']);
  const second = applyRecipe('r1',false,minerals,resolve);
  removeRow('r1');
  await second;
  expect(get(comparison).rows).toHaveLength(1);
  expect(get(comparison).rows[0].result.fit).toBeNull();
});

it('freezes edited bounds and discards a late fit when a correction changes', async () => {
  await seed();
  let finish!: () => void;
  resolve.mockImplementationOnce(request => new Promise(done => {
    finish = () => done(result(request));
  }));
  render(Compare);
  await fireEvent.click(button('Process'));
  await fireEvent.change(screen.getByLabelText('Model selection'), { target: { value:'f-test' } });
  await fireEvent.input(screen.getByLabelText('Fit maximum'), { target: { value:'690' } });
  expect(button('Fit Spectrum')).toBeDisabled();
  await fireEvent.input(screen.getByLabelText('Fit maximum'), { target: { value:'1100' } });
  await fireEvent.click(button('Fit Spectrum'));
  expect(button('Export')).toBeDisabled();
  await fireEvent.change(screen.getByLabelText('Level'), { target: { value:'base' } });
  finish();
  await waitFor(() => expect(get(processing)).toBeNull());
  expect(get(comparison).rows[0].result.fit).toBeNull();
  expect(button('Fit Spectrum')).toBeDisabled();
  expect(resolve.mock.calls[0][0].recipe.fitting).toMatchObject({
    model_selection:'f-test', wavenumber_range:[700,1100],
  });
  expect(buildFitParams('minerals').wavenumber_range).toEqual([700,1200]);
});

it('shows the outcome of a fit only beside the settings it was made with', async () => {
  await seed();
  await applyRecipe('r1',false,minerals,async r => result(r,'empty'));
  const { container } = render(Compare);
  await fireEvent.click(button('Process'));
  const form = within(container.querySelector<HTMLElement>('form.fit')!);
  expect(form.getByText('No peaks were reported in this fit range.')).toBeVisible();
  await fireEvent.change(form.getByLabelText('Domain'), { target: { value:'organics' } });
  expect(form.queryByText(/No peaks/)).toBeNull();
  await fireEvent.change(form.getByLabelText('Domain'), { target: { value:'minerals' } });
  expect(form.getByText('No peaks were reported in this fit range.')).toBeVisible();
  await fireEvent.click(form.getByRole('button', { name:'Fit Spectrum' }));
  await waitFor(() => expect(form.getByText('1 peak')).toBeVisible());
  for (const [label, edited] of [['Fit maximum','1100'],['Max peaks',''],['Min SNR',''],['FWHM minimum','']]) {
    const field = form.getByLabelText<HTMLInputElement>(label);
    const committed = field.value;
    await fireEvent.input(field, { target: { value: edited } });
    expect(form.queryByText('1 peak'), label).toBeNull();
    expect(form.queryByText(/R²/), label).toBeNull();
    await fireEvent.input(field, { target: { value: committed } });
    expect(form.getByText('1 peak')).toBeVisible();
  }
  expect(screen.getByRole('table', { name:'Fit values' })).toBeVisible();
});

it('shows the unscreened note for a comparison hydration fit', async () => {
  await seed();
  resolve.mockImplementationOnce(async request => {
    const row = result(request);
    row.fit!.hydration_batch_check = {
      screening_note: 'O-H bands are not screened for cosmic rays.',
    } as FitResponse['hydration_batch_check'];
    return row;
  });
  render(Compare);
  await fireEvent.click(button('Process'));
  await fireEvent.change(screen.getByLabelText('Domain'), { target: { value: 'hydration' } });
  await fireEvent.click(button('Fit Spectrum'));
  expect(await screen.findByText(/not screened for cosmic rays/)).toBeVisible();
  await fireEvent.change(screen.getByLabelText('Domain'), { target: { value: 'minerals' } });
  expect(screen.queryByText(/not screened for cosmic rays/)).toBeNull();
});

function hydrationResult(request: RowRequest, empty = false) {
  const row = result(request, empty ? 'empty' : 'applied');
  const fit = row.fit!;
  const gate = { name: 'gate', passes: true, value: 5, threshold: 3, comparison: '>=' as const, note: '' };
  fit.peaks = empty ? [] : [3200, 3600].map(center_cm1 => ({ ...fit.peaks[0], center_cm1 }));
  fit.n_peaks = fit.peaks.length;
  fit.hydration_batch_check = {
    outcome: empty ? 'not_measured' : 'stored',
    summary: empty ? 'O-H not measured over 2800–3900 cm⁻¹.' : 'The batch would store 1 of 2 bands.',
    screening_note: 'O-H screened for cosmic rays. 3 channels excluded.',
    prefit_snr: gate, r2: gate, r2_storage_floor: gate,
    rising_baseline: {
      status: 'off', note: 'Off', rise_rel: null, rise_noise: null,
      b_lowA: null, rr_cut: 1, rise_noise_min: 2,
    },
    input_note: 'Fit input.', store_note: '', setting_differences: ['Different widths'],
    bands: empty ? [] : [
      { center_cm1: 3200, kept: false, reasons: ['Low height'], fitted_channels: gate,
        height_over_error: { ...gate, passes: false, value: 2 } },
      { center_cm1: 3600, kept: true, reasons: [], fitted_channels: gate, height_over_error: gate },
    ],
  };
  return row;
}

it('keeps both hydration bands beside their own Workbench decisions', async () => {
  await seed();
  const recipe = { ...raw, fitting: buildFitParams('hydration') };
  await applyRecipe('r1', false, recipe, async r => hydrationResult(r));
  const { container } = render(Compare);
  expect(screen.getByText(/3 channels excluded/)).toHaveTextContent('The batch would store 1 of 2 bands.');
  await fireEvent.click(button('Process'));
  const form = within(container.querySelector<HTMLElement>('form.fit')!);
  const panel = within(form.getByRole('region', { name: 'O-H batch decision' }));
  expect(panel.getByText('Would store')).toBeVisible();
  expect(panel.getByText('Would reject')).toBeVisible();
  expect(panel.getByText('Low height')).toBeVisible();
  expect(panel.getAllByText(/Height \/ standard error/)).toHaveLength(2);
  expect(panel.getByText(/3 channels excluded/)).toBeVisible();
  await fireEvent.click(panel.getByText('Point rules and fit settings'));
  expect(panel.getByText('Different widths')).toBeVisible();
  const table = within(screen.getByRole('table', { name: 'Fit values' }));
  expect(table.getByRole('columnheader', { name: 'Batch' })).toBeVisible();
  const first = within(table.getByRole('row', { name: /3200\.00/ }));
  const second = within(table.getByRole('row', { name: /3600\.00/ }));
  expect(first.getByText('Would reject')).toHaveAttribute('title', 'Low height');
  expect(second.getByText('Would store')).toBeVisible();
  await fireEvent.input(form.getByLabelText('Fit minimum'), { target: { value: '3000' } });
  expect(form.queryByText('Would reject')).toBeNull();
  await fireEvent.input(form.getByLabelText('Fit minimum'), { target: { value: '2800' } });
  expect(form.getByText('Would reject')).toBeVisible();
  await fireEvent.change(screen.getByLabelText('Level'), { target: { value: 'base' } });
  expect(form.queryByText('Would reject')).toBeNull();
  expect(first.getByText('Would reject')).toBeVisible();
});

it('identifies a rising baseline even when the interactive fit returned bands', async () => {
  await seed();
  await applyRecipe('r1', false, { ...raw, fitting: buildFitParams('hydration') }, async r => {
    const row = hydrationResult(r);
    const check = row.fit!.hydration_batch_check!;
    check.rising_baseline.status = 'flagged';
    check.outcome = 'not_assessed';
    check.summary = 'The batch would not assess hydration at this point.';
    check.bands[1].kept = false;
    return row;
  });
  render(Compare);
  expect(screen.getByText(/would not assess hydration/)).toBeVisible();
  await fireEvent.click(button('Process'));
  expect(screen.getByText('Rising baseline: hydration not assessed.')).toBeVisible();
  expect(screen.getAllByText('Would reject')).toHaveLength(4);
});

it('shows a coverage gap in the panel and committed result even without a curve', async () => {
  await seed();
  await applyRecipe('r1', false, { ...raw, fitting: buildFitParams('hydration') },
    async r => hydrationResult(r, true));
  render(Compare);
  expect(screen.getByText(/O-H not measured over/)).toBeVisible();
  await fireEvent.click(button('Process'));
  expect(screen.getAllByText(/O-H not measured over/)).toHaveLength(2);
  expect(screen.queryByText(/No peaks/)).toBeNull();
  expect(screen.queryByRole('table', { name: 'Fit values' })).toBeNull();
});

it('labels an unscreened fit in the values and the form without claiming coverage tests', async () => {
  await seed();
  await applyRecipe('r1', false, { ...raw, fitting: buildFitParams('hydration') }, async r => {
    const row = hydrationResult(r);
    const check = row.fit!.hydration_batch_check!;
    check.screening_note = 'O-H bands are not screened for cosmic rays.';
    check.bands = check.bands.map(({ center_cm1, kept }) => ({ center_cm1, kept, reasons: [] }));
    return row;
  });
  render(Compare);
  expect(screen.getByText(/not screened for cosmic rays/)).toBeVisible();
  await fireEvent.click(button('Process'));
  expect(screen.getAllByText(/not screened for cosmic rays/)).toHaveLength(2);
  expect(screen.queryByText(/Height \/ standard error/)).toBeNull();
  expect(screen.queryByText(/Fitted channels/)).toBeNull();
});

it.each(['point', 'scan', 'subset', 'group'])('shows a batch decision only for a single point (%s)', kind => {
  const request = {
    row_id: 'r1', revision: 1, source: { kind }, recipe: { ...raw, fitting: buildFitParams('hydration') },
  } as unknown as RowRequest;
  const row = { request, result: hydrationResult(request) } as ComparisonRow;
  const check = row.result.fit!.hydration_batch_check!;
  check.screening_note = 'O-H bands are not screened for cosmic rays.';
  check.rising_baseline.status = 'flagged';
  render(Fit, { props: { row } });
  render(FitValues, { props: { row } });
  const point = kind === 'point';
  for (const text of ['Would store', 'Would reject', /batch would store/, /Rising baseline/])
    expect(screen.queryAllByText(text).length > 0).toBe(point);
  expect(screen.queryByRole('columnheader', { name: 'Batch' }) !== null).toBe(point);
  // The panel's note and both fitted bands stay for every kind of row.
  expect(screen.getAllByText(/not screened for cosmic rays/)).toHaveLength(point ? 2 : 1);
  expect(within(screen.getByRole('table', { name: 'Fit values' })).getAllByRole('row')).toHaveLength(3);
});
