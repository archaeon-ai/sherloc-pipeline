import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/svelte';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';
import * as api from '../../lib/api';
import { pointSelection, selectionKey } from '../../lib/compareSelection';
import {
  addSelections, applyRecipe, cancelProcessing, clearComparison, comparison,
  exportRequest, moveRow, processing, removeRow, setKeepOwn, undoComparison, zoom,
} from '../../lib/compareStore';
import type { ComparisonScan, Recipe, RowRequest, RowResult } from '../../lib/compareTypes';
import Compare from './Compare.svelte';

vi.mock('plotly.js-basic-dist-min', () => ({ react: vi.fn(), purge: vi.fn() }));

const raw: Recipe = { region: 'R1', level: 'norm', despike_method: 'none' };
const baseline = { method: 'aspls', lam: 1e6, max_iter: 10 };
const modz = { window_size: 7, zscore_threshold: 6, max_iterations: 1, sulfate_guard: true };
const base: Recipe = { ...raw, level: 'base', baseline };
const both: Recipe = { ...base, level: 'bkg_base', background: { bg_type: 'as', scale: 'auto' } };
const selection = (i: number, region: Recipe['region'] = 'R1') => pointSelection({
  id: 'synthetic-' + i, target: 'Synthetic A', scan_name: 'synthetic_detail_' + i, sol_number: 9000 + i,
  ml_mask_count: 0, data_source: 'loupe', synthetic: true,
} as ComparisonScan['scan'], 0, region);

function result(request: RowRequest): RowResult {
  const { region, level, despike_method } = request.recipe;
  return {
    row_id: request.row_id, revision: request.revision, source_digest: 's-' + despike_method,
    result_digest: 'd-' + level, native_digest: request.source.id,
    x: region === 'R1' ? [700,900,1200] : [278,300,315], y: [3,9,2],
    axis: { unit: region === 'R1' ? 'cm-1' : 'nm', break_before: [] },
    selection: {}, provenance: { axis_source: 'synthetic' },
    label: 'Synthetic A · ' + request.source.id, level, path: [level],
    warnings: [], synthetic: true, steps: [], defaults: { modz, baseline },
  } as unknown as RowResult;
}
const resolve = vi.fn(async (r: RowRequest) => result(r));
const seed = async () => {
  await addSelections([selection(0),selection(1),selection(2)],new AbortController().signal,resolve);
  resolve.mockClear();
};

beforeEach(() => {
  clearComparison();
  vi.clearAllMocks();
});

afterEach(() => {
  cleanup();
  clearComparison();
  vi.restoreAllMocks();
});

it('preserves a protected result across two shared edits while allowing an individual edit', async () => {
  await seed();
  setKeepOwn('r2',true);
  const preserved = get(comparison).rows[1];
  await applyRecipe('r1',true,base,resolve);
  await applyRecipe('r1',true,both,resolve);
  expect(resolve.mock.calls.map(([r]) => r.row_id)).toEqual(['r1','r3','r1','r3']);
  expect(get(comparison).rows[1]).toBe(preserved);
  expect(get(comparison).rows.map(r => r.result.level)).toEqual(['bkg_base','norm','bkg_base']);
  await applyRecipe('r2',false,base,resolve);
  expect(get(comparison).rows[1].result.level).toBe('base');
  expect(exportRequest(get(comparison)).display.keep_own_settings).toEqual(['r2']);
});

it('an upstream edit supersedes even a late success and never exports an in-flight result', async () => {
  await seed();
  let complete!: () => void;
  const first = applyRecipe('r1',false,both, request => new Promise(done => {
    complete = () => done(result(request));
  }));
  expect(get(comparison).rows[0].result.level).toBe('norm');
  expect(() => exportRequest(get(comparison))).toThrow(/processing/);
  const next = { ...base, despike_method: 'ml' } as Recipe;
  await applyRecipe('r1',false,next,resolve);
  complete();
  await first;
  expect(resolve.mock.calls[0][0].expected_native_digest).toBe('synthetic-0');
  expect(resolve.mock.calls[0][0].expected_source_digest).toBeUndefined();
  expect(get(comparison).rows[0].request.recipe).toEqual(next);
  expect(exportRequest(get(comparison)).rows[0].result_digest).toBe('d-base');
});

it('retains an entire prior revision after a failed bulk edit and blocks export until cancel', async () => {
  await seed();
  const previous = get(comparison);
  await applyRecipe('r1',true,base, async r => {
    if (r.row_id === 'r2') throw new api.ApiError(422,'invalid','Invalid baseline axis');
    return result(r);
  });
  expect(get(comparison)).toBe(previous);
  expect(get(processing)?.error).toBe('Invalid baseline axis');
  expect(() => exportRequest(previous)).toThrow();
  cancelProcessing();
  expect(exportRequest(previous).rows.every(r => r.request.recipe.level === 'norm')).toBe(true);
  await applyRecipe('r1',true,base,async r => ({ ...result(r), native_digest: 'changed' }));
  expect(get(processing)?.error).toMatch(/Source changed/);
  expect(get(comparison)).toBe(previous);
});

it('pairs pending work by ID across a move, drops a removed row and rejects a stale generation', async () => {
  await seed();
  const first = applyRecipe('r1',false,base,resolve);
  moveRow('r1',1);
  await first;
  expect(get(comparison).rows[1].result.level).toBe('base');
  const second = applyRecipe('r2',false,both,resolve);
  removeRow('r2');
  await second;
  expect(get(comparison).rows).toHaveLength(2);
  await applyRecipe('r1',false,raw,async r => ({ ...result(r), revision: 0 }));
  expect(get(processing)?.error).toMatch(/Selection changed/);
  expect(get(comparison).rows[0].result.level).toBe('base');
});

it('allows another starting row after a correction and distinguishes parameters', async () => {
  await seed();
  await applyRecipe('r1',false,base,resolve);
  await addSelections([selection(0)],new AbortController().signal,resolve);
  expect(get(comparison).rows).toHaveLength(4);
  const first = get(comparison).rows[0].request;
  expect(selectionKey(first)).not.toBe(selectionKey({
    ...first, recipe: { ...base, baseline: { ...baseline, max_iter: 20 } },
  }));
});

it('refuses another quantity that arrives after Undo has restored the first one', async () => {
  const signal = new AbortController().signal;
  await addSelections([selection(0)],signal,resolve);
  removeRow('r1');
  const waiting: (() => void)[] = [];
  const later = (request: RowRequest) => new Promise<RowResult>(done => waiting.push(() => done(result(request))));
  const undo = undoComparison(signal,later);
  const add = addSelections([selection(1,'R123')],signal,later);
  waiting[0]();
  await undo;
  waiting[1]();
  await expect(add).rejects.toThrow(/quantity/);
  expect(get(comparison).rows.map(r => r.request.recipe.region)).toEqual(['R1']);
});

it('refuses a mask edit that would also change the resolved trim', async () => {
  const averaged = (cut_per_tail: number, resolved_trim_pct: number) => async (r: RowRequest) => ({
    ...result(r), selection: { average: { method: 'trim_mean', resolved_trim_pct, cut_per_tail } },
  } as unknown as RowResult);
  await addSelections([selection(0)],new AbortController().signal,averaged(1,0.02));
  const previous = get(comparison);
  const masked = { ...raw, despike_method: 'ml' } as Recipe;
  await applyRecipe('r1',false,masked,averaged(3,0.25));
  expect(get(comparison)).toBe(previous);
  expect(get(processing)?.error).toMatch(/Result changed/);
  await applyRecipe('r1',false,masked,averaged(1,0.02));
  expect(get(comparison).rows[0].request.recipe).toEqual(masked);
});

it('refuses a mask edit that would change the trim of one scan in a group', async () => {
  const grouped = (cut_per_tail: number) => async (r: RowRequest) => ({
    ...result(r), selection: { members: [
      { id: 'a', average: { method: 'mean', resolved_trim_pct: null, cut_per_tail: 0 } },
      { id: 'b', average: { method: 'trim_mean', resolved_trim_pct: 0.02, cut_per_tail } },
    ] },
  } as unknown as RowResult);
  await addSelections([selection(0)],new AbortController().signal,grouped(1));
  const previous = get(comparison);
  await applyRecipe('r1',false,{ ...raw, despike_method: 'ml' } as Recipe,grouped(3));
  expect(get(comparison)).toBe(previous);
  expect(get(processing)?.error).toMatch(/Result changed/);
});

it('keeps the warning of a protected point while other rows are edited', async () => {
  const warning = 'Background subtraction on single points may introduce artifacts. Consider using averaged spectra.';
  const average = { ...selection(1), source: { kind: 'scan', id: 'synthetic-1', average: { method: 'mean' } } };
  await addSelections([selection(0), average as ReturnType<typeof selection>],new AbortController().signal,resolve);
  await applyRecipe('r1',false,both,async r => ({ ...result(r), warnings: [warning] }));
  setKeepOwn('r1',true);
  render(Compare);
  await fireEvent.click(screen.getByRole('button', { name: 'Process' }));
  expect(screen.getAllByText(warning)).toHaveLength(1);
  await fireEvent.change(screen.getByLabelText('Apply to'),{ target: { value: screen.getByRole<HTMLOptionElement>('option',{ name: 'All samples' }).value } });
  expect(screen.getAllByText(warning)).toHaveLength(1);
});

it('shows the point warning and sends the frozen range and explicit manual scale', async () => {
  await seed();
  vi.spyOn(api, 'resolveComparisonRow').mockImplementation(resolve);
  render(Compare);
  await fireEvent.click(screen.getByRole('button', { name: 'Process' }));
  await fireEvent.change(screen.getByLabelText('Level'),{ target: { value: 'bkg_base' } });
  expect(screen.getByText(/single points may introduce artifacts/)).toBeVisible();
  expect(screen.getByRole('button', { name: 'Apply' })).toBeDisabled();
  await fireEvent.change(screen.getByLabelText('Background'),{ target: { value:'fs' } });
  await fireEvent.click(screen.getByLabelText('Auto Scale'));
  await fireEvent.input(screen.getByLabelText('Manual Scale'), { target: { value:'1.25' } });
  expect(screen.getByRole('option',{name:'Current zoom'})).toBeDisabled();
  zoom([750, 1100]);
  await waitFor(() => expect(screen.getByRole('option',{name:'Current zoom'})).toBeEnabled());
  await fireEvent.change(screen.getByLabelText('asPLS baseline'),{ target: { value:'zoom' } });
  await fireEvent.change(screen.getByLabelText('Despike'), { target: { value: 'modz' } });
  await fireEvent.click(screen.getByRole('button', { name:'Apply' }));
  await waitFor(() => expect(resolve).toHaveBeenCalledOnce());
  expect(resolve.mock.calls[0][0].recipe).toEqual({
    ...both, baseline: { ...baseline, wavenumber_range: [750,1100] },
    despike_method: 'modz', despike_params: modz, background: { bg_type: 'fs', scale:1.25 },
  });
});

it('starts fluorescence without live despike, locks the quantity and refuses cross-region additions', async () => {
  await addSelections([selection(0,'R123')],new AbortController().signal,resolve);
  await expect(addSelections([selection(1)],new AbortController().signal,resolve)).rejects.toThrow(/quantity/);
  render(Compare);
  expect(screen.getByRole('img',{ name: 'Stacked fluorescence spectra' })).toBeVisible();
  await fireEvent.click(screen.getByRole('button', { name:'Process' }));
  expect((screen.getByLabelText('Despike') as HTMLSelectElement).value).toBe('none');
  expect(screen.getByRole('option',{name:'modz'})).toBeDisabled();
  await fireEvent.change(screen.getByLabelText('Level'), { target: { value:'base' } });
  expect(screen.getByRole('option',{name:'Current zoom'})).toBeDisabled();
});

it.each(['cancels', 'fails'])('keeps the fit closed while the controls show a correction that %s', async outcome => {
  await seed();
  const held: { signal?: AbortSignal; fail: (cause: unknown) => void }[] = [];
  vi.spyOn(api, 'resolveComparisonRow').mockImplementation((_, signal) => new Promise((_done, fail) => {
    held.push({ signal, fail });
    signal?.addEventListener('abort', () => fail(signal.reason));
  }));
  render(Compare);
  await fireEvent.click(screen.getByRole('button', { name: 'Process' }));
  expect(screen.getByRole('button', { name: 'Fit Spectrum' })).toBeEnabled();
  await fireEvent.change(screen.getByLabelText('Level'), { target: { value: 'base' } });
  await fireEvent.click(screen.getByRole('button', { name: 'Apply' }));
  await waitFor(() => expect(held).toHaveLength(1));
  if (outcome === 'fails') held[0].fail(new api.ApiError(422, 'invalid', 'Invalid baseline axis'));
  if (outcome === 'fails') await screen.findByText(/Invalid baseline axis/);
  await fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  await waitFor(() => expect(get(processing)).toBeNull());
  await new Promise(done => setTimeout(done));
  expect(get(comparison).rows[0].request.recipe.level).toBe('norm');
  expect(screen.getByLabelText('Level')).toHaveValue('base');
  expect(screen.getByRole('button', { name: 'Fit Spectrum' })).toBeDisabled();
  vi.mocked(api.resolveComparisonRow).mockImplementation(resolve);
  await fireEvent.click(screen.getByRole('button', { name: 'Apply' }));
  await waitFor(() => expect(screen.getByRole('button', { name: 'Fit Spectrum' })).toBeEnabled());
  expect(get(comparison).rows[0].request.recipe.level).toBe('base');
});
