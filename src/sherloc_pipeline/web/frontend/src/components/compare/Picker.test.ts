import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/svelte';
import { tick } from 'svelte';
import { get } from 'svelte/store';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import * as api from '../../lib/api';
import { clearComparison, comparison, startFromScans } from '../../lib/compareStore';
import type { ComparisonScan, RowRequest, RowResult } from '../../lib/compareTypes';
import type { ScanListItem, ScanListResponse } from '../../lib/types';
import Compare from './Compare.svelte';

const chart = vi.hoisted(() => ({ react: vi.fn(), purge: vi.fn() }));
vi.mock('plotly.js-basic-dist-min', () => chart);

const scans = Array.from({ length: 51 }, (_, i) => ({
  id: 's' + i, target: i < 50 ? 'Synthetic rock A' : 'Synthetic rock B',
  sol_number: 9000 + i, scan_name: 'synthetic_detail_' + i,
  n_points: 6, scan_type: 'detail', scan_class: 'primary', target_type: 'mars_target',
} as ScanListItem));

function scanPage(offset: number): ScanListResponse {
  return { scans: scans.slice(offset, offset + 50), offset, limit: 50, total: 51, schema_version: '1' };
}

const result = (r: RowRequest) => ({
  ...r, label: r.source.id + ' point ' + r.source.point_index, x: [750, 900, 1500], y: [6, 8, 5],
  path: ['norm'], warnings: [], axis: { break_before: [] }, y_unit: 'counts',
  result_digest: 'd', source_digest: 'source-' + r.source.point_index,
} as unknown as RowResult);

beforeEach(() => {
  clearComparison();
  vi.clearAllMocks();
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  HTMLDialogElement.prototype.close = function () { this.open = false; };
  vi.spyOn(api, 'getScans').mockImplementation(async params => scanPage(params?.offset ?? 0));
  vi.spyOn(api, 'getComparisonScan').mockImplementation(async id => ({
    scan: { ...scans.find(s => s.id === id), data_source: 'loupe', synthetic: true },
    points: [0, 2, 4, 5, 6, 9].map(point_index => ({ point_index })), n_points: 6,
  } as ComparisonScan));
  vi.spyOn(api, 'resolveComparisonRow').mockImplementation(async r => result(r));
});
afterEach(() => {
  cleanup();
  clearComparison();
  vi.restoreAllMocks();
});

function buttons(name: string) {
  return screen.getByRole('button', { name });
}

async function first() {
  render(Compare);
  await fireEvent.click(await screen.findByText('synthetic_detail_0'));
  return screen.findByLabelText('Points');
}

it('keeps five points in staging order across two targets and two pages, without hover reads', async () => {
  const field = await first();
  await fireEvent.mouseOver(buttons('Point 0'));
  expect(api.resolveComparisonRow).not.toHaveBeenCalled();
  await fireEvent.input(field, { target: { value: '0,4,9,0' } });
  expect(buttons('Add 3')).toBeEnabled();
  await fireEvent.click(buttons('Next'));
  await fireEvent.click(await screen.findByText('synthetic_detail_50'));
  await fireEvent.input(await screen.findByLabelText('Points'), { target: { value: '2, 6' } });
  await fireEvent.click(buttons('Add 5'));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(5));
  expect(get(comparison).rows.map(r => [r.scan?.id, r.request.source.point_index]))
    .toEqual([['s0',0], ['s0',4], ['s0',9], ['s50',2], ['s50',6]]);
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(buttons('Add spectra')).toHaveFocus();
  await fireEvent.click(buttons('Move s0 point 0 down'));
  expect(get(comparison).rows[1].request.source.point_index).toEqual(0);
  await fireEvent.click(buttons('Remove s0 point 4'));
  expect(get(comparison).rows).toHaveLength(4);
  await fireEvent.click(screen.getByRole('button', { name: /Undo/ }));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(5));
});

it('previews only the last unique selection, supports refocusing and cancels the draft', async () => {
  const field = await first();
  await fireEvent.input(field, { target: { value: '4-6, 4, 0' } });
  const preview = within(await screen.findByRole('region', { name: 'Point preview' }));
  expect(api.resolveComparisonRow).not.toHaveBeenCalled();
  await preview.findByRole('img', { name: 's0 point 0' });
  expect(api.resolveComparisonRow).toHaveBeenCalledTimes(1);
  await fireEvent.click(buttons('Preview point 5 on sol 9000'));
  expect(preview.queryByRole('img')).toBeNull();
  await preview.findByRole('img', { name: 's0 point 5' });
  expect(buttons('Add 4')).toBeEnabled();
  await fireEvent.input(field, { target: { value: '0-2' } });
  expect(screen.getByRole('alert')).toHaveTextContent(/unavailable/);
  expect(buttons('Add 4')).toBeDisabled();
  await fireEvent.click(buttons('Cancel'));
  expect(get(comparison).rows).toHaveLength(0);
  expect(screen.getAllByRole('button', { name: 'Add spectra' })[0]).toHaveFocus();
});

it.each(['collapsing the scan', 'opening another scan', 'searching again', 'turning the page'])(
  'adds no part of malformed point input after %s', async way => {
    const field = await first();
    for (const value of ['0', '0-', '0-2']) await fireEvent.input(field, { target: { value } });
    expect(screen.getByRole('alert')).toHaveTextContent(/unavailable/);
    if (way === 'collapsing the scan') await fireEvent.click(screen.getByText('synthetic_detail_0'));
    else if (way === 'opening another scan') await fireEvent.click(screen.getByText('synthetic_detail_1'));
    else if (way === 'searching again') await fireEvent.submit(screen.getByLabelText('Target').closest('form')!);
    else await fireEvent.click(buttons('Next'));
    await tick();
    expect(buttons('Add 0')).toBeDisabled();
    expect(screen.queryByRole('button', { name: 'Preview point 0 on sol 9000' })).toBeNull();
  });

it('discards a late success after deselection and aborts the earlier request', async () => {
  let answer!: () => void;
  let signal!: AbortSignal;
  vi.mocked(api.resolveComparisonRow).mockImplementationOnce((r, s) => new Promise(resolve => {
    signal = s;
    answer = () => resolve(result(r));
  }));
  await first();
  await fireEvent.click(buttons('Point 0'));
  await waitFor(() => expect(api.resolveComparisonRow).toHaveBeenCalled());
  await fireEvent.click(buttons('Point 0'));
  expect(signal.aborted).toBe(true);
  answer();
  await tick();
  expect(screen.queryByRole('region', { name: 'Point preview' })).toBeNull();
  expect(chart.react).not.toHaveBeenCalled();
  expect(buttons('Add 0')).toBeDisabled();
});

it('retries a failed preview and requires the inspected digest on Add', async () => {
  vi.mocked(api.resolveComparisonRow).mockRejectedValueOnce(new api.ApiError(503, 'busy'));
  await first();
  await fireEvent.click(buttons('Point 4'));
  await fireEvent.click(await screen.findByRole('button', { name: 'Retry' }));
  await screen.findByRole('img', { name: 's0 point 4' });
  await fireEvent.click(buttons('Add 1'));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(1));
  expect(vi.mocked(api.resolveComparisonRow).mock.calls.at(-1)![0].expected_source_digest).toBe('source-4');
});

it('applies the browser filters on opening and ignores stale searches across Enter and pages', async () => {
  startFromScans({ target: 'Synthetic A', sol_from: '9000', scan_type: 'detail', offset: '50' });
  render(Compare);
  await screen.findByText('synthetic_detail_0');
  expect(screen.getByLabelText('Target')).toHaveFocus();
  expect(api.getScans).toHaveBeenLastCalledWith(expect.objectContaining({
    target: 'Synthetic A', sol_from: 9000, scan_type: 'detail', offset: 0, literal_target: true,
  }), expect.any(AbortSignal));
  await fireEvent.click(buttons('Next'));
  await screen.findByText('synthetic_detail_50');
  let fail!: () => void;
  vi.mocked(api.getScans).mockImplementationOnce(() => new Promise((_,reject) => {
    fail = () => reject(new Error('Earlier query'));
  }));
  const name = screen.getByLabelText('Scan name');
  await fireEvent.input(name, { target: { value: 'Unfinished' } });
  expect(api.getScans).toHaveBeenCalledTimes(2);
  await fireEvent.submit(name.closest('form')!);
  await fireEvent.input(name, { target: { value: 'Name + A' } });
  await screen.findByText('synthetic_detail_0');
  expect(api.getScans).toHaveBeenLastCalledWith(expect.objectContaining({
    scan_name: 'Name + A', offset: 0,
  }), expect.any(AbortSignal));
  fail();
  await tick();
  expect(screen.queryByText('Earlier query')).toBeNull();
  expect(screen.getByText('Page 1 of 2')).toBeVisible();
  await fireEvent.input(screen.getByLabelText('Sol to'), { target: { value: '8999' } });
  await fireEvent.submit(name.closest('form')!);
  expect(screen.getByRole('alert')).toHaveTextContent(/Sol from/);
  expect(api.getScans).toHaveBeenCalledTimes(4);
});

it('drops a late success from the previous page and clears all pending rows on denial', async () => {
  let finish!: () => void;
  vi.mocked(api.getScans).mockImplementationOnce(() => new Promise(resolve => {
    finish = () => resolve(scanPage(50));
  }));
  render(Compare);
  const input = screen.getByLabelText('Target');
  await fireEvent.input(input, { target: { value: 'Synthetic' } });
  await fireEvent.submit(input.closest('form')!);
  await screen.findByText('synthetic_detail_0');
  finish();
  await tick();
  expect(screen.queryByText('synthetic_detail_50')).toBeNull();
  await fireEvent.click(screen.getByText('synthetic_detail_0'));
  vi.mocked(api.resolveComparisonRow).mockRejectedValueOnce(new api.ApiError(403, 'denied', 'Access denied'));
  await fireEvent.click(await screen.findByRole('button', { name: 'Point 0' }));
  await screen.findByRole('alert');
  expect(buttons('Add 0')).toBeDisabled();
  expect(get(comparison).rows).toHaveLength(0);
});

function averageResponse(r: RowRequest, omitted: number[] = [], autoTrim = 0.02): RowResult {
  if (r.source.kind === 'point') return result(r);
  if (r.source.kind === 'group' || r.source.kind === 'reference') throw new Error('Expected a single scan');
  const n = r.source.kind === 'subset' ? r.source.point_indices.length : 6;
  const used = n - omitted.length;
  const trim = r.source.average.trim_pct;
  const cut = used >= 3 && r.source.average.method === 'trim_mean' ? 1 : 0;
  return {
    ...result(r), label: 'Synthetic average',
    selection: {
      n_requested: n, n_used: used, omitted_indices: omitted, laser_normalized: used,
      ml_covered: null, stored_normalization: false,
      average: {
        method: r.source.average.method, requested_trim_pct: trim ?? null, resolved_trim_pct: trim ?? autoTrim,
        effective_trim_pct_per_tail: cut / used, cut_per_tail: cut,
        plain_mean_fallback: !cut && r.source.average.method === 'trim_mean',
      },
    },
    source_digest: 's' + JSON.stringify(r.source),
  };
}

it('previews the selected subset and preserves Auto, explicit zero and method changes', async () => {
  vi.mocked(api.resolveComparisonRow).mockImplementation(async r => averageResponse(r));
  const field = await first();
  await fireEvent.input(field, { target: { value: '0, 4, 9' } });
  await fireEvent.click(buttons('Point average'));
  const preview = within(await screen.findByRole('region', { name: 'Average preview' }));
  await preview.findByRole('img');
  expect(vi.mocked(api.resolveComparisonRow).mock.calls.at(-1)![0].source).toEqual({
    id: 's0', kind: 'subset', point_indices: [0,4,9], average: { method: 'trim_mean' },
  });
  const trim = screen.getByLabelText('Trim per tail (%)');
  expect(trim).toHaveAttribute('placeholder', 'Auto');
  await fireEvent.input(trim, { target: { value: '0' } });
  await screen.findByText(/only the median of 3/);
  expect(screen.getByText(/1 value removed per tail/)).toBeVisible();
  expect(vi.mocked(api.resolveComparisonRow).mock.calls.at(-1)![0].source).toMatchObject({
    average: { method: 'trim_mean', trim_pct: 0 },
  });
  await fireEvent.input(trim, { target: { value: '50' } });
  expect(buttons('Add 1')).toBeDisabled();
  await fireEvent.input(trim, { target: { value: '10' } });
  await screen.findByRole('img', { name: 'Synthetic average' });
  expect(vi.mocked(api.resolveComparisonRow).mock.calls.at(-1)![0].source).toMatchObject({
    average: { method: 'trim_mean', trim_pct: 0.1 },
  });
  await fireEvent.change(screen.getByLabelText('Average'), { target: { value: 'median' } });
  expect(screen.queryByLabelText('Trim per tail (%)')).toBeNull();
  await fireEvent.click(buttons('Add 1'));
  await waitFor(() => expect(get(comparison).rows[0].request.source).toEqual({
    id: 's0', kind: 'subset', point_indices: [0,4,9], average: { method: 'median' },
  }));
});

it('keeps a singleton subset distinct from a point and a whole scan', async () => {
  vi.mocked(api.resolveComparisonRow).mockImplementation(async r => averageResponse(r));
  const field = await first();
  await fireEvent.input(field, { target: { value: '0' } });
  await fireEvent.click(buttons('Point average'));
  await fireEvent.click(buttons('Add 1'));
  await waitFor(() => expect(get(comparison).rows[0].request.source.kind).toBe('subset'));
  await fireEvent.click(buttons('Add spectra'));
  await fireEvent.click(await screen.findByText('synthetic_detail_0', { selector: '.scan span' }));
  await fireEvent.click(await screen.findByRole('button', { name: 'Point 0' }));
  await fireEvent.click(buttons('Add 1'));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(2));
  await fireEvent.click(buttons('Add spectra'));
  await fireEvent.click(await screen.findByText('synthetic_detail_0', { selector: '.scan span' }));
  await fireEvent.click(await screen.findByRole('button', { name: 'Scan average' }));
  expect(screen.queryByLabelText('Points')).toBeNull();
  await fireEvent.click(buttons('Add 1'));
  await waitFor(() => expect(get(comparison).rows.map(row => row.request.source.kind))
    .toEqual(['subset', 'point', 'scan']));
});

it('requires an explicit review when a contributor was omitted before the preview loaded', async () => {
  vi.mocked(api.resolveComparisonRow).mockImplementation(async r => averageResponse(r, [4]));
  await first();
  await fireEvent.click(buttons('Scan average'));
  await fireEvent.click(buttons('Add 1'));
  await screen.findByText('Omitted points 4');
  expect(get(comparison).rows).toHaveLength(0);
  expect(screen.getByText(/Review the contributing/)).toBeVisible();
  await fireEvent.click(buttons('Add 1'));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(1));
  expect(vi.mocked(api.resolveComparisonRow).mock.calls.at(-1)![0].expected_source_digest).toBeTruthy();
});

it('requires a new review when omissions change under an unchanged source digest', async () => {
  let omitted: number[] = [];
  vi.mocked(api.resolveComparisonRow).mockImplementation(async r =>
    ({ ...averageResponse(r, omitted), result_digest: 'd' + omitted.join() }));
  await first();
  await fireEvent.click(buttons('Scan average'));
  await screen.findByRole('img', { name: 'Synthetic average' });
  omitted = [4];
  await fireEvent.click(buttons('Add 1'));
  await screen.findByText(/Review the contributing/);
  expect(screen.getByText('Omitted points 4')).toBeVisible();
  expect(get(comparison).rows).toHaveLength(0);
  await fireEvent.click(buttons('Add 1'));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(1));
});

it('requires a review when Auto resolves to zero percent', async () => {
  vi.mocked(api.resolveComparisonRow).mockImplementation(async r => averageResponse(r, [], 0));
  const field = await first();
  await fireEvent.input(field, { target: { value: '0, 4, 9' } });
  await fireEvent.click(buttons('Point average'));
  await fireEvent.click(buttons('Add 1'));
  await screen.findByText(/only the median of 3/);
  expect(screen.getByText(/Review the contributing/)).toBeVisible();
  expect(get(comparison).rows).toHaveLength(0);
});

function matching(total: number) {
  vi.mocked(api.getScans).mockImplementation(async params => {
    const offset = params?.offset ?? 0;
    return { ...scanPage(offset), scans: scans.slice(offset, Math.min(offset + 20, total)), total };
  });
}

it('stages whole scans across pages without consuming selected points and clears only bulk rows', async () => {
  matching(31);
  await first();
  await fireEvent.click(buttons('Point 0'));
  await fireEvent.click(screen.getByLabelText('Select 31 scans'));
  await waitFor(() => expect(screen.getByText('Add 32')).toBeEnabled());
  expect(api.getComparisonScan).toHaveBeenCalledTimes(32);
  expect(api.getScans).toHaveBeenLastCalledWith(expect.objectContaining({ offset: 20 }), expect.any(AbortSignal));
  await fireEvent.click(screen.getByLabelText('Select 31 scans'));
  expect(buttons('Add 1')).toBeEnabled();
  await fireEvent.click(buttons('Add 1'));
  await waitFor(() => expect(get(comparison).rows[0].request.source).toMatchObject({
    kind: 'point', id: 's0', point_index: 0,
  }));
});

it('adds no part of malformed point input after selecting all matching scans', async () => {
  matching(3);
  const field = await first();
  for (const value of ['0', '0-', '0-2']) await fireEvent.input(field, { target: { value } });
  expect(screen.getByRole('alert')).toHaveTextContent(/unavailable/);
  await fireEvent.click(screen.getByLabelText('Select 3 scans'));
  await waitFor(() => expect(buttons('Add 3')).toBeEnabled());
  await fireEvent.click(buttons('Add 3'));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(3));
  expect(get(comparison).rows.map(row => row.request.source.kind)).toEqual(['scan', 'scan', 'scan']);
});

it('refuses a bulk selection that Add could not accept', async () => {
  await first();
  await fireEvent.click(buttons('Point 0'));
  await fireEvent.click(screen.getByLabelText('Select 51 scans'));
  expect(await screen.findByRole('alert')).toHaveTextContent('Select at most 32 spectra.');
  expect(buttons('Add 1')).toBeEnabled();
});

it('counts the rows already present in the bulk selection limit', async () => {
  matching(32);
  await first();
  await fireEvent.click(buttons('Point 0'));
  await fireEvent.click(buttons('Add 1'));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(1));
  await fireEvent.click(buttons('Add spectra'));
  await fireEvent.click(await screen.findByLabelText('Select 32 scans'));
  expect(await screen.findByRole('alert')).toHaveTextContent('Select at most 32 spectra.');
  expect(buttons('Add 0')).toBeDisabled();
});

it('rechecks the matching IDs before Add even if the total stayed unchanged', async () => {
  const page = { ...scanPage(0), scans: scans.slice(0,3), total: 3 };
  vi.mocked(api.getScans).mockResolvedValue(page);
  await first();
  await fireEvent.click(screen.getByLabelText('Select 3 scans'));
  await waitFor(() => expect(buttons('Add 3')).toBeEnabled());
  await fireEvent.change(screen.getByLabelText('Average'), { target: { value: 'mean' } });
  vi.mocked(api.getScans).mockResolvedValue({ ...page, scans: scans.slice(1,4) });
  await fireEvent.click(buttons('Add 3'));
  expect(await screen.findByRole('alert')).toHaveTextContent(/Matching scans changed/);
  expect(get(comparison).rows).toHaveLength(0);
});
