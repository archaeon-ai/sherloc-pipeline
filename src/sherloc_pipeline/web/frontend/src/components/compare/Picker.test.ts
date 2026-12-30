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
  expect(get(comparison).rows.map(r => [r.scan.id, r.request.source.point_index]))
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
