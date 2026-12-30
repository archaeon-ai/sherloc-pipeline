import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/svelte';
import { get } from 'svelte/store';
import { tick } from 'svelte';
import * as api from '../../lib/api';
import { comparisonHref, parseComparisonLink } from '../../lib/compareLink';
import { comparison } from '../../lib/compareStore';
import type { ComparisonScan, RowResult } from '../../lib/compareTypes';
import { appConfig, clearSessionState, comparisonLaunch, currentHash } from '../../lib/stores';
import type {
  ConfigResponse, ScanDetailResponse, ScanListItem, ScanListResponse, ScanPointsResponse, SpectrumResponse,
} from '../../lib/types';
import Navigation from '../Navigation.svelte';
import ProcessingWorkbench from '../ProcessingWorkbench.svelte';
import Compare from './Compare.svelte';

vi.mock('plotly.js-basic-dist-min', () => ({
  react: vi.fn(), purge: vi.fn(), newPlot: vi.fn(), downloadImage: vi.fn(),
}));

const id = '00000000-0000-0000-0000-000000000011';
const second = '00000000-0000-0000-0000-000000000012';
const name = 'Synthetic A + B';
const scan = {
  id, scan_name: name, target: 'Synthetic A', sol_number: 9000, n_points: 5,
  scan_class: 'primary', scan_type: 'detail', ml_mask_count: 0,
} as unknown as ComparisonScan['scan'];
const points = [0, 2, 4].map(point_index => ({ point_index }));
const original = {
  scan_id: id, region: 'R1', intensity: [1, 4, 2], wavenumber: [800, 900, 1000], channel_indices: [0,1,2],
  provenance: { calibration_version: 'synthetic', wavenumber_unit: 'cm-1', intensity_unit: 'counts' },
  effective_trim_pct_per_tail: 0.333333, m_trimmed_per_tail: 1, n_channels: 3,
} as SpectrumResponse;

function page(items: ScanListItem[]): ScanListResponse {
  return { schema_version: '1', scans: items, total: items.length, offset: 0, limit: 200 };
}

beforeEach(() => {
  clearSessionState();
  appConfig.set({ capabilities: { comparison: true, references: false } } as ConfigResponse);
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  HTMLDialogElement.prototype.close = function () { this.open = false; };
  vi.spyOn(api, 'getScans').mockImplementation(async params => params?.scan_name ? page([]) : page([scan as ScanListItem]));
  vi.spyOn(api, 'getComparisonScan').mockImplementation(async key => ({
    scan: { ...scan, id: key }, points, n_points: points.length,
  } as ComparisonScan));
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
  vi.spyOn(api, 'getScan').mockResolvedValue({
    schema_version: '1', scan: { ...scan, shots_per_point: 300, processing_error: null },
  } as ScanDetailResponse);
  vi.spyOn(api, 'getScanPoints').mockResolvedValue({ points } as ScanPointsResponse);
  vi.spyOn(api, 'getAnomalousPixels').mockRejectedValue(new Error());
  vi.spyOn(api, 'getHealth').mockRejectedValue(new Error());
  vi.spyOn(api, 'fetchAciImage').mockRejectedValue(new Error());
  vi.spyOn(api, 'resolveComparisonRow').mockImplementation(async r => ({
    ...r, x: original.wavenumber, y: original.intensity, provenance: original.provenance,
    axis: { break_before: [] }, label: 'Synthetic A', path: ['norm'], source_digest: 's',
    warnings: [], y_unit: 'counts',
  } as unknown as RowResult));
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  clearSessionState();
});

function open(hash: string) {
  window.history.replaceState(null, '', hash);
  currentHash.set(hash);
  render(Compare);
}

it('consumes a fragment once, using only the comparison detail read for point zero', async () => {
  const replace = vi.spyOn(window.history, 'replaceState');
  open(comparisonHref([{ id, point: 0 }]));
  expect(await screen.findByText(/Starting level · norm/)).toBeInTheDocument();
  expect(api.getComparisonScan).toHaveBeenCalledWith(id, expect.any(AbortSignal));
  expect(api.getScan).not.toHaveBeenCalled();
  expect(api.getScanPoints).not.toHaveBeenCalled();
  expect(get(comparison).rows).toHaveLength(0);
  expect(replace).toHaveBeenLastCalledWith(null, '', '#/compare');
  expect(window.location.hash).toBe('#/compare');
  expect(get(currentHash)).toBe('#/compare');
  await fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  await fireEvent.click(screen.getAllByRole('button', { name: 'Add spectra' })[0]);
  expect(screen.getByRole('button', { name: 'Add 0' })).toBeDisabled();
  expect(api.getComparisonScan).toHaveBeenCalledTimes(1);
});

it('blocks the valid part until an inaccessible member is removed', async () => {
  open(comparisonHref([{ id, point: 0 }, { scan_name: 'Synthetic missing', sol: 9000, point: 4 }]));
  expect(await screen.findByRole('alert')).toHaveTextContent('Scan unavailable in this tier.');
  expect(screen.getByRole('button', { name: 'Add 1' })).toBeDisabled();
  await fireEvent.click(screen.getByRole('button', { name: 'Remove unavailable selection' }));
  await fireEvent.click(screen.getByRole('button', { name: 'Add 1' }));
  await waitFor(() => expect(get(comparison).rows[0].request.source).toEqual({ kind: 'point', id, point_index: 0 }));
});

it('requires a choice by ID and preserves a linked singleton subset and requested trim', async () => {
  vi.mocked(api.getScans).mockResolvedValueOnce(page([scan, { ...scan, id: second }] as ScanListItem[]));
  open(comparisonHref([{ scan_name: name, sol: 9000, as: 'subset', points: [0], method: 'trim_mean', trim_pct: 0.125 }]));
  const choose = await screen.findByRole('button', { name: new RegExp(second) });
  expect(api.getComparisonScan).not.toHaveBeenCalled();
  await fireEvent.click(choose);
  expect(await screen.findByLabelText('Trim per tail (%)')).toHaveValue(12.5);
  await fireEvent.click(screen.getByRole('button', { name: 'Add 1' }));
  await waitFor(() => expect(get(comparison).rows[0].request.source).toEqual({
    kind: 'subset', id: second, point_indices: [0], average: { method: 'trim_mean', trim_pct: 0.125 },
  }));
});

it('does not issue scan reads for duplicate top-level parameters', async () => {
  open(comparisonHref([{ id, point: 0 }]) + '&v=1');
  expect(await screen.findByRole('alert')).toHaveTextContent(/version/);
  expect(api.getScans).not.toHaveBeenCalled();
  expect(api.getComparisonScan).not.toHaveBeenCalled();
});

it('launches only the committed Workbench request and clears the record on removal', async () => {
  currentHash.set('#/scan/' + id + '/workbench?points=4,0,2');
  vi.spyOn(api, 'postSubsetAverage').mockResolvedValue(original);
  render(Navigation);
  const work = render(ProcessingWorkbench, { scanId: id, queryParams: { points: '4,0,2' } });
  const nav = within(screen.getByRole('navigation'));
  const link = await nav.findByRole('link', { name: 'Compare ↗' });
  expect(link).toHaveAttribute('target', '_blank');
  expect(link).toHaveAttribute('rel', 'noopener noreferrer');
  expect(parseComparisonLink(link.getAttribute('href')!)).toEqual([
    { id, as: 'subset', points: [4,0,2], method: 'trim_mean' },
  ]);
  let release!: (r: SpectrumResponse) => void;
  vi.mocked(api.postSubsetAverage).mockReturnValueOnce(new Promise(resolve => { release = resolve; }));
  const field = work.container.querySelector('.trim-input')!;
  await fireEvent.input(field, { target: { value: '0' } });
  await fireEvent.change(field);
  expect(nav.getByRole('button', { name: 'Compare ↗' })).toBeDisabled();
  release(original);
  const next = await nav.findByRole('link', { name: 'Compare ↗' });
  expect(parseComparisonLink(next.getAttribute('href')!)).toEqual([
    { id, as: 'subset', points: [4,0,2], method: 'trim_mean', trim_pct: 0 },
  ]);
  vi.mocked(api.postSubsetAverage).mockRejectedValueOnce(new api.ApiError(404, 'unavailable'));
  await fireEvent.change(field);
  await waitFor(() => expect(nav.getByRole('link', { name: 'Compare ↗' })).toHaveAttribute('href', '#/compare'));
  work.unmount();
  await tick();
  expect(get(comparisonLaunch)).toBeNull();
});

it('offers no Compare selection after another Workbench selection fails to load', async () => {
  currentHash.set('#/scan/' + id + '/workbench?point=0');
  const read = vi.spyOn(api, 'getPointSpectrum').mockResolvedValue(original);
  render(Navigation);
  const work = render(ProcessingWorkbench, { scanId: id, queryParams: { point: '0' } });
  const nav = within(screen.getByRole('navigation'));
  const link = await nav.findByRole('link', { name: 'Compare ↗' });
  expect(parseComparisonLink(link.getAttribute('href')!)).toEqual([{ id, point: 0 }]);
  read.mockRejectedValueOnce(new api.ApiError(500, 'failed'));
  await fireEvent.input(work.getByPlaceholderText('e.g. 91'), { target: { value: '2' } });
  await fireEvent.click(work.getByRole('button', { name: 'Go' }));
  await waitFor(() => expect(nav.getByRole('link', { name: 'Compare ↗' })).toHaveAttribute('href', '#/compare'));
  expect(read).toHaveBeenLastCalledWith(id, 2, expect.anything());
});

const sameScan = () => comparisonHref([
  { id, as: 'subset', points: [0, 2], method: 'mean' }, { id, point: 4 },
]);

it('keeps the other selection of a scan intact when a linked one is removed', async () => {
  open(sameScan());
  await waitFor(() => expect(screen.getByRole('button', { name: 'Add 2' })).toBeEnabled());
  await fireEvent.click(await screen.findByText(name, { selector: '.scan span' }));
  await screen.findByLabelText('Points');
  await fireEvent.click(screen.getAllByRole('button', { name: 'Remove selection for sol 9000' })[1]);
  expect(screen.getByRole('button', { name: 'Point average' })).toHaveAttribute('aria-pressed', 'true');
  expect(screen.getByLabelText('Points')).toHaveValue('0, 2');
  await fireEvent.click(screen.getByRole('button', { name: 'Point 4' }));
  await fireEvent.click(screen.getByRole('button', { name: 'Add 1' }));
  await waitFor(() => expect(get(comparison).rows.map(row => row.request.source)).toEqual([
    { kind: 'subset', id, point_indices: [0, 2, 4], average: { method: 'mean' } },
  ]));
});

it('turns the open editor to the remaining selection when its own is removed', async () => {
  open(sameScan());
  await waitFor(() => expect(screen.getByRole('button', { name: 'Add 2' })).toBeEnabled());
  await fireEvent.click(await screen.findByText(name, { selector: '.scan span' }));
  await screen.findByLabelText('Points');
  await fireEvent.click(screen.getAllByRole('button', { name: 'Remove selection for sol 9000' })[0]);
  expect(screen.getByRole('button', { name: 'Each point' })).toHaveAttribute('aria-pressed', 'true');
  expect(screen.getByLabelText('Points')).toHaveValue('4');
  await fireEvent.click(screen.getByRole('button', { name: 'Point 2' }));
  expect(screen.getByRole('button', { name: 'Add 2' })).toBeEnabled();
});
