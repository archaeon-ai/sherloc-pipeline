import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/svelte';
import { tick } from 'svelte';
import { get } from 'svelte/store';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import * as api from '../../lib/api';
import { comparison } from '../../lib/compareStore';
import type { ComparisonScan, Proof, RowRequest, RowResult } from '../../lib/compareTypes';
import { appConfig, clearSessionState, currentHash, parsedRoute } from '../../lib/stores';
import type { ComparisonReference, ConfigResponse, ScanListItem } from '../../lib/types';
import Navigation from '../Navigation.svelte';
import Compare from './Compare.svelte';

const chart = vi.hoisted(() => ({ react: vi.fn(), purge: vi.fn() }));
vi.mock('plotly.js-basic-dist-min', () => chart);

const scan = {
  id: 'scan-a', target: 'Synthetic rock A', sol_number: 9000, scan_name: 'synthetic_detail_1',
  n_points: 3, scan_type: 'detail', scan_class: 'primary', ml_mask_count: 1, synthetic: true,
} as unknown as ComparisonScan['scan'];
const detail: ComparisonScan = {
  scan, n_points: 3, points: [0, 4, 9].map(point_index => ({ point_index })) as ComparisonScan['points'],
};

function result(request: RowRequest) {
  return {
    ...request, label: 'Synthetic ' + request.source.point_index, source_digest: 'b'.repeat(64),
    result_digest: 'a'.repeat(64), x: [750, 1000, 1250], y: [5, 20, 4],
    axis: { unit: 'cm-1', break_before: [] }, y_unit: 'counts', level: 'norm',
    path: ['ML','norm'], warnings: [], synthetic: true,
  } as unknown as RowResult;
}

const proof: Proof = {
  revision: 1, proof_digest: 'fingerprint', preview_svg: 'AA==',
  display: {
    page: { font: 'Liberation Sans', fallback_fonts: {}, width_mm: 90, height_mm: 76, text_pt: 8, axes_width_pt: 0.5 },
    rows: [{ id: 'r1', label: 'Synthetic rock A', offset: 0, width_pt: 0.75 }],
  },
  warnings: [], account: { provider: 'dev', subject: 'synthetic-author', tier: 'team', synthetic: true },
};

beforeEach(() => {
  clearSessionState();
  vi.clearAllMocks();
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  HTMLDialogElement.prototype.close = function () { this.open = false; };
  vi.spyOn(api, 'getScans').mockResolvedValue({
    schema_version: '1', scans: [scan as ScanListItem], total: 1, offset: 0, limit: 50,
  });
  vi.spyOn(api, 'getComparisonScan').mockResolvedValue(detail);
  vi.spyOn(api, 'resolveComparisonRow').mockImplementation(async request => result(request));
  vi.spyOn(api, 'proofComparison').mockResolvedValue(proof);
  vi.spyOn(api, 'downloadComparison').mockResolvedValue(new Blob());
  vi.spyOn(api, 'getHealth').mockRejectedValue(new Error());
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  clearSessionState();
});

async function selectPoints(...indices: number[]) {
  const dialog = within(await screen.findByRole('dialog', { name: 'Add spectra' }));
  await fireEvent.click(await dialog.findByRole('button', { name: /synthetic_detail_1/ }));
  expect(dialog.queryByRole('button', { name: 'Point 1' })).toBeNull();
  for (const i of indices) {
    await fireEvent.click(await dialog.findByRole('button', { name: 'Point ' + i }));
  }
  return dialog.getByRole('button', { name: 'Add ' + indices.length });
}

it('hides navigation and direct entry until the protected capability is true', async () => {
  currentHash.set('#/compare');
  render(Navigation);
  expect(get(parsedRoute).page).toBe('browser');
  expect(screen.queryByRole('button', { name: 'Compare' })).toBeNull();
  appConfig.set({ capabilities: { references: false, comparison: true } } as ConfigResponse);
  await tick();
  expect(screen.getByRole('button', { name: 'Compare' })).toBeInTheDocument();
  expect(get(parsedRoute).page).toBe('compare');
  currentHash.set('#/');
  await tick();
  await fireEvent.click(screen.getByRole('button', { name: 'Compare' }));
  expect(screen.getByRole('button', { name: 'Scans' })).not.toHaveClass('active');
  expect(screen.getByRole('button', { name: 'Compare' })).toHaveClass('active');
  clearSessionState();
  await tick();
  expect(screen.queryByRole('button', { name: 'Compare' })).toBeNull();
});

it('takes sparse points including zero from the dialog to the proof and download', async () => {
  const save = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
  const revoke = vi.fn();
  vi.stubGlobal('URL', class extends URL {
    static createObjectURL = () => 'blob:synthetic';
    static revokeObjectURL = revoke;
  });
  render(Compare);
  const add = await selectPoints(0, 4);
  expect(get(comparison).rows).toEqual([]);
  await fireEvent.click(add);
  await waitFor(() => expect(get(comparison).rows).toHaveLength(2));
  const { rows } = get(comparison);
  expect(rows.map(r => r.request.source.point_index)).toEqual([0, 4]);
  expect(rows[0].request.recipe).toEqual({ region: 'R1', despike_method: 'ml', level: 'norm' });
  expect(screen.getAllByText('ML → norm').length).toBeGreaterThanOrEqual(2);
  await waitFor(() => expect(chart.react).toHaveBeenCalled());
  const traces = chart.react.mock.calls.at(-1)![1];
  expect(traces.map((t: { y: number[] }) => t.y)).toEqual([[24.2,39.2,23.2],[5,20,4]]);
  expect(traces[0].x).toEqual(rows[0].result.x);
  expect(traces[0].line.simplify).toBe(false);
  expect(traces[0].customdata).toEqual([5,20,4]);
  expect(rows[0].result.y).toEqual([5,20,4]);
  await fireEvent.click(screen.getByRole('button', { name: 'Export' }));
  expect(await screen.findByText(/synthetic-author/)).toBeInTheDocument();
  const body = vi.mocked(api.proofComparison).mock.calls[0][0];
  expect(body.rows.map(r => r.request.expected_source_digest)).toEqual(['b'.repeat(64), 'b'.repeat(64)]);
  expect(JSON.stringify(body)).not.toMatch(/"x"|"y"|"intensity"|"account"/);
  await fireEvent.click(screen.getByRole('button', { name: 'Download' }));
  await waitFor(() => expect(save).toHaveBeenCalledOnce());
  expect(api.downloadComparison).toHaveBeenCalledWith(body, 'fingerprint', expect.any(AbortSignal));
  await waitFor(() => expect(revoke).toHaveBeenCalledWith('blob:synthetic'));
});

it('draws both spectra on one level in Overlay and restores the stack', async () => {
  render(Compare);
  await fireEvent.click(await selectPoints(0, 4));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(2));
  const drawn = () => chart.react.mock.calls.at(-1)![1].map((t: { y: number[] }) => t.y);
  await waitFor(() => expect(drawn()).toEqual([[24.2,39.2,23.2],[5,20,4]]));
  await fireEvent.click(screen.getByRole('button', { name: 'Overlay' }));
  await waitFor(() => expect(drawn().map((y: number[]) => Math.max(...y))).toEqual([20,20]));
  await fireEvent.click(screen.getByRole('button', { name: 'Stack' }));
  await waitFor(() => expect(drawn()).toEqual([[24.2,39.2,23.2],[5,20,4]]));
});

it('previews a grid from Format and leaves the plot as it was on Cancel', async () => {
  render(Compare);
  await fireEvent.click(await selectPoints(0, 4));
  const grids = () => {
    const { xaxis, yaxis } = chart.react.mock.calls.at(-1)![2];
    return [xaxis.showgrid, yaxis.showgrid];
  };
  await waitFor(() => expect(chart.react).toHaveBeenCalled());
  const before = grids();
  await fireEvent.click(screen.getByRole('button', { name: 'Format' }));
  await fireEvent.change(screen.getByLabelText('Grid'), { target: { value: 'both' } });
  await waitFor(() => expect(grids()).toEqual([true, true]));
  expect(before).not.toEqual([true, true]);
  await fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  await waitFor(() => expect(grids()).toEqual(before));
});

it('offers to open a comparison file and keeps the comparison when the file is not one', async () => {
  render(Compare);
  await fireEvent.click(await selectPoints(0, 4));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(2));
  const before = get(comparison);
  await fireEvent.click(screen.getByRole('button', { name: 'Open a comparison file' }));
  const dialog = within(screen.getByRole('dialog', { name: 'Open a comparison file' }));
  const file = new File(['{"schema_version":"another/1"}'], 'metadata.json', { type: 'application/json' });
  await fireEvent.change(dialog.getByLabelText(/metadata.json or comparison.zip/), { target: { files: [file] } });
  expect(await dialog.findByRole('alert')).toBeVisible();
  expect(dialog.getByRole('button', { name: 'Open' })).toBeDisabled();
  await fireEvent.click(dialog.getByRole('button', { name: 'Cancel' }));
  expect(get(comparison)).toBe(before);
});

it('lists an approved laboratory spectrum under Library in the picker', async () => {
  const release = 'c'.repeat(64);
  appConfig.set({
    access_mode: 'internal', tier: 'team', capabilities: { comparison: true, references: true },
    reference_release_id: release,
  } as ConfigResponse);
  const search = vi.spyOn(api, 'searchComparisonReferences').mockResolvedValue({
    items: [{
      sample_name: 'Synthetic mineral', sample_form: 'Powder', instrument: 'Synthetic instrument', file_id: 'file-1',
      trace_index: 0, point_count: 4, modality: 'raman', x_unit: 'cm-1', y_unit: 'counts', release_id: release,
      trace_revision_id: 'd'.repeat(64), available_levels: ['supplied'], column_role: 'source_mean',
      source_processing_state: 'unknown', evidence: { numeric_export: true, citation_export: true },
      citation_text: 'Synthetic publication',
    } as unknown as ComparisonReference],
    next_cursor: null,
  });
  render(Compare);
  await fireEvent.click(await screen.findByRole('button', { name: 'Library' }));
  expect(await screen.findByRole('checkbox', { name: 'Select Synthetic mineral file-1:0' })).toBeEnabled();
  expect(search).toHaveBeenCalled();
  expect(get(comparison).rows).toEqual([]);
});

it('keeps the draft on a failed row without committing the other spectrum', async () => {
  render(Compare);
  const add = await selectPoints(0, 9);
  vi.mocked(api.resolveComparisonRow).mockRejectedValueOnce(new api.ApiError(404, 'missing', 'Point unavailable'));
  await fireEvent.click(add);
  expect(await screen.findByRole('alert')).toHaveTextContent('Point unavailable');
  expect(get(comparison).rows).toEqual([]);
  await fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(2));
});

it.each(['logout', 'cancel'])('discards a late point after %s', async action => {
  let done!: () => void;
  vi.mocked(api.resolveComparisonRow).mockImplementation(request => new Promise(resolve => {
    done = () => resolve(result(request));
  }));
  render(Compare);
  await fireEvent.click(await selectPoints(0));
  if (action === 'logout') clearSessionState();
  else await fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  done();
  await new Promise(resolve => setTimeout(resolve, 0));
  expect(get(comparison).rows).toEqual([]);
  expect(chart.react).not.toHaveBeenCalled();
});

it('does not save a late successful download after sign-out', async () => {
  let finish!: (blob: Blob) => void;
  vi.mocked(api.downloadComparison).mockReturnValue(new Promise(resolve => { finish = resolve; }));
  const save = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
  render(Compare);
  await fireEvent.click(await selectPoints(0));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(1));
  await fireEvent.click(screen.getByRole('button', { name: 'Export' }));
  await screen.findByText(/synthetic-author/);
  await fireEvent.click(screen.getByRole('button', { name: 'Download' }));
  expect(api.downloadComparison).toHaveBeenCalled();
  clearSessionState();
  finish(new Blob());
  await tick();
  expect(save).not.toHaveBeenCalled();
  expect(get(comparison).rows).toEqual([]);
});
