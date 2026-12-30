// Two whole scans become one row, followed on the page alone from selection to the list of rows.
import { fireEvent, render, screen, waitFor } from '@testing-library/svelte';
import { get } from 'svelte/store';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import * as api from '../../lib/api';
import { clearComparison, comparison } from '../../lib/compareStore';
import type { ComparisonScan, RowRequest, RowResult } from '../../lib/compareTypes';
import type { ScanListItem } from '../../lib/types';
import Compare from './Compare.svelte';

vi.mock('plotly.js-basic-dist-min', () => ({ react: vi.fn(), purge: vi.fn() }));

const scans = [0, 1].map(i => ({
  id: 's' + i, scan_name: 'synthetic_detail_' + i, sol_number: 9000 + i, n_points: 4, scan_type: 'detail',
  target: 'Synthetic rock', ml_mask_count: 0, data_source: 'loupe', synthetic: true, shots_per_point: 300,
})) as unknown as ComparisonScan['scan'][];

beforeEach(() => {
  clearComparison();
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  HTMLDialogElement.prototype.close = function () { this.open = false; };
  vi.spyOn(api, 'getScans').mockResolvedValue({
    scans: scans as ScanListItem[], schema_version: '1', offset: 0, limit: 50, total: 2,
  });
  vi.spyOn(api, 'getComparisonScan').mockImplementation(async id => ({
    scan: scans.find(scan => scan.id === id)!, points: [], n_points: 4,
  }));
  vi.spyOn(api, 'resolveComparisonRow').mockImplementation(async (r: RowRequest) => ({
    row_id: r.row_id, revision: r.revision, source_digest: 's', result_digest: 'd', native_digest: 'n',
    selection: { members: [], n_requested: 8, n_used: 8 }, x: [700, 900], y: [4, 7], label: 'Synthetic rock',
    path: ['norm'], axis: { unit: 'cm-1', break_before: [] }, y_unit: 'counts', provenance: {}, warnings: [],
    steps: [], synthetic: true,
  } as unknown as RowResult));
});
afterEach(() => {
  vi.restoreAllMocks();
  clearComparison();
});

it('combines two selected scans into one row', async () => {
  render(Compare);
  await fireEvent.click(await screen.findByLabelText('Select 2 scans'));
  await waitFor(() => expect(screen.getByRole('button', { name: 'Add 2' })).toBeEnabled());
  await fireEvent.click(screen.getByLabelText('Average scans'));
  await waitFor(() => expect(screen.getByRole('button', { name: 'Add 1' })).toBeEnabled());
  await fireEvent.click(screen.getByRole('button', { name: 'Add 1' }));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(1));
  expect(get(comparison).rows[0].request.source).toMatchObject({ members: [{ id: 's0' }, { id: 's1' }] });
});
