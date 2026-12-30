// What a user finds in the navigation beside an open Workbench point, read from the page alone.
import { render, screen, within } from '@testing-library/svelte';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import * as api from '../../lib/api';
import { appConfig, clearSessionState, currentHash } from '../../lib/stores';
import type { ConfigResponse, ScanDetailResponse, ScanPointsResponse, SpectrumResponse } from '../../lib/types';
import Navigation from '../Navigation.svelte';
import ProcessingWorkbench from '../ProcessingWorkbench.svelte';

vi.mock('plotly.js-basic-dist-min', () => ({
  react: vi.fn(), purge: vi.fn(), newPlot: vi.fn(), downloadImage: vi.fn(),
}));

const id = '00000000-0000-0000-0000-000000000011';

beforeEach(() => {
  clearSessionState();
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
  vi.spyOn(api, 'getScan').mockResolvedValue({
    scan: { id, scan_name: 'synthetic', target: 'Synthetic', sol_number: 9000, n_points: 3, shots_per_point: 300 },
  } as ScanDetailResponse);
  vi.spyOn(api, 'getScanPoints').mockResolvedValue({ points: [{ point_index: 0 }] } as ScanPointsResponse);
  vi.spyOn(api, 'getPointSpectrum').mockResolvedValue({
    scan_id: id, region: 'R1', intensity: [1, 4, 2], wavenumber: [800, 900, 1000], channel_indices: [0, 1, 2],
    provenance: { calibration_version: 'synthetic', wavenumber_unit: 'cm-1', intensity_unit: 'counts' }, n_channels: 3,
  } as SpectrumResponse);
  vi.spyOn(api, 'getAnomalousPixels').mockRejectedValue(new Error());
  vi.spyOn(api, 'getHealth').mockRejectedValue(new Error());
  vi.spyOn(api, 'fetchAciImage').mockRejectedValue(new Error());
});
afterEach(() => {
  vi.restoreAllMocks();
  clearSessionState();
});

it('offers the open point to Compare in a new tab', async () => {
  appConfig.set({ capabilities: { comparison: true, references: false } } as ConfigResponse);
  currentHash.set('#/scan/' + id + '/workbench?point=0');
  render(Navigation);
  render(ProcessingWorkbench, { scanId: id, queryParams: { point: '0' } });
  await vi.waitFor(() => {
    const entry = within(screen.getByRole('navigation')).getByText(/^\s*Compare/);
    const target = decodeURIComponent(entry.getAttribute('href') ?? 'no link');
    expect(target).toContain(id);
    expect(target).toContain('"point":0');
    expect(entry).toHaveAttribute('target', '_blank');
  });
});
