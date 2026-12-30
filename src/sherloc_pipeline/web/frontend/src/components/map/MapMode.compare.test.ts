// The Compare destination follows the point shown in Map Mode and is withdrawn with the component.
import { fireEvent, render, screen, waitFor, within } from '@testing-library/svelte';
import { tick } from 'svelte';
import { get } from 'svelte/store';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import * as api from '../../lib/api';
import { parseComparisonLink } from '../../lib/compareLink';
import { appConfig, clearSessionState, comparisonLaunch, currentHash } from '../../lib/stores';
import { mapDisplayMode, resetMapState } from '../../lib/stores/mapStore';
import type { ConfigResponse } from '../../lib/types';
import Navigation from '../Navigation.svelte';
import MapMode from './MapMode.svelte';

vi.mock('./MapCanvas.svelte', () => import('./MapCanvas.stub.svelte'));

const id = '00000000-0000-0000-0000-000000000011';

beforeEach(() => {
  clearSessionState();
  resetMapState();
  appConfig.set({ capabilities: { comparison: true, references: false } } as ConfigResponse);
  vi.spyOn(api, 'fetchAciImage').mockRejectedValue(new Error('no image'));
  vi.spyOn(api, 'getHealth').mockRejectedValue(new Error());
  vi.spyOn(api, 'getPointSpectrum').mockRejectedValue(new Error('no spectrum'));
  vi.spyOn(api, 'getScan').mockResolvedValue({
    scan: { target: 'Synthetic', sol_number: 9000, scan_name: 'synthetic_scan' },
  } as never);
  vi.spyOn(api, 'getMapLayers').mockResolvedValue({
    point_set: { points: [{ index: 0, x: 0, y: 0 }], voronoi: null }, available_layers: {}, base_images: [],
  } as never);
  vi.spyOn(console, 'error').mockImplementation(() => {});
  vi.spyOn(console, 'warn').mockImplementation(() => {});
});
afterEach(() => {
  vi.restoreAllMocks();
  resetMapState();
  clearSessionState();
});

it('links an explicit point zero, nothing on return to a class average, and drops the record on removal', async () => {
  currentHash.set('#/scan/' + id + '/map');
  render(Navigation);
  const map = render(MapMode, { scanId: id });
  const nav = within(screen.getByRole('navigation'));
  const destination = () => nav.getByRole('link', { name: 'Compare ↗' }).getAttribute('href')!;
  await screen.findByText('1 points');
  expect(destination()).toBe('#/compare');
  mapDisplayMode.set({ type: 'class', domain: 'minerals', class_id: 'olivine' });
  await fireEvent.click(screen.getByRole('button', { name: 'Select synthetic point 0' }));
  await waitFor(() => expect(destination()).not.toBe('#/compare'));
  expect(parseComparisonLink(destination())).toEqual([{ id, point: 0 }]);
  await fireEvent.click(screen.getByRole('button', { name: /Back to average/ }));
  await waitFor(() => expect(destination()).toBe('#/compare'));
  await fireEvent.click(screen.getByRole('button', { name: 'Select synthetic point 0' }));
  await waitFor(() => expect(destination()).not.toBe('#/compare'));
  map.unmount();
  await tick();
  expect(get(comparisonLaunch)).toBeNull();
  expect(destination()).toBe('#/compare');
});
