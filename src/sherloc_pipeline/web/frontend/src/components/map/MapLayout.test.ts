import { cleanup, fireEvent, render, screen } from '@testing-library/svelte';
import { afterEach, expect, it, vi } from 'vitest';
import { tick } from 'svelte';
import { appConfig, currentHash } from '../../lib/stores';
import type { ConfigResponse } from '../../lib/types';
import { mapFitJob, mapLogEntries, resetMapState } from '../../lib/stores/mapStore';
import Navigation from '../Navigation.svelte';
import MapProgressPanel from './MapProgressPanel.svelte';
import MapCanvas from './MapCanvas.svelte';

afterEach(() => {
  cleanup();
  resetMapState();
  currentHash.set('#/');
  appConfig.set(null);
});

it('keeps the complete rule available when a compact log line is truncated', async () => {
  const line = 'Pt 4/5: minerals:below_thresh, organics 1340.0 cm⁻¹ rejected (D_band FWHM)';
  mapFitJob.set({ jobId: 'job', status: 'complete', fitted: 5, total: 5, etaSeconds: 0 });
  mapLogEntries.set(['First point', 'Second point', 'Third point', 'Fourth point', line]);
  render(MapProgressPanel);
  expect(screen.getByTitle(line)).toHaveTextContent(line);
  expect(screen.queryByText('First point')).toBeNull();
  await fireEvent.click(screen.getByText(line));
  expect(screen.getByText('First point')).toBeVisible();
  expect(screen.getByText(line)).toBeVisible();
});

it('lets scan map links wrap on small displays without changing the browser navigation', async () => {
  currentHash.set('#/scan/00000000-0000-4000-8000-000000000002/map');
  render(Navigation);
  const nav = screen.getByRole('navigation');
  expect(nav).toHaveClass('wrap-links');
  currentHash.set('#/');
  await tick();
  expect(nav).not.toHaveClass('wrap-links');
  appConfig.set({ capabilities: { comparison: true, references: false } } as ConfigResponse);
  currentHash.set('#/compare');
  await tick();
  expect(nav).toHaveClass('wrap-links');
});

it('resizes the canvas when the log grows without a window resize', () => {
  const observe = vi.fn();
  const disconnect = vi.fn();
  let resized!: () => void;
  vi.stubGlobal('ResizeObserver', class {
    constructor(callback: () => void) { resized = callback; }
    observe = observe;
    disconnect = disconnect;
  });
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
  try {
    const view = render(MapCanvas, { props: { scanId: 'synthetic' } });
    const host = view.container.querySelector<HTMLElement>('.map-canvas-container')!;
    expect(observe).toHaveBeenCalledWith(host);
    vi.spyOn(host, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 350, 305));
    resized();
    for (const canvas of host.querySelectorAll('canvas')) {
      expect(canvas.style.height).toBe('305px');
      expect(canvas.style.width).toBe('350px');
    }
    view.unmount();
    expect(disconnect).toHaveBeenCalledOnce();
  } finally {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  }
});
