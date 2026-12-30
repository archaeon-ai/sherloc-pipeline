import { cleanup, render, screen, waitFor } from '@testing-library/svelte';
import { afterEach, expect, it, vi } from 'vitest';
import type { MapDomainResult, ScalarLayer } from '../../lib/types/map';
import { drawHydrationGaps, hasMapValues, hydrationValue } from '../../lib/mapHydration';
import HydrationDetails from './HydrationDetails.svelte';
import MapCanvas from './MapCanvas.svelte';
import { OverlayRenderer } from '../../lib/renderers/OverlayRenderer';
import { DataLayerRenderer } from '../../lib/renderers/DataLayerRenderer';
import { BaseImageRenderer } from '../../lib/renderers/BaseImageRenderer';

const points = [12, 21, 35, 46, 57, 69].map((index, i) => ({ index, x: i, y: 3 }));
const band = { assignment: 'OH_stretch', snr: 2.58, center_cm1: 3250.52, fwhm_cm1: 60.41 };
const results: MapDomainResult[] = [
  { status: 'not_assessed', reason: 'Rising baseline', peaks: [], screened: true },
  { status: 'not_measured', reason: 'Too few channels', peaks: [], screened: true },
  { status: 'below_threshold', peaks: [], screened: false },
  { status: 'below_threshold', peaks: [band], screened: true },
  { status: 'measured', peaks: [band, { ...band, center_cm1: 3400, snr: 12 }], screened: true },
  { status: 'measured', peaks: [{ ...band, snr: 9 }], reason: 'Too few channels at 3600', screened: true },
];

function layer(items = results): ScalarLayer {
  return {
    domain: 'hydration', class_id: null, values: items.map(r => hydrationValue(r, null)),
  } as ScalarLayer;
}

afterEach(cleanup);

it('keeps weak bands below threshold in both layers and colors the strongest identified band', () => {
  for (const name of ['OH_stretch', null]) {
    expect(hydrationValue(results[3], name)).toMatchObject({ status: 'below_threshold', value: 2.58 });
    expect(hydrationValue(results[4], name)).toMatchObject({
      status: 'measured', value: 12, metadata: { assignment: 'OH_stretch', center_cm1: 3400 },
    });
    expect(hydrationValue(results[1], name).status).toBe('not_measured');
  }
  expect(hydrationValue(results[4], 'other').status).toBe('missing');
  const unknown = { ...band, assignment: 'unidentified', snr: 19 };
  const value = hydrationValue({ ...results[4], peaks: [...results[4].peaks, unknown] }, null);
  expect(value.value).toBe(12);
  expect(value.hydration?.peaks).toHaveLength(3);
  expect(hydrationValue(results[0], null).value).toBeNull();
});

it('draws crosses only at gaps, even on a scan with no detections', () => {
  const l = layer(results.slice(0, 4));
  expect(hasMapValues(l)).toBe(true);
  expect(hasMapValues({ ...l, values: [] })).toBe(false);
  const ctx = {
    save: vi.fn(), restore: vi.fn(), moveTo: vi.fn(), lineTo: vi.fn(), stroke: vi.fn(), beginPath: vi.fn(),
  };
  const draw = (layers: ScalarLayer[]) => drawHydrationGaps(ctx as unknown as CanvasRenderingContext2D,
    layers, points, { x: 12, y: 1, scale: 2 }, 0.6);
  draw([{ ...l, domain: 'minerals' }]);
  expect(ctx.stroke).not.toHaveBeenCalled();
  draw([l]);
  expect(ctx.moveTo.mock.calls).toEqual([[7, 2], [17, 2], [9, 2], [19, 2]]);
  expect(ctx.lineTo.mock.calls).toEqual([[17, 12], [7, 12], [19, 12], [9, 12]]);
  expect(ctx.stroke).toHaveBeenCalledTimes(4);
  expect(ctx.restore).toHaveBeenCalledOnce();
});

it('distinguishes every point outcome and lists all bands by point index', async () => {
  const props = { layers: [layer()], points, selected: null as number | null };
  const { rerender } = render(HydrationDetails, { props });
  expect(screen.getByText(/Select a point/)).toBeVisible();
  expect(screen.getByText(/not screened for cosmic rays at 1 of 6/)).toBeVisible();
  expect(screen.getByText(/Not assessed or not measured/)).toBeVisible();
  for (const [i, line] of [
    'O-H not assessed. Rising baseline', 'O-H not measured. Too few channels', 'No O-H band detected',
    'Below display threshold', 'O-H detected', 'O-H not measured elsewhere',
  ].entries()) {
    await rerender({ ...props, selected: points[i].index });
    const panel = screen.getByRole('region', { name: 'Live O-H fit' });
    expect(panel).toHaveTextContent(line);
    expect(panel).toHaveTextContent('Point ' + points[i].index);
    if (i === 3 || i === 4) expect(panel).toHaveTextContent('3250.5 cm⁻¹ · SNR 2.58 · FWHM 60.4');
    if (i === 4) expect(panel).toHaveTextContent('3400.0 cm⁻¹ · SNR 12.00');
    if (i === 5) expect(panel).toHaveTextContent('Too few channels at 3600');
  }
  await rerender({ ...props, layers: [layer([results[4]])], selected: 12 });
  expect(screen.queryByText(/not screened|Not assessed or not measured/)).toBeNull();
  await rerender({ ...props, layers: [] });
  expect(screen.queryByRole('region', { name: 'Live O-H fit' })).toBeNull();
});

it('draws the two gaps on the selected domain when no point has a detected band', async () => {
  const ctx = {
    fillRect: vi.fn(), clearRect: vi.fn(), scale: vi.fn(), save: vi.fn(), restore: vi.fn(),
    moveTo: vi.fn(), lineTo: vi.fn(), stroke: vi.fn(), beginPath: vi.fn(),
  };
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(ctx as unknown as CanvasRenderingContext2D);
  vi.spyOn(BaseImageRenderer.prototype, 'draw').mockImplementation(() => {});
  vi.spyOn(DataLayerRenderer.prototype, 'drawRingsDirect').mockImplementation(() => {});
  vi.spyOn(OverlayRenderer.prototype, 'draw').mockImplementation(() => {});
  const current = { ...layer(results.slice(0, 4)), colormap: { type: 'sequential' as const, name: 'viridis', range: [0, 10] as [number, number] } };
  try {
    render(MapCanvas, { props: {
      scanId: 'sample', geometryMode: 'ring', showPointPositions: false,
      pointSet: { scan_id: 'sample', points: points.slice(0, 4), voronoi: null, source: 'sherloc', coordinate_source: 'aci_pixel' },
      layers: [current], displayMode: { type: 'domain', domain: 'hydration' },
    } });
    await waitFor(() => expect(ctx.stroke).toHaveBeenCalledTimes(4));
  } finally {
    vi.restoreAllMocks();
  }
});

it('distinguishes class, domain and unrelated layers for the same point', () => {
  const gaps = layer([results[1]]);
  const layers = [{ ...gaps, domain: 'organics' }, { ...gaps, class_id: 'OH_stretch' }, layer([results[4]])];
  render(HydrationDetails, { props: { layers, points, selected: 12 } });
  expect(screen.getByText('O-H detected')).toBeVisible();
  expect(screen.queryByText(/Too few channels/)).toBeNull();
});

it('keeps the loaded-value test for stored and non-hydration layers', () => {
  const l = layer([]);
  const empty = { uncertainty: null, metadata: {}, value: null, status: 'measured' as const };
  expect(hasMapValues({ ...l, values: [empty] })).toBe(false);
  expect(hasMapValues({ ...l, values: [{ ...empty, value: 10 }] })).toBe(true);
  expect(hasMapValues({ ...l, values: [{ ...empty, value: 2, status: 'below_threshold' }] })).toBe(false);
});

it('limits drawing to available point positions', () => {
  const ctx = {
    save: vi.fn(), restore: vi.fn(), moveTo: vi.fn(), lineTo: vi.fn(), stroke: vi.fn(), beginPath: vi.fn(),
    globalAlpha: 1, lineWidth: 0, strokeStyle: '',
  };
  drawHydrationGaps(ctx as unknown as CanvasRenderingContext2D, [layer()], points.slice(0, 1), { x: 0, y: 0, scale: 1 }, .65);
  expect(ctx.stroke).toHaveBeenCalledTimes(2);
  expect(ctx.strokeStyle).toBe('#ffbf36');
  expect(ctx.lineWidth).toBeGreaterThanOrEqual(2);
  expect(ctx.globalAlpha).toBe(.65);
});

it('identifies the selected unscreened point in a partly screened scan', async () => {
  const props = { layers: [layer()], points, selected: 35 };
  const { rerender } = render(HydrationDetails, { props });
  expect(screen.getByText(/Selected point · unscreened/)).toBeVisible();
  await rerender({ ...props, selected: 46 });
  expect(screen.queryByText(/Selected point · unscreened/)).toBeNull();
  await rerender({ ...props, layers: [layer([results[2]])], selected: 12 });
  expect(screen.getByText(/not screened for cosmic rays at 1 of 1/)).toBeVisible();
  expect(screen.queryByText(/Selected point · unscreened/)).toBeNull();
});

it('does not round a weak band up to the display threshold', () => {
  const weak = { ...results[3], peaks: [{ ...band, snr: 2.9999 }] };
  render(HydrationDetails, { props: { layers: [layer([weak])], points, selected: 12 } });
  expect(screen.getByText(/Below display threshold/)).toBeVisible();
  expect(screen.getByText(/SNR < 3/)).toBeVisible();
});
