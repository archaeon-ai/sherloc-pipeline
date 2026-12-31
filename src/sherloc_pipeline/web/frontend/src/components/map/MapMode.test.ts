// Frontend component tests for Map Mode fit-result recovery on terminal
// WebSocket statuses.
//
// Issue #6 — map-mode fitting stalls on some scans. Fitting streams its
// per-point results and never persists them, so a frame the socket does
// not deliver exists only in the server's retention store. Completion
// already pulled those back; failure and cancellation did not, which lost
// valid measurements in two real cases:
//
//   * cancel — the socket closes as soon as the cancel is acknowledged,
//     so any point frame not forwarded by then is dropped; and
//   * failure after a reconnect that outran the bounded replay buffer,
//     which leaves a hole nothing else fills.
//
// Both leave map points blank as though they were never measured. These
// tests drive the WS handlers MapMode installs and assert the retained
// results are fetched and ingested for every terminal status.
//
// The server holds a cancel acknowledgement until the fitting thread has
// stopped, so by the time `onCancelled` fires the retention store is
// complete. When it could not wait that long it says so on the frame
// (`results_final: false`), and the UI has to pass that on rather than
// presenting a possibly short map as the whole measurement.

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, fireEvent, screen, waitFor, within } from '@testing-library/svelte';
import { get } from 'svelte/store';
import MapMode from './MapMode.svelte';
import * as api from '../../lib/api';
import { accessMode } from '../../lib/stores';
import {
  mapDisplayMode,
  mapFitJob,
  mapLayers,
  mapLogEntries,
  mapPointSet,
  mapScanId,
  resetMapState,
} from '../../lib/stores/mapStore';
import type { MapWSHandlers } from '../../lib/mapWebSocket';
import type {
  MapJobFitPoint,
  MapJobResults,
  WSJobCancelled,
  WSPointFitted,
} from '../../lib/types/map';
import type { ScanDetailResponse } from '../../lib/types';

const SCAN_ID = 'ae5578c9-5a91-41c9-8431-190117be23b4';
const JOB_ID = 'job-6-terminal-recovery';
const AVAILABLE_LAYERS = {
  sherloc: {
    minerals: { n_detections: 1, classes: ['olivine'] },
  },
};

// Hoisted so the (hoisted) vi.mock factory can reach it — the factory runs
// while MapMode's own imports are resolving, before this module's body.
const wsMock = vi.hoisted(() => ({
  handlers: null as MapWSHandlers | null,
  closed: false,
}));

vi.mock('../../lib/mapWebSocket', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../lib/mapWebSocket')>();
  return {
    ...actual,
    // Stands in for the real socket: jsdom has no WebSocket server, and
    // the behaviour under test is what MapMode does with the frames, not
    // how they arrive.
    MapWebSocket: class {
      constructor(_url: string, handlers: MapWSHandlers) {
        wsMock.handlers = handlers;
      }
      sendCancel(): boolean {
        return true;
      }
      close(): void {
        wsMock.closed = true;
      }
      get isReconnecting(): boolean {
        return false;
      }
    },
  };
});

/** One fitted point carrying a single identified mineral peak. */
function fitPoint(pointIndex: number, snr: number): MapJobFitPoint {
  return {
    point_index: pointIndex,
    x: pointIndex * 10,
    y: 0,
    results: {
      minerals: {
        status: 'measured',
        peaks: [{ center_cm1: 1088, snr, assignment: 'hi-carb' }],
      },
    },
  };
}

function pointFrame(pointIndex: number, snr: number, seq: number): WSPointFitted {
  return { type: 'point_fitted', seq, ...fitPoint(pointIndex, snr) } as WSPointFitted;
}

/**
 * The terminal cancel frame. `resultsFinal` false is the degraded case:
 * the server gave up waiting for the fitting thread to stop.
 */
function cancelFrame(resultsFinal = true): WSJobCancelled {
  return {
    type: 'cancelled',
    seq: 5,
    job_id: JOB_ID,
    fitted: 1,
    total: 3,
    results_final: resultsFinal,
  };
}

function retained(points: MapJobFitPoint[], truncated = false): MapJobResults {
  return {
    job_id: JOB_ID,
    status: 'cancelled',
    fitted: points.length,
    total: 3,
    truncated,
    points,
  };
}

/** The `hi-carb` class layer MapMode builds for a minerals fit. */
function hiCarbValues() {
  const layer = get(mapLayers).find(
    (l) => l.domain === 'minerals' && l.class_id === 'hi-carb',
  );
  expect(layer, 'minerals/hi-carb layer').toBeDefined();
  return layer!.values;
}

/**
 * Render Map Mode, start a minerals fit, and hand back the WS handlers
 * MapMode installed.
 */
async function startFit(): Promise<MapWSHandlers> {
  render(MapMode, { props: { scanId: SCAN_ID } });
  // onMount resolves the ACI fetch, the scan label and the layer metadata
  // before the point set exists — the fit needs the point set.
  await waitFor(() => expect(screen.getByText('3 points')).toBeInTheDocument());

  await fireEvent.click(screen.getByText('Start Fitting'));
  await waitFor(() => expect(wsMock.handlers).not.toBeNull());
  return wsMock.handlers!;
}

beforeEach(() => {
  vi.restoreAllMocks();
  wsMock.handlers = null;
  wsMock.closed = false;
  accessMode.set('internal');
  resetMapState();

  // jsdom has no 2D context; MapCanvas already no-ops on a null one, but
  // the stub keeps the "not implemented" noise out of the test output.
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
  // Nothing here decodes an image; the failure path leaves aciImage null
  // and MapCanvas renders its placeholder.
  vi.spyOn(api, 'fetchAciImage').mockRejectedValue(new Error('no ACI in jsdom'));
  vi.spyOn(console, 'error').mockImplementation(() => {});
  vi.spyOn(console, 'warn').mockImplementation(() => {});
  vi.spyOn(api, 'getScan').mockResolvedValue({
    scan: { target: 'Test', sol_number: 1000, scan_name: 'test_scan' },
  } as unknown as ScanDetailResponse);
  vi.spyOn(api, 'getMapLayers').mockResolvedValue({
    coordinate_source: 'aci_pixel',
    point_set: {
      points: [
        { index: 0, x: 0, y: 0 },
        { index: 1, x: 10, y: 0 },
        { index: 2, x: 20, y: 0 },
      ],
      voronoi: null,
    },
    base_images: [],
    available_layers: AVAILABLE_LAYERS,
  });
  vi.spyOn(api, 'startMapFit').mockResolvedValue({
    job_id: JOB_ID,
    n_points: 3,
    ws_url: `/api/map/ws/${JOB_ID}`,
  });
});

afterEach(() => {
  resetMapState();
});

it('starts status polling as soon as the socket hands off', async () => {
  vi.spyOn(api, 'getMapJobStatus').mockResolvedValue({
    job_id: JOB_ID, status: 'running', fitted: 0, total: 3, results_available: false,
  });
  const handlers = await startFit();
  handlers.onDisconnect();

  await waitFor(() => expect(api.getMapJobStatus).toHaveBeenCalledWith(JOB_ID));
  expect(get(mapLogEntries)).toContain('Fit stream disconnected — falling back to status polling.');
});

it('starts public map jobs with polling without opening a WebSocket', async () => {
  accessMode.set('public');
  vi.spyOn(api, 'getMapJobStatus').mockResolvedValue({
    job_id: JOB_ID, status: 'running', fitted: 0, total: 3, results_available: false,
  });
  render(MapMode, { props: { scanId: SCAN_ID } });
  await waitFor(() => expect(screen.getByText('3 points')).toBeInTheDocument());
  await fireEvent.click(screen.getByText('Start Fitting'));

  await waitFor(() => expect(api.getMapJobStatus).toHaveBeenCalledWith(JOB_ID));
  expect(wsMock.handlers).toBeNull();
  await waitFor(() => expect(get(mapFitJob)?.status).toBe('running'));
  expect(get(mapLogEntries)).not.toContain('Fit stream disconnected — falling back to status polling.');
});

describe('MapMode — persisted display mode initialization (issue #37)', () => {
  it('mounts when a class selection was retained from an earlier visit', () => {
    mapDisplayMode.set({
      type: 'class',
      domain: 'minerals',
      class_id: 'olivine',
    });
    mapScanId.set(SCAN_ID);
    mapPointSet.set({
      scan_id: SCAN_ID,
      source: 'sherloc',
      coordinate_source: 'aci_pixel',
      points: [{ index: 0, x: 0, y: 0 }],
      voronoi: null,
    });

    expect(() => render(MapMode, { props: { scanId: SCAN_ID } })).not.toThrow();
  });

  it('loads layer data after metadata is initialized and a class is selected', async () => {
    const getMapData = vi.spyOn(api, 'getMapData').mockResolvedValue({ points: [] });

    render(MapMode, { props: { scanId: SCAN_ID } });
    await waitFor(() =>
      expect(get(mapLayers).some((layer) => layer.class_id === 'olivine')).toBe(true),
    );

    mapDisplayMode.set({
      type: 'class',
      domain: 'minerals',
      class_id: 'olivine',
    });

    await waitFor(() =>
      expect(getMapData).toHaveBeenCalledWith(SCAN_ID, 'minerals', 'snr', 'olivine'),
    );
  });
});

describe('applying classification windows', () => {
  async function openEditorWithPeak(center: number) {
    const handlers = await startFit();
    const frame = pointFrame(0, 12, 1);
    frame.results.minerals.peaks[0].center_cm1 = center;
    handlers.onPointFitted(frame);
    await fireEvent.click(screen.getByText('Classification'));
  }

  it('puts a 980 cm⁻¹ peak on the pyroxene layer', async () => {
    await openEditorWithPeak(980);
    await fireEvent.click(screen.getByRole('button', { name: 'Apply' }));
    const pyroxene = get(mapLayers).find((layer) => layer.class_id === 'pyroxene');
    expect(pyroxene?.values[0].value).toBe(12);
  });

  it('labels and sorts layers by their edited centers', async () => {
    await openEditorWithPeak(1088);
    const row = screen.getByRole('row', { name: /olivine/ });
    await fireEvent.input(within(row).getAllByRole('spinbutton')[0], { target: { value: '1200' } });
    await fireEvent.click(screen.getByRole('button', { name: 'Apply' }));
    const minerals = get(mapLayers).filter((layer) => layer.domain === 'minerals' && layer.class_id);
    expect(minerals.at(-1)?.label).toBe('olivine ~1200 cm⁻¹');
  });
});

describe('MapMode — recovering results on terminal fit statuses (issue #6)', () => {
  it('recovers retained results when the job is cancelled', async () => {
    const results = vi
      .spyOn(api, 'getMapJobResults')
      .mockResolvedValue(retained([fitPoint(0, 12), fitPoint(1, 8), fitPoint(2, 9)]));

    const handlers = await startFit();

    // One point streamed; the other two were retained server-side but
    // never reached this client before the socket closed.
    handlers.onPointFitted(pointFrame(0, 12, 1));
    handlers.onCancelled(cancelFrame());

    await waitFor(() => expect(results).toHaveBeenCalledWith(JOB_ID));
    await waitFor(() => expect(hiCarbValues()[2].status).toBe('measured'));

    const values = hiCarbValues();
    expect(values.map((v) => v.value)).toEqual([12, 8, 9]);
    expect(get(mapFitJob)?.status).toBe('cancelled');
    expect(get(mapFitJob)?.fitted).toBe(3);
    expect(get(mapLogEntries)).toContain(
      'Recovered 2 results the fit stream did not deliver.',
    );
  });

  it('says so when the server could not wait for the fit to wind down', async () => {
    vi.spyOn(api, 'getMapJobResults').mockResolvedValue(
      retained([fitPoint(0, 12), fitPoint(1, 8)]),
    );

    const handlers = await startFit();
    handlers.onPointFitted(pointFrame(0, 12, 1));
    // The fitting thread had not stopped when the server gave up holding
    // the acknowledgement, so the point it was on may never be retained.
    handlers.onCancelled(cancelFrame(false));

    await waitFor(() =>
      expect(get(mapLogEntries)).toContain(
        'The fit had not finished winding down when its results were read — the point it was working on may be missing from the map.',
      ),
    );
    // Recovery still runs: what the server did retain is still valid.
    await waitFor(() => expect(hiCarbValues()[1].status).toBe('measured'));
    expect(get(mapFitJob)?.status).toBe('cancelled');
  });

  it('stays quiet when the cancel waited for the fit to wind down', async () => {
    vi.spyOn(api, 'getMapJobResults').mockResolvedValue(
      retained([fitPoint(0, 12), fitPoint(1, 8), fitPoint(2, 9)]),
    );

    const handlers = await startFit();
    handlers.onPointFitted(pointFrame(0, 12, 1));
    handlers.onCancelled(cancelFrame());

    await waitFor(() => expect(hiCarbValues()[2].status).toBe('measured'));
    expect(get(mapLogEntries).join('\n')).not.toContain('finished winding down');
  });

  it('recovers retained results when the job fails', async () => {
    const results = vi
      .spyOn(api, 'getMapJobResults')
      .mockResolvedValue(retained([fitPoint(0, 12), fitPoint(1, 8)]));

    const handlers = await startFit();

    // Point 1 was lost: the reconnect resumed past the replay buffer's
    // oldest retained frame, and then the job failed.
    handlers.onPointFitted(pointFrame(0, 12, 1));
    handlers.onFailed({ type: 'job_failed', seq: 9, error: 'fit worker died' });

    await waitFor(() => expect(results).toHaveBeenCalledWith(JOB_ID));
    await waitFor(() => expect(hiCarbValues()[1].status).toBe('measured'));

    expect(hiCarbValues()[1].value).toBe(8);
    expect(get(mapFitJob)?.status).toBe('failed');
    expect(get(mapLogEntries)).toContain('ERROR: fit worker died');
    expect(get(mapLogEntries)).toContain(
      'Recovered 1 result the fit stream did not deliver.',
    );
  });

  it('says so when the server no longer holds the results of a cancelled job', async () => {
    const results = vi
      .spyOn(api, 'getMapJobResults')
      .mockRejectedValue(Object.assign(new Error('Job not found'), { status: 404 }));

    const handlers = await startFit();
    handlers.onPointFitted(pointFrame(0, 12, 1));
    handlers.onCancelled(cancelFrame());

    await waitFor(() => expect(results).toHaveBeenCalledWith(JOB_ID));
    await waitFor(() =>
      expect(get(mapLogEntries)).toContain(
        'Could not recover the results the fit stream did not deliver — the server no longer holds them. Re-run the fit to see the full map.',
      ),
    );
    // The point that did arrive is kept — recovery failing is not a reason
    // to discard a measurement this client already holds.
    expect(hiCarbValues()[0].value).toBe(12);
    expect(get(mapFitJob)?.status).toBe('cancelled');
  });

  it('reports a truncated retention store on cancellation', async () => {
    vi.spyOn(api, 'getMapJobResults').mockResolvedValue(
      retained([fitPoint(0, 12), fitPoint(1, 8)], true),
    );

    const handlers = await startFit();
    handlers.onPointFitted(pointFrame(0, 12, 1));
    handlers.onCancelled(cancelFrame());

    await waitFor(() =>
      expect(get(mapLogEntries)).toContain(
        'The server could not retain every point of this fit — the map may be incomplete. Re-run the fit to fill it in.',
      ),
    );
  });

  it('skips the request when completion delivered every point', async () => {
    const results = vi.spyOn(api, 'getMapJobResults').mockResolvedValue(retained([]));

    const handlers = await startFit();
    handlers.onPointFitted(pointFrame(0, 12, 1));
    handlers.onPointFitted(pointFrame(1, 8, 2));
    handlers.onPointFitted(pointFrame(2, 9, 3));
    handlers.onComplete({
      type: 'job_complete',
      seq: 4,
      summary: { total_points: 3, detections: {}, elapsed_s: 1 },
    });

    await waitFor(() => expect(get(mapFitJob)?.status).toBe('complete'));
    expect(results).not.toHaveBeenCalled();
    expect(hiCarbValues().map((v) => v.value)).toEqual([12, 8, 9]);
  });

  it('recovers when completion reports more points than arrived', async () => {
    const results = vi
      .spyOn(api, 'getMapJobResults')
      .mockResolvedValue(retained([fitPoint(0, 12), fitPoint(1, 8), fitPoint(2, 9)]));

    const handlers = await startFit();
    handlers.onPointFitted(pointFrame(0, 12, 1));
    handlers.onComplete({
      type: 'job_complete',
      seq: 4,
      summary: { total_points: 3, detections: {}, elapsed_s: 1 },
    });

    await waitFor(() => expect(results).toHaveBeenCalledWith(JOB_ID));
    await waitFor(() => expect(hiCarbValues()[2].status).toBe('measured'));
    expect(get(mapFitJob)?.status).toBe('complete');
  });
});

it('keeps hydration coverage and weak bands through classification and reset', async () => {
  render(MapMode, { props: { scanId: SCAN_ID } });
  await screen.findByText('3 points');
  await fireEvent.click(screen.getByLabelText('Hydration'));
  await fireEvent.click(screen.getByText('Start Fitting'));
  await waitFor(() => expect(wsMock.handlers).not.toBeNull());
  for (const [i, status] of ['not_assessed', 'not_measured', 'below_threshold'].entries()) {
    const frame = pointFrame(i, 8, i + 1);
    frame.results.hydration = {
      status, screened: i !== 1,
      peaks: i === 2 ? [{ center_cm1: 3400, assignment: 'OH_stretch', snr: 2.5 }] : [],
      reason: i === 0 ? 'Rising baseline' : undefined,
    };
    wsMock.handlers!.onPointFitted(frame);
  }
  function check() {
    const values = get(mapLayers).find(l => l.domain === 'hydration' && l.class_id === null)?.values;
    expect(values?.map(v => v.status)).toEqual(['not_assessed', 'not_measured', 'below_threshold']);
    expect(values?.[0].hydration?.reason).toBe('Rising baseline');
    expect(values?.[2].hydration?.peaks[0].snr).toBe(2.5);
    expect(screen.getByText(/not screened for cosmic rays at 1 of 3/)).toBeVisible();
  }
  await waitFor(check);
  await fireEvent.click(screen.getByText('Classification'));
  const row = screen.getByRole('row', { name: /olivine/ });
  await fireEvent.input(within(row).getAllByRole('spinbutton')[0], { target: { value: '830' } });
  await fireEvent.click(screen.getByRole('button', { name: 'Apply' }));
  check();
  await fireEvent.click(screen.getByRole('button', { name: 'Reset' }));
  check();
});

it('starts a new live map without replaying a prior point from its classification cache', async () => {
  render(MapMode, { props: { scanId: SCAN_ID } });
  await screen.findByText('3 points');
  await fireEvent.click(screen.getByLabelText('Hydration'));
  await fireEvent.click(screen.getByText('Start Fitting'));
  await waitFor(() => expect(wsMock.handlers).not.toBeNull());
  const first = wsMock.handlers!;
  for (const i of [0, 1, 2]) {
    const frame = pointFrame(i, 8, i + 1);
    frame.results.hydration = { status: 'not_measured', screened: true, peaks: [], reason: 'Too few channels' };
    first.onPointFitted(frame);
  }
  first.onComplete({ type: 'job_complete', seq: 4, summary: { total_points: 3, detections: {}, elapsed_s: 1 } });
  await screen.findByText(/Not assessed or not measured/);
  await fireEvent.click(screen.getByText('Start Fitting'));
  await waitFor(() => expect(wsMock.handlers).not.toBe(first));
  const second = wsMock.handlers!;
  const next = pointFrame(0, 18, 1);
  next.results.hydration = {
    status: 'measured', peaks: [{ center_cm1: 3470, assignment: 'OH_stretch', snr: 11 }], screened: true,
  };
  second.onPointFitted(next);
  await fireEvent.click(screen.getByText('Classification'));
  await fireEvent.click(screen.getByRole('button', { name: 'Apply' }));
  const values = get(mapLayers).find(l => l.domain === 'hydration' && l.class_id === null)?.values;
  expect(values?.map(v => v.status)).toEqual(['measured', 'missing', 'missing']);
  expect(screen.queryByText(/Not assessed or not measured/)).toBeNull();
});

it('keeps a mineral result off unrelated class layers', async () => {
  const handlers = await startFit();
  handlers.onPointFitted(pointFrame(0, 17, 1));
  await waitFor(() => expect(hiCarbValues()[0].value).toBe(17));
  const unrelated = get(mapLayers).find(l => l.domain === 'minerals' && l.class_id === 'olivine');
  expect(unrelated?.values[0].status).toBe('missing');
  expect(unrelated?.values[0].value).toBeNull();
});

it('keeps the point status on mineral and organic layers even when a weak SNR rounds up', async () => {
  render(MapMode, { props: { scanId: SCAN_ID } });
  await screen.findByText('3 points');
  await fireEvent.click(screen.getByLabelText('Organics'));
  await fireEvent.click(screen.getByText('Start Fitting'));
  await waitFor(() => expect(wsMock.handlers).not.toBeNull());
  for (const [i, status] of ['below_threshold', 'measured'].entries()) {
    // The server assigns status before rounding the SNR shown on the map.
    const frame = pointFrame(i, 3, i + 1);
    frame.results.minerals.status = status;
    frame.results.organics = {
      status, peaks: [{ center_cm1: 1360, snr: 3, assignment: 'D_band' }],
    };
    wsMock.handlers!.onPointFitted(frame);
  }
  await waitFor(() => {
    for (const [domain, name] of [['minerals', 'hi-carb'], ['organics', 'D_band']]) {
      for (const id of [null, name]) {
        const values = get(mapLayers).find(l => l.domain === domain && l.class_id === id)?.values;
        expect(values?.[0]).toMatchObject({ status: 'below_threshold', value: 3 });
        expect(values?.[1]).toMatchObject({ status: 'measured', value: 3 });
      }
    }
  });
});

it('judges each mineral and organic band by itself, with and without a classification', async () => {
  render(MapMode, { props: { scanId: SCAN_ID } });
  await screen.findByText('3 points');
  await fireEvent.click(screen.getByLabelText('Organics'));
  await fireEvent.click(screen.getByText('Start Fitting'));
  await waitFor(() => expect(wsMock.handlers).not.toBeNull());
  const weak = { below_threshold: true };
  const organics = [
    // One strong band beside a weak one, a weak one that rounds up, no band left.
    { status: 'measured', peaks: [{ center_cm1: 1350, snr: 2.5, assignment: 'D_band', ...weak },
      { center_cm1: 1600, snr: 8, assignment: 'G_band' }] },
    { status: 'below_threshold', peaks: [{ center_cm1: 1600, snr: 3, assignment: 'G_band', ...weak }] },
    { status: 'below_threshold', peaks: [] },
  ];
  const minerals = [
    // Two bands of one class: the one that reached the threshold is shown.
    { status: 'measured', peaks: [{ center_cm1: 1085, snr: 3, assignment: 'hi-carb', ...weak },
      { center_cm1: 1095, snr: 6, assignment: 'hi-carb' }] },
    { status: 'below_threshold', peaks: [{ center_cm1: 1085, snr: 3, assignment: 'hi-carb', ...weak }] },
    { status: 'below_threshold', peaks: [] },
  ];
  for (const i of [0, 1, 2]) {
    const frame = pointFrame(i, 3, i + 1);
    frame.results = { minerals: minerals[i], organics: organics[i] };
    wsMock.handlers!.onPointFitted(frame);
  }
  const layer = (domain: string, name: string | null) => get(mapLayers)
    .find(l => l.domain === domain && l.class_id === name)!.values.map(v => [v.status, v.value]);
  const low = 'below_threshold';
  function check() {
    expect(layer('organics', null)).toEqual([['measured', 8], [low, 3], [low, null]]);
    expect(layer('organics', 'D_band')).toEqual([[low, 2.5], [low, null], [low, null]]);
    expect(layer('organics', 'G_band')).toEqual([['measured', 8], [low, 3], [low, null]]);
    expect(layer('minerals', null)).toEqual([['measured', 6], [low, 3], [low, null]]);
    expect(layer('minerals', 'hi-carb')).toEqual([['measured', 6], [low, 3], [low, null]]);
  }
  await waitFor(check);
  await fireEvent.click(screen.getByText('Classification'));
  const snr = (name: RegExp) =>
    within(screen.getByRole('row', { name })).getAllByRole('spinbutton').at(-1)!;
  for (const name of [/D_band|D Band/, /G_band|G Band/])
    await fireEvent.input(snr(name), { target: { value: '3' } });
  await fireEvent.click(screen.getByRole('button', { name: 'Apply' }));
  check();
  // A lower limit chosen by the user counts the weak bands.
  for (const name of [/D_band|D Band/, /G_band|G Band/])
    await fireEvent.input(snr(name), { target: { value: '2' } });
  await fireEvent.click(screen.getByRole('button', { name: 'Apply' }));
  expect(layer('organics', 'D_band')[0]).toEqual(['measured', 2.5]);
  expect(layer('organics', 'G_band')[1]).toEqual(['measured', 3]);
  await fireEvent.click(screen.getByRole('button', { name: 'Reset' }));
  check();
});

it('does not let a strong unidentified band raise a weak identified one on the domain layer', async () => {
  render(MapMode, { props: { scanId: SCAN_ID } });
  await screen.findByText('3 points');
  await fireEvent.click(screen.getByLabelText('Organics'));
  await fireEvent.click(screen.getByText('Start Fitting'));
  await waitFor(() => expect(wsMock.handlers).not.toBeNull());
  const other = { center_cm1: 1475, snr: 3.8, assignment: 'unidentified' };
  const weakG = { center_cm1: 1529, snr: 2.6, assignment: 'G_band', below_threshold: true };
  for (const [i, peaks] of [[other, weakG], [other, { center_cm1: 1350, snr: 5, assignment: 'D_band' }, weakG],
    [other]].entries()) {
    const frame = pointFrame(i, 3, i + 1);
    frame.results = { organics: { status: 'measured', peaks } };
    wsMock.handlers!.onPointFitted(frame);
  }
  await waitFor(() => expect(get(mapLayers)
    .find(l => l.domain === 'organics' && l.class_id === null)!.values.map(v => [v.status, v.value]))
    .toEqual([['below_threshold', 2.6], ['measured', 5], ['measured', null]]));
});
