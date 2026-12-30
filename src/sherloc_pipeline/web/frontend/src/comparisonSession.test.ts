// The whole application with the real API client: nothing of a comparison survives its session.
import { fireEvent, screen, waitFor } from '@testing-library/svelte';
import { get } from 'svelte/store';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';

vi.mock('./lib/auth', () => ({
  bootstrapAuth: async () => ({ isAuthenticated: async () => true }),
  redirectingToLogin: () => false,
  authCallbackError: () => null,
  bootstrapAuthReady: async () => {},
  getSession: () => ({ mode: 'cf-access', showsLoginUi: false, isAuthenticated: async () => true }),
}));
vi.mock('plotly.js-basic-dist-min', () => ({ react: vi.fn(), purge: vi.fn() }));

const scan = {
  id: 's0', target: 'Synthetic rock', sol_number: 9000, scan_name: 'synthetic_detail',
  n_points: 2, scan_type: 'detail', scan_class: 'primary', target_type: 'mars_target',
};
let denied = false;
// Every test loads the whole application anew, which takes seconds on a busy machine.
vi.setConfig({ testTimeout: 30_000 });

function reply(url: string, init?: RequestInit) {
  if (denied) return Response.json({}, { status: 401 });
  if (url.startsWith('/api/config/bootstrap')) return Response.json({ auth: { auth_mode: 'cf-access' } });
  if (url === '/api/config/access-mode') return Response.json({ access_mode: 'internal' });
  if (url === '/api/config') {
    return Response.json({
      access_mode: 'internal', tier: 'team', capabilities: { references: false, comparison: true },
    });
  }
  if (url.startsWith('/api/scans?')) return Response.json({ scans: [scan], total: 1, offset: 0, limit: 50 });
  if (url === '/api/compare/scans/s0') {
    return Response.json({ scan, points: [{ point_index: 0 }, { point_index: 1 }], n_points: 2 });
  }
  if (url === '/api/compare/row') {
    const request = JSON.parse(init!.body as string);
    return Response.json({
      ...request, label: 'curve ' + request.source.point_index, x: [750, 900], y: [6, 8], path: ['norm'],
      warnings: [], axis: { break_before: [] }, y_unit: 'counts', source_digest: 'a', result_digest: 'b',
    });
  }
  return Response.json({}, { status: 404 });
}

beforeEach(() => {
  vi.resetModules();
  denied = false;
  document.body.innerHTML = '<div id="app"></div>';
  window.location.hash = '#/compare';
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  HTMLDialogElement.prototype.close = function () { this.open = false; };
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => reply(url, init)));
});
afterEach(() => { vi.unstubAllGlobals(); });

// One committed row with an undo step, then the picker open again with a visible preview.
async function previewing() {
  await (await import('./main')).default;
  const store = await import('./lib/compareStore');
  await fireEvent.click(await screen.findByRole('button', { name: /Synthetic rock synthetic_detail/ }));
  await fireEvent.click(await screen.findByRole('button', { name: 'Point 0' }));
  await fireEvent.click(screen.getByRole('button', { name: 'Add 1' }));
  await waitFor(() => expect(get(store.comparison).rows).toHaveLength(1));
  await fireEvent.click(screen.getByRole('button', { name: 'Add spectra' }));
  await fireEvent.click(await screen.findByRole('button', { name: /Synthetic rock synthetic_detail/ }));
  await fireEvent.click(await screen.findByRole('button', { name: 'Point 1' }));
  await screen.findByRole('img', { name: 'curve 1' });
  expect(get(store.canUndo)).toBe(true);
  return store;
}

function expectNothingLeft(store: typeof import('./lib/compareStore')) {
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(screen.queryByRole('img', { name: /curve/ })).toBeNull();
  expect(screen.queryByText(/synthetic_detail/)).toBeNull();
  expect(get(store.comparison).rows).toHaveLength(0);
  expect(get(store.canUndo)).toBe(false);
}

it.each([
  ['a search', () => fireEvent.submit(screen.getByLabelText('Target').closest('form')!)],
  ['another preview', () => fireEvent.click(screen.getByRole('button', { name: 'Point 0' }))],
])('leaves nothing on screen when %s is refused the session', async (_, act) => {
  const store = await previewing();
  denied = true;
  await act();
  await waitFor(() => expect(document.getElementById('app')!.innerHTML).toBe(''));
  expectNothingLeft(store);
});

it('leaves nothing in a page kept for the back button, nor after its restoration', async () => {
  const store = await previewing();
  const page = (type: string) => window.dispatchEvent(Object.assign(new Event(type), { persisted: true }));
  page('pagehide');
  await waitFor(() => expectNothingLeft(store));
  page('pageshow');
  expectNothingLeft(store);
});
