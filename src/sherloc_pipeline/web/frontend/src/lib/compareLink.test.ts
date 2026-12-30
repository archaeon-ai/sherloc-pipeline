import { beforeEach, expect, it, vi } from 'vitest';
import { getComparisonScan, getScans } from './api';
import { createAuth0Client } from '@auth0/auth0-spa-js';
import { _resetForTests, bootstrapAuth, safeReturnTo } from './auth';
import {
  comparisonHref, mapSelection, parseComparisonLink, resolveComparisonLink, workbenchSelection,
  type LinkItem,
} from './compareLink';
import type { ComparisonScan } from './compareTypes';
import type { ScanListItem, ScanListResponse } from './types';

vi.mock('@auth0/auth0-spa-js', () => ({ createAuth0Client: vi.fn() }));
vi.mock('./api', () => ({ getScans: vi.fn(), getComparisonScan: vi.fn() }));

const id = '00000000-0000-0000-0000-000000000011';
const name = 'Synthetic + A&B 10%';
const identity = { scan_name: name, sol: 9000 };
const scan = { id, scan_name: name, sol_number: 9000 } as ScanListItem;
const detail = { scan, points: [0,4,9].map(point_index => ({ point_index })) } as ComparisonScan;
const signal = new AbortController().signal;
const encoded = (items: unknown) => '#/compare?' + new URLSearchParams({ v: '1', items: JSON.stringify(items) });

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(getComparisonScan).mockResolvedValue(detail);
});

it('round-trips plus, ampersand, percent, point zero and local login return', () => {
  const choices: LinkItem[] = [
    { ...identity, point: 0 }, { id, as: 'each', points: [9,0,4] },
    { ...identity, as: 'subset', points: [0], method: 'trim_mean', trim_pct: 0 },
    { id, as: 'scan', method: 'median' },
  ];
  const href = comparisonHref(choices);
  expect(href).toContain('%2B');
  expect(href).toContain('%26');
  expect(href).toContain('%25');
  expect(parseComparisonLink(href)).toEqual(choices);
  expect(safeReturnTo('/' + href)).toBe('/' + href);
  expect(safeReturnTo('//other.example.org/' + href)).toBe('/');
});

it.each([
  '', '#/compare?', '#/compare?v=1', '#/compare?v=1&items=%',
  encoded([]), encoded(1), encoded([null]), encoded([{ ...identity }]),
  encoded([{ ...identity, point: '0' }]), encoded([{ ...identity, point: -1 }]),
  encoded([{ ...identity, point: 0, points: [0], as: 'each' }]),
  encoded([{ id, point: 1, scan_name: name, sol: 9000 }]), encoded([{ id: 'no', point: 1 }]),
  encoded([{ ...identity, point: 1, host: 'example.org' }]),
  encoded([{ ...identity, as: 'each', points: [] }]), encoded([{ id, as: 'subset', points: [4,4] }]),
  encoded([{ id, points: [0] }]), encoded([{ id, point: 0, method: 'mean' }]),
  encoded([{ id, as: 'each', points: [0], method: 'median' }]),
  encoded([{ id, as: 'scan', method: 'invalid' }]),
  encoded([{ id, as: 'scan', method: 'mean', trim_pct: 0 }]),
  encoded([{ id, as: 'scan', trim_pct: 0.5 }]),
  encoded([{ ...identity, sol: 2 ** 53, point: 0 }]),
  encoded(Array(33).fill({ id, point: 0 })),
  encoded([{ scan_name: 'x'.repeat(8192), sol: 0, point: 0 }]),
  encoded([{ id, point: 0 }]) + '&v=1',
  encoded([{ id, point: 0 }]) + '&items=%5B%5D',
  encoded([{ id, point: 0 }]) + '&unknown=a',
  encoded([{ id, point: 0 }]).replace('v=1', 'v=2'),
])('rejects invalid launch %# before lookup', hash => {
  expect(() => parseComparisonLink(hash)).toThrow();
  expect(getScans).not.toHaveBeenCalled();
  expect(getComparisonScan).not.toHaveBeenCalled();
});

it('publishes only eligible R1 selections and explicit Map points', () => {
  expect(workbenchSelection(id, 'R1', { mode: 'point', indices: [0] }, 'mean')).toEqual([{ id, point: 0 }]);
  expect(workbenchSelection(id, 'R1', { mode: 'average', indices: [] }, 'trim_mean'))
    .toEqual([{ id, as: 'scan', method: 'trim_mean' }]);
  const indices = [9,0,4];
  const subset = workbenchSelection(id, 'R1', { mode: 'subset', indices }, 'trim_mean', 0);
  indices.reverse();
  expect(subset).toEqual([{ id, as: 'subset', points: [9,0,4], method: 'trim_mean', trim_pct: 0 }]);
  expect(workbenchSelection(id, 'R123', { mode: 'point', indices: [0] }, 'mean')).toEqual([]);
  expect(mapSelection(id, 'single_point', 0)).toEqual([{ id, point: 0 }]);
  expect(mapSelection(id, 'single_point', null)).toEqual([]);
  expect(mapSelection(id, 'class_average', 0)).toEqual([]);
  expect(comparisonHref([{ id: 'missing', point: 0 }])).toBe('#/compare');
  expect(comparisonHref([])).toBe('#/compare');
});

it('requires a choice even for a duplicate beyond the first 200 exact matches', async () => {
  const initial = Array.from({ length: 200 }, (_,i) => ({ ...scan, id: 'scan-' + i }));
  vi.mocked(getScans).mockResolvedValueOnce({ total: 201, scans: initial } as ScanListResponse)
    .mockResolvedValueOnce({ total: 201, scans: [scan] } as ScanListResponse);
  const item = { ...identity, point: 0 };
  const response = await resolveComparisonLink(item, signal);
  expect(getScans).toHaveBeenLastCalledWith({ ...identity, offset: 200, limit: 200 }, signal);
  expect(response).toEqual({ matches: [...initial, scan] });
  expect(getComparisonScan).not.toHaveBeenCalled();
  expect(await resolveComparisonLink(item, signal, id)).toMatchObject({
    pending: { scan, indices: [0], mode: 'each' },
  });
  expect(getComparisonScan).toHaveBeenCalledWith(id, signal);
});

it('uses only visible matches, accepts sparse zero and refuses a hole or changed identity', async () => {
  vi.mocked(getScans).mockResolvedValueOnce({ scans: [], total: 0 } as unknown as ScanListResponse)
    .mockResolvedValue({ scans: [scan], total: 1 } as ScanListResponse);
  await expect(resolveComparisonLink({ ...identity, point: 0 }, signal)).rejects.toThrow(/this tier/);
  expect(getComparisonScan).not.toHaveBeenCalled();
  await expect(resolveComparisonLink({ ...identity, as: 'each', points: [0,2] }, signal)).rejects.toThrow(/2/);
  expect(await resolveComparisonLink({ ...identity, as: 'subset', points: [0], trim_pct: 0.125 }, signal))
    .toMatchObject({ pending: { mode: 'subset', indices: [0], average: { method: 'trim_mean', trim_pct: 0.125 } } });
  await expect(resolveComparisonLink({ ...identity, scan_name: 'changed', point: 4 }, signal))
    .rejects.toThrow(/this tier/);
});

it('restores the original encoded selection after the same-site login callback', async () => {
  const href = comparisonHref([{ ...identity, point: 0 }]);
  const config = {
    auth_mode: 'auth0' as const, auth0_domain: 'login.example.org',
    auth0_client_id: 'example', auth0_audience: 'https://api.example.org', role_claim_uri: null,
  };
  const loginWithRedirect = vi.fn().mockResolvedValue(undefined);
  const handleRedirectCallback = vi.fn().mockResolvedValue({ appState: { returnTo: '/' + href } });
  vi.mocked(createAuth0Client).mockResolvedValue({
    getTokenSilently: vi.fn().mockRejectedValue({ error: 'login_required' }),
    isAuthenticated: vi.fn().mockResolvedValue(false),
    loginWithRedirect, handleRedirectCallback,
  } as never);
  _resetForTests();
  try {
    window.history.replaceState(null, '', '/' + href);
    const session = await bootstrapAuth(config);
    await session.login();
    expect(loginWithRedirect).toHaveBeenCalledWith({ appState: { returnTo: '/' + href } });
    _resetForTests();
    window.history.replaceState(null, '', '/auth/callback?code=example&state=s');
    await bootstrapAuth(config);
    expect(handleRedirectCallback).toHaveBeenCalledOnce();
    expect(window.location.hash).toBe(href);
    expect(parseComparisonLink(window.location.hash)).toEqual([{ ...identity, point: 0 }]);
  } finally {
    _resetForTests();
    window.history.replaceState(null, '', '/');
  }
});
