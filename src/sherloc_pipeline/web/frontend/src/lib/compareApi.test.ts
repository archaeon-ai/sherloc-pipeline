import { afterEach, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';
import { AuthRequiredError, getComparisonScan, resolveComparisonRow } from './api';
import type { RowRequest } from './compareTypes';
import { appConfig, clearSessionState, sessionRequests } from './stores';
import type { ConfigResponse } from './types';

vi.mock('./auth', () => ({
  bootstrapAuthReady: Promise.resolve(null),
  getSession: () => ({ mode: 'dev' }),
}));

const row: RowRequest = {
  row_id: 'r1', revision: 1,
  source: { kind: 'point', id: 'synthetic', point_index: 0 },
  recipe: { level: 'norm', region: 'R1', despike_method: 'none' },
};

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  clearSessionState();
});

it('drops a late successful reply even if the transport ignored the abort', async () => {
  let answer!: (value: Response) => void;
  const transport = vi.fn(() => new Promise<Response>(resolve => { answer = resolve; }));
  vi.stubGlobal('fetch', transport);
  const pending = getComparisonScan('synthetic', new AbortController().signal);
  await vi.waitFor(() => expect(transport).toHaveBeenCalledOnce());
  expect(transport).toHaveBeenCalledWith('/api/compare/scans/synthetic', expect.anything());
  clearSessionState();
  answer(new Response('{}', { status: 200 }));
  await expect(pending).rejects.toBeInstanceOf(AuthRequiredError);
  expect(sessionRequests.size).toBe(0);
});

it('clears the authorized configuration on an expired session', async () => {
  appConfig.set({ capabilities: { comparison: true } } as ConfigResponse);
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('{}', { status: 401 })));
  await expect(resolveComparisonRow(row, new AbortController().signal)).rejects.toMatchObject({ status: 401 });
  expect(get(appConfig)).toBeNull();
});

it('retries a throttled row only once', async () => {
  vi.useFakeTimers();
  const transport = vi.fn().mockImplementation(() => Promise.resolve(
    new Response('{}', { status: 429, headers: { 'Retry-After': '1' } }),
  ));
  vi.stubGlobal('fetch', transport);
  const pending = expect(resolveComparisonRow(row, new AbortController().signal))
    .rejects.toMatchObject({ status: 429 });
  await vi.advanceTimersByTimeAsync(1001);
  await pending;
  expect(transport).toHaveBeenCalledTimes(2);
});
