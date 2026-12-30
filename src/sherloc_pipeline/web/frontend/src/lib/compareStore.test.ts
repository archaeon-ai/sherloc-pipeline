import { beforeEach, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';
import {
  addSelections, canUndo, clearComparison, comparison, exportRequest, moveRow, removeRow, undoComparison,
} from './compareStore';
import { pointSelection } from './compareSelection';
import type { ComparisonScan, RowRequest, RowResult } from './compareTypes';

const scan = (id: string) => ({ id, ml_mask_count: 0 }) as ComparisonScan['scan'];
const select = (i: number) => pointSelection(scan(i < 5 ? 'a' : 'b'), i % 5);
const signal = new AbortController().signal;
const answer = (r: RowRequest): RowResult => ({
  row_id: r.row_id, revision: r.revision, source_digest: 's', result_digest: 'd', y: [1, 2],
} as RowResult);
const resolve = vi.fn(async (r: RowRequest) => answer(r));
const ids = () => get(comparison).rows.map(r => r.request.row_id);

beforeEach(() => {
  clearComparison();
  resolve.mockClear();
});

it('deduplicates across a pending selection and committed rows, preserving the acquisition', async () => {
  await addSelections([select(0), select(5), select(0)], signal, resolve);
  expect(ids()).toEqual(['r1', 'r2']);
  expect(get(comparison).rows.map(row => row.request.source.id)).toEqual(['a','b']);
  await addSelections([select(5)], signal, resolve);
  expect(get(comparison).activeId).toBe('r2');
  expect(resolve).toHaveBeenCalledTimes(3);
  expect(resolve.mock.calls.at(-1)![0]).toMatchObject({ row_id: 'r2', expected_source_digest: 's' });
  const changed = select(5);
  changed.recipe.despike_method = 'ml';
  await addSelections([changed], signal, resolve);
  expect(ids()).toEqual(['r1', 'r2', 'r3']);
});

it('adds nothing when the source of a selected row has changed since it was added', async () => {
  await addSelections([select(0)], signal, resolve);
  const before = get(comparison);
  const server = async (r: RowRequest) => {
    const source_digest = r.source.point_index === 0 ? 'changed' : 's';
    if (r.expected_source_digest && r.expected_source_digest !== source_digest) {
      throw new Error('Source changed. Refresh the selection.');
    }
    return { ...answer(r), source_digest };
  };
  const inspected = { ...select(0), expectedSourceDigest: 'changed' };
  await expect(addSelections([inspected, select(1)], signal, server)).rejects.toThrow(/Source changed/);
  await expect(addSelections([select(0), select(1)], signal, server)).rejects.toThrow(/Source changed/);
  expect(get(comparison)).toBe(before);
});

it('adds nothing when a selected row now gives another result from the same source', async () => {
  await addSelections([select(0)], signal, resolve);
  const before = get(comparison);
  const server = async (r: RowRequest) => ({
    ...answer(r), result_digest: r.source.point_index === 0 ? 'changed' : 'd',
  });
  await expect(addSelections([select(0), select(1)], signal, server)).rejects.toThrow(/Result changed/);
  expect(get(comparison)).toBe(before);
});

it('draws ten distinct slots, keeps styles with a moved row and restores the removed input', async () => {
  await addSelections(Array.from({ length: 10 }, (_,i) => select(i)), signal, resolve);
  expect(get(comparison).rows.map(r => r.paletteSlot)).toEqual([0,1,2,3,4,5,6,7,8,9]);
  const original = get(comparison).rows[0];
  moveRow('r1', 1);
  expect(get(comparison).rows[1]).toBe(original);
  removeRow('r1');
  expect(get(comparison).rows).toHaveLength(9);
  expect(get(comparison).activeId).toBe('r3');
  await undoComparison(signal, resolve);
  expect(resolve.mock.calls.at(-1)![0]).toMatchObject({ row_id: 'r1', expected_source_digest: 's' });
  expect(get(comparison).rows[1]).toBe(original);
  expect(exportRequest(get(comparison)).display.palette_slots.r1).toBe(0);
  await undoComparison(signal, resolve);
  expect(get(comparison).rows[0]).toBe(original);
  expect(resolve).toHaveBeenCalledTimes(11);
});

it('does not resurrect a removed point or lose a move when a later Add completes', async () => {
  await addSelections([select(0), select(1), select(2)], signal, resolve);
  let finish!: () => void;
  const pending = addSelections([select(3)], signal, request => new Promise(done => {
    finish = () => done(answer(request));
  }));
  removeRow('r2');
  moveRow('r3', -1);
  finish();
  await pending;
  expect(ids()).toEqual(['r3', 'r1', 'r4']);
  expect(get(comparison).rows.map(r => r.paletteSlot)).toEqual([2,0,1]);
});

it('drops a late restore after another edit and does not restore changed sources', async () => {
  await addSelections([select(0), select(1)], signal, resolve);
  removeRow('r1');
  await expect(undoComparison(signal, async r => ({ ...answer(r), result_digest: 'changed' })))
    .rejects.toThrow(/changed/);
  expect(ids()).toEqual(['r2']);
  let finish!: () => void;
  const pending = undoComparison(signal, r => new Promise(done => { finish = () => done(answer(r)); }));
  removeRow('r2');
  finish();
  await pending;
  expect(ids()).toEqual([]);
});

it('limits requests to two at a time and rejects more than 32 distinct rows before any request', async () => {
  let count = 0;
  let max = 0;
  await addSelections([select(0), select(1), select(2), select(3), select(4)], signal, async r => {
    count++;
    max = Math.max(max, count);
    await Promise.resolve();
    count--;
    return answer(r);
  });
  expect(max).toBe(2);
  const excess = Array.from({ length: 33 }, (_, i) => pointSelection(scan('a'), i));
  await expect(addSelections(excess, signal, resolve)).rejects.toThrow(/32/);
  expect(resolve).not.toHaveBeenCalled();
});

it('keeps at most twenty snapshots and clears them and late results at session end', async () => {
  await addSelections([select(0), select(1)], signal, resolve);
  for (let i = 0; i < 24; i++) moveRow('r1', i % 2 ? -1 : 1);
  for (let i = 0; i < 20; i++) await undoComparison(signal, resolve);
  expect(get(canUndo)).toBe(false);
  expect(ids()).toHaveLength(2);
  const pending = addSelections([select(5)], signal, resolve);
  clearComparison();
  await pending;
  expect(ids()).toEqual([]);
  expect(get(canUndo)).toBe(false);
});

it('sends no further batches once the session changes', async () => {
  const first = vi.fn(async (request: RowRequest) => {
    queueMicrotask(clearComparison);
    return answer(request);
  });
  await addSelections([select(0), select(1), select(2), select(3)], signal, first);
  expect(first).toHaveBeenCalledTimes(2);
  expect(get(comparison).rows).toEqual([]);
});
