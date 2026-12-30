import { get, writable } from 'svelte/store';
import { maxRows, scanFilters, selectionKey, type Selection } from './compareSelection';
import type { ComparisonRow, ExportRequest, RowRequest, RowResult } from './compareTypes';

export interface Comparison {
  revision: number;
  rows: ComparisonRow[];
  activeId: string;
}

type Resolver = (request: RowRequest, signal: AbortSignal) => Promise<RowResult>;

function empty(): Comparison {
  return { revision: 0, rows: [], activeId: '' };
}

// Only committed snapshots are retained. Each undo entry shares unchanged arrays.
export const comparison = writable<Comparison>(empty());
export const canUndo = writable(false);
let history: Comparison[] = [];
let nextId = 1;
let session = 0;
let initialFilters = scanFilters();

export function startFromScans(query: Record<string, string>) {
  initialFilters = scanFilters(query);
}

export function takeInitialFilters() {
  const value = initialFilters;
  initialFilters = scanFilters();
  return value;
}

export function clearComparison() {
  session++;
  history = [];
  nextId = 1;
  initialFilters = scanFilters();
  canUndo.set(false);
  comparison.set(empty());
}

function commit(rows: ComparisonRow[], activeId: string) {
  const previous = get(comparison);
  history = [...history.slice(-19), previous];
  canUndo.set(true);
  comparison.set({ ...previous, revision: previous.revision + 1, rows, activeId });
}

export function moveRow(id: string, direction: -1 | 1) {
  const state = get(comparison);
  const i = state.rows.findIndex(row => row.request.row_id === id);
  const j = i + direction;
  if (i < 0 || !state.rows[j]) return;
  const rows = state.rows.slice();
  [rows[i], rows[j]] = [rows[j], rows[i]];
  commit(rows, state.activeId);
}

export function removeRow(id: string) {
  const state = get(comparison);
  const index = state.rows.findIndex(r => r.request.row_id === id);
  if (index < 0) return;
  const rows = state.rows.filter(r => r.request.row_id !== id);
  const next = rows[Math.min(index, rows.length - 1)]?.request.row_id ?? '';
  commit(rows, state.activeId === id ? next : state.activeId);
}

async function resolveAll(requests: RowRequest[], signal: AbortSignal, resolve: Resolver) {
  const results: RowResult[] = [];
  const generation = session;
  for (let i = 0; i < requests.length; i += 2) {
    signal.throwIfAborted();
    if (generation !== session) return [];
    const batch = await Promise.allSettled(requests.slice(i, i + 2).map(async request => {
      const result = await resolve(request, signal);
      if (result.row_id !== request.row_id || result.revision !== request.revision) {
        throw new Error('Selection changed. Review the selected points.');
      }
      return result;
    }));
    signal.throwIfAborted();
    for (const reply of batch) {
      if (reply.status === 'rejected') throw reply.reason;
      results.push(reply.value);
    }
  }
  return results;
}

export async function addSelections(
  items: Selection[], signal: AbortSignal, resolve: Resolver,
  review?: (pending: { item: Selection; result: RowResult }[]) => boolean,
) {
  const before = get(comparison);
  const generation = session;
  const keys = new Set(before.rows.map(row => selectionKey(row.request)));
  const additions = items.filter(item => {
    const key = selectionKey(item);
    if (keys.has(key)) return false;
    keys.add(key);
    return true;
  });
  if (keys.size > maxRows) throw new Error('Select at most ' + maxRows + ' spectra.');
  // Selections that are already rows are read again, so Add never keeps a stale spectrum.
  const selected = new Map(items.map(item => [selectionKey(item), item]));
  const kept = before.rows.filter(row => selected.has(selectionKey(row.request)));
  const checks = kept.map(({ request, result }): RowRequest => ({
    ...request, revision: before.revision + 1, expected_source_digest: result.source_digest,
  }));
  const requests = additions.map((item): RowRequest => ({
    row_id: 'r' + nextId++, revision: before.revision + 1,
    source: item.source, recipe: item.recipe, expected_source_digest: item.expectedSourceDigest,
  }));
  const results = await resolveAll([...checks, ...requests], signal, resolve);
  if (generation !== session || signal.aborted) return;
  const changed = kept.some((row, i) => {
    const inspected = selected.get(selectionKey(row.request))!.expectedSourceDigest;
    const digest = row.result.source_digest;
    return results[i].source_digest !== digest || (inspected !== undefined && inspected !== digest);
  });
  if (changed) throw new Error('Source changed. Refresh the selection.');
  // An average can change its omissions while its source digest stays the same.
  if (kept.some((row, i) => results[i].result_digest !== row.result.result_digest)) {
    throw new Error('Result changed. Refresh the selection.');
  }
  const added = results.slice(checks.length);
  if (review && !review(added.map((result, i) => ({ item: additions[i], result })))) return false;
  const current = get(comparison);
  const rows = current.rows.slice();
  const taken = new Set(rows.map(r => r.paletteSlot));
  for (const [i, result] of added.entries()) {
    const request = requests[i];
    if (rows.some(r => selectionKey(r.request) === selectionKey(request))) continue;
    if (rows.length >= maxRows) throw new Error('Select at most ' + maxRows + ' spectra.');
    let slot = 0;
    while (taken.has(slot)) slot++;
    taken.add(slot);
    rows.push({ paletteSlot: slot, request, result, scan: additions[i].scan });
  }
  const firstNew = rows[current.rows.length];
  if (firstNew) commit(rows, firstNew.request.row_id);
  else if (items.length) {
    const duplicate = rows.find(row => selectionKey(row.request) === selectionKey(items[0]));
    if (duplicate) comparison.set({ ...current, activeId: duplicate.request.row_id });
  }
}

export async function undoComparison(signal: AbortSignal, resolve: Resolver) {
  const previous = history.at(-1);
  if (!previous) return;
  const before = get(comparison);
  const generation = session;
  const missing = previous.rows.filter(row => !before.rows.includes(row));
  const checks = missing.map(({ request, result }) => ({
    ...request, expected_source_digest: result.source_digest,
  }));
  const verified = await resolveAll(checks, signal, resolve);
  if (generation !== session || signal.aborted || get(comparison).revision !== before.revision) return;
  if (verified.some((row, i) => row.result_digest !== missing[i].result.result_digest)) {
    throw new Error('Source changed. Refresh the selection.');
  }
  history.pop();
  canUndo.set(history.length > 0);
  comparison.set({ ...previous, revision: before.revision + 1 });
}

export function exportRequest(state: Comparison): ExportRequest {
  return {
    revision: state.revision,
    rows: state.rows.map(({ request, result }) => ({
      request: { ...request, expected_source_digest: result.source_digest },
      result_digest: result.result_digest,
    })),
    display: {
      active_id: state.activeId,
      palette_slots: Object.fromEntries(state.rows.map(r => [r.request.row_id, r.paletteSlot])),
    },
    outputs: [{ format: 'svg' }],
  };
}
