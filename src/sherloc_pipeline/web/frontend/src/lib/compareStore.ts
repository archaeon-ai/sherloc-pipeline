import { get, writable } from 'svelte/store';
import { ApiError, referenceRefusal } from './api';
import { maxRows, scanFilters, selectionKey, type Selection } from './compareSelection';
import { stack } from './compareDisplay';
import { batchSize, verifyReference } from './compareReferences';
import type { Bounds, ComparisonRow, DisplayMode, ExportRequest, FigureOptions, FigureOutput, FormatDraft, Match, PageOptions, Recipe, RowRequest, RowResult } from './compareTypes';

export interface Comparison {
  revision: number;
  rows: ComparisonRow[];
  activeId: string;
  xRange?: Bounds;
  mode: DisplayMode;
  options?: FigureOptions;
  page?: PageOptions;
  outputs?: FigureOutput[];
  match?: Match;
  matchCleared?: boolean;
  referenceUnavailable?: boolean;
  pipelineChange?: { previous: string; current: string };
}

type Resolver = (request: RowRequest, signal: AbortSignal) => Promise<RowResult>;

function empty(): Comparison {
  return { revision: 0, rows: [], activeId: '', mode: 'stack' };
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
  cancelProcessing();
  session++;
  history = [];
  nextId = 1;
  initialFilters = scanFilters();
  canUndo.set(false);
  comparison.set(empty());
}

// An unavailable protected input invalidates the complete comparison,
// including plots and undo entries that would otherwise retain its arrays.
export function discardUnavailableReference() {
  clearComparison();
  comparison.set({ ...empty(), referenceUnavailable:true });
}

type AskedReference = { kind:'reference'; release_id:string; trace_revision_id?:string };
type Refusal = AskedReference & { scope: NonNullable<ReturnType<typeof referenceRefusal>> };

// Every refusal in the order of arrival. A step that reads references notes where the list
// ends when it begins, so its results never bring back what was refused in the meantime.
const refusals: Refusal[] = [];
export const refusalMark = () => refusals.length;

// One trace of a release, a whole release, or the library.
function covers(refusal: Refusal, source: RowRequest['source']) {
  return source.kind === 'reference' && (refusal.scope === 'library' || (source.release_id === refusal.release_id
    && (refusal.scope === 'release' || source.trace_revision_id === refusal.trace_revision_id)));
}

export function refusedSince(mark: number, source: RowRequest['source']) {
  return refusals.slice(mark).some(refusal => covers(refusal,source));
}

// A refusal takes away every held copy it covers, undo entries included.
// One that covers nothing held fails only the steps that are reading it.
export function discardRefusedReference(source: RowRequest['source'] | AskedReference, cause: unknown) {
  const scope = referenceRefusal(cause);
  if (source.kind !== 'reference' || !scope) return;
  const refusal: Refusal = { ...source, scope };
  refusals.push(refusal);
  if ([get(comparison), ...history].some(state => state.rows.some(r => covers(refusal,r.request.source)))) {
    discardUnavailableReference();
  }
}

export function checkReferenceRelease(release: string | null) {
  const expired = (state: Comparison) => state.rows.some(r =>
    r.result.reference && r.result.reference.release_id !== release);
  if (expired(get(comparison))) {
    discardUnavailableReference();
    return false;
  }
  if (history.some(expired)) {
    history = [];
    canUndo.set(false);
  }
  return true;
}

// A file replaces the current comparison only after review and fresh reads.
// Its contents cannot contribute to this tab's pending requests or undo history.
export function replaceComparison(value: Omit<Comparison,'revision'>) {
  const revision = get(comparison).revision + 1;
  cancelProcessing();
  session++;
  history = [];
  nextId = 1;
  canUndo.set(false);
  comparison.set({ ...value, revision });
}

function commit(
  rows: ComparisonRow[], activeId: string, changes: Partial<Comparison> = {}, undoState?: Comparison,
) {
  const previous = get(comparison);
  history = [...history.slice(-19), undoState ?? previous];
  canUndo.set(true);
  // A fit alone does not change the measured signal. Revisions, selection
  // highlights and row order are independent of its analytical digest.
  const signalDigest = (r: ComparisonRow) => (r.beforeFit?.result ?? r.result).result_digest;
  const invalidated = !!previous.match && (
    rows.length !== previous.rows.length ||
    rows.some(r => !previous.rows.some(old =>
      old.request.row_id === r.request.row_id && signalDigest(old) === signalDigest(r)))
  );
  comparison.set({
    ...previous, referenceUnavailable:false, matchCleared: invalidated,
    ...(invalidated ? { match: undefined } : {}),
    ...(!rows.length ? { mode: 'stack' as const, options: undefined, pipelineChange: undefined } : {}),
    xRange: rows.length ? previous.xRange : undefined, ...changes,
    revision: previous.revision + 1, rows, activeId,
  });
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
  if (get(processing)?.ids.includes(id)) cancelProcessing();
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
  const mark = refusalMark();
  for (let i = 0; i < requests.length; i += batchSize(requests,i)) {
    signal.throwIfAborted();
    if (generation !== session) return [];
    const batch = await Promise.allSettled(requests.slice(i, i + batchSize(requests,i)).map(async request => {
      const result = await resolve(request, signal).catch(cause => {
        // A refusal counts when it arrives, whatever becomes of the other requests or of this step.
        discardRefusedReference(request.source, cause);
        throw cause;
      });
      if (result.row_id !== request.row_id || result.revision !== request.revision) {
        throw new Error('Selection changed. Review the selected points.');
      }
      if (request.source.kind === 'reference') verifyReference(request.source,result);
      return result;
    }));
    signal.throwIfAborted();
    for (const reply of batch) {
      if (reply.status === 'rejected') throw reply.reason;
      results.push(reply.value);
    }
  }
  if (requests.some(r => refusedSince(mark,r.source))) {
    throw new ApiError(404,'unavailable','Reference trace unavailable.');
  }
  return results;
}

export async function addSelections(
  items: Selection[], signal: AbortSignal, resolve: Resolver,
  review?: (pending: { item: Selection; result: RowResult }[]) => boolean,
) {
  const before = get(comparison);
  const generation = session;
  const region = before.rows[0]?.request.recipe.region ?? items[0]?.recipe.region;
  if (items.some(item => item.recipe.region !== region)) throw new Error('Choose one spectral quantity.');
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
  const uniqueId = () => {
    while (before.rows.some(r => r.request.row_id === 'r'+nextId)) nextId++;
    return 'r' + nextId++;
  };
  const requests = additions.map((item): RowRequest => ({
    row_id: uniqueId(), revision: before.revision + 1,
    source: item.source, recipe: item.recipe, expected_source_digest: item.expectedSourceDigest,
    membership_reviewed: item.membershipReviewed,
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
  // Undo may have restored rows of the other quantity in the meantime.
  if (current.rows.some(row => row.request.recipe.region !== region)) {
    throw new Error('Choose one spectral quantity.');
  }
  const rows = current.rows.slice();
  const taken = new Set(rows.map(r => r.paletteSlot));
  for (const [i, result] of added.entries()) {
    const request = requests[i];
    if (rows.some(r => selectionKey(r.request) === selectionKey(request))) continue;
    if (rows.length >= maxRows) throw new Error('Select at most ' + maxRows + ' spectra.');
    let slot = 0;
    while (taken.has(slot)) slot++;
    taken.add(slot);
    rows.push({ paletteSlot: slot, request, result, scan: additions[i].scan, memberScans: additions[i].memberScans });
  }
  const firstNew = rows[current.rows.length];
  if (firstNew) commit(rows, firstNew.request.row_id);
  else if (items.length) {
    const duplicate = rows.find(row => selectionKey(row.request) === selectionKey(items[0]));
    if (duplicate) comparison.set({ ...current, activeId: duplicate.request.row_id });
  }
}

export async function undoComparison(signal: AbortSignal, resolve: Resolver) {
  cancelProcessing();
  const previous = history.at(-1);
  if (!previous) return;
  const before = get(comparison);
  const generation = session;
  const missing = previous.rows.filter(row => !before.rows.some(current => current.result === row.result));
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
  if (get(processing)) throw new Error('Finish or cancel processing before export.');
  return {
    revision: state.revision,
    rows: state.rows.map(({ request, result }) => ({
      request: { ...request, expected_source_digest: result.source_digest },
      result_digest: result.result_digest,
    })),
    display: {
      active_id: state.activeId,
      mode: state.mode,
      options: {
        ...state.options, page: state.page,
        styles: Object.fromEntries(state.rows.filter(r => r.style).map(r => [r.request.row_id, r.style!])),
      },
      manual_offsets: Object.fromEntries(state.rows.filter(r => r.adjustment != null)
        .map(r => [r.request.row_id, r.adjustment!])),
      manual_scales: Object.fromEntries(state.rows.filter(r => r.displayScale != null)
        .map(r => [r.request.row_id, r.displayScale!])),
      peak_match: state.match && {
        ...state.match, rule: 'endpoint-chord/1', participants: state.rows.map(r => r.request.row_id),
      },
      x_limits: state.xRange,
      keep_own_settings: state.rows.filter(r => r.keepOwn).map(r => r.request.row_id),
      palette_slots: Object.fromEntries(state.rows.map(r => [r.request.row_id, r.paletteSlot])),
    },
    outputs: state.outputs ?? [
      { format:'png', dpi:600 }, { format:'svg' }, { format:'pdf' },
    ],
  };
}

interface Processing {
  ids: string[];
  fitting: boolean;
  error?: string;
}
export const processing = writable<Processing | null>(null);
let calculation: AbortController | null = null;

export function cancelProcessing() {
  calculation?.abort();
  calculation = null;
  processing.set(null);
}

export function setKeepOwn(id: string, keepOwn: boolean) {
  cancelProcessing();
  const state = get(comparison);
  if (state.rows.some(r => r.request.row_id === id && r.request.source.kind === 'reference')) return;
  commit(state.rows.map(r => r.request.row_id === id ? { ...r, keepOwn } : r), state.activeId);
}

export function setDisplayMode(mode: DisplayMode) {
  const state = get(comparison);
  if (state.mode !== mode) commit(state.rows, state.activeId, { mode });
}

export function setOffset(id: string, value: number) {
  const state = get(comparison);
  if (state.mode !== 'stack' || !Number.isFinite(value)) return false;
  const target = state.rows.find(row => row.request.row_id === id);
  if (!target) return false;
  if ((target.adjustment ?? 0) === value) return true;
  const rows = state.rows.map(r => r === target ? { ...r, adjustment: value } : r);
  if (!stack(rows, state.xRange, state.mode, state.match, state.options).valid) return false;
  commit(rows, state.activeId);
  return true;
}

export function setDisplayScale(id: string, value: number) {
  const state = get(comparison);
  if (state.match || !Number.isFinite(value) || value <= 0) return false;
  const target = state.rows.find(row => row.request.row_id === id);
  if (!target) return false;
  if ((target.displayScale ?? 1) === value) return true;
  const rows = state.rows.map(r => r === target ? { ...r, displayScale: value } : r);
  if (!stack(rows, state.xRange, state.mode, undefined, state.options).valid) return false;
  commit(rows, state.activeId);
  return true;
}

export function matchPeaks(match: Match) {
  const state = get(comparison);
  if (!stack(state.rows, state.xRange, state.mode, match, state.options).valid) return false;
  const rows = state.rows.map(r => ({ ...r, displayScale: undefined }));
  commit(rows, state.activeId, { match: { ...match, interval: [...match.interval] } });
  return true;
}

export function resetScale() {
  const state = get(comparison);
  const rows = state.rows.map(r => ({ ...r, displayScale: undefined }));
  commit(rows, state.activeId, { match: undefined });
}

export function setFormat(draft: FormatDraft) {
  const state = get(comparison);
  if (draft.rows.length !== state.rows.length || draft.rows.some((r,i) => r.result !== state.rows[i].result)) return false;
  const geometry = stack(draft.rows, undefined, state.mode, state.match, draft.options);
  if (!geometry.valid || geometry.hidden || geometry.absent.length) return false;
  commit(draft.rows, state.activeId, { options: draft.options, xRange: undefined });
  return true;
}

export function setExportOptions(page: PageOptions, outputs: FigureOutput[]) {
  const state = get(comparison);
  const before = [state.page ?? {preset:'one_column'}, exportRequest(state).outputs];
  if (JSON.stringify(before) !== JSON.stringify([page,outputs])) {
    commit(state.rows, state.activeId, { page, outputs });
  }
}

export function horizontalRange(state: Comparison): Bounds | undefined {
  if (state.xRange) return state.xRange;
  const axis = state.options?.x_axis;
  if (axis?.minimum == null && axis?.maximum == null) return;
  const view = stack(state.rows, undefined, state.mode, state.match, state.options);
  return [view.low,view.high];
}

export function hasBounds(state: Comparison) {
  const {x_axis, y_axis} = state.options ?? {};
  return !!state.xRange || [x_axis,y_axis].some(axis => axis?.minimum != null || axis?.maximum != null);
}

export function zoom(range?: Bounds) {
  const state = get(comparison);
  if (range && (!range.every(Number.isFinite) || range[0] >= range[1])) return;
  if (!range && !hasBounds(state)) return;
  if (range && range[0] === state.xRange?.[0] && range[1] === state.xRange?.[1]) return;
  const options = state.options && {
    ...state.options,
    x_axis: { ...state.options.x_axis, minimum: undefined, maximum: undefined },
    y_axis: range ? state.options.y_axis : { ...state.options.y_axis, minimum: undefined, maximum: undefined },
  };
  commit(state.rows, state.activeId, { xRange: range, options });
}

export function processTargets(rows: ComparisonRow[], id: string, all: boolean) {
  return rows.filter(row => all ? !row.keepOwn && row.request.source.kind !== 'reference' : row.request.row_id === id);
}

// The reduction as it was carried out. The configuration behind an automatic trim can change.
function reduction(result: RowResult) {
  const { average, members = [] } = result.selection;
  return JSON.stringify([average, ...members.map(member => member.average)].map(
    item => item && [item.method, item.resolved_trim_pct, item.cut_per_tail]));
}

// Resolves to true only when the recipe has been committed.
export async function applyRecipe(
  id: string, all: boolean, recipe: Recipe, resolve: Resolver,
): Promise<boolean> {
  cancelProcessing();
  const fitting = !!recipe.fitting;
  if (fitting && all) throw new Error('Fit one selected row.');
  const before = get(comparison);
  const selected = before.rows.find(r => r.request.row_id === id);
  if (selected?.request.source.kind === 'reference' && (
    all || fitting || recipe.despike_method !== 'none' || recipe.background || recipe.level === 'bkg_base'
    || !selected.result.reference?.available_levels.includes(recipe.level)
  )) throw new Error('Only documented laboratory processing is available for references.');
  const ids = processTargets(before.rows, id, all).map(row => row.request.row_id);
  if (!ids.length) return false;
  // Withhold a previous fit immediately. Even a failed retry must leave a
  // valid signal and digest for the next edit, without an old model.
  if (before.rows.some(r => r.beforeFit && ids.includes(r.request.row_id))) {
    const rows = before.rows.map(r => r.beforeFit && ids.includes(r.request.row_id)
      ? { ...r, ...r.beforeFit, beforeFit: undefined } : r);
    comparison.set({ ...before, rows, revision: before.revision + 1 });
  }
  const starting = get(comparison);
  const targets = processTargets(starting.rows, id, all);
  const job = new AbortController();
  calculation = job;
  processing.set({ ids, fitting });
  try {
    const inputs = targets.map(({ request, result }): RowRequest => {
      const changeMask = (request.recipe.despike_method === 'ml') !== (recipe.despike_method === 'ml');
      return {
        row_id: request.row_id, source: request.source, recipe, membership_reviewed: request.membership_reviewed,
        revision: request.revision + 1,
        expected_source_digest: changeMask ? undefined : result.source_digest,
        expected_native_digest: result.native_digest,
        expected_input_digest: fitting ? result.result_digest : undefined,
      };
    });
    const results = await resolveAll(inputs, job.signal, resolve);
    if (job.signal.aborted || calculation !== job) return false;
    const state = get(comparison);
    const rows = state.rows.map(row => {
      const i = ids.indexOf(row.request.row_id);
      if (i < 0) return row;
      if (row.result !== targets[i].result || results[i].native_digest !== row.result.native_digest) {
        throw new Error('Source changed. Refresh the selection.');
      }
      if (reduction(results[i]) !== reduction(row.result)) {
        throw new Error('Result changed. Refresh the selection.');
      }
      if (fitting && (!results[i].fit || results[i].fit?.status === 'failed')) {
        throw new Error('Fit unavailable.');
      }
      return {
        ...row, request: inputs[i], result: results[i],
        beforeFit: fitting ? { request: row.request, result: row.result } : undefined,
      };
    });
    commit(rows, state.activeId, {}, starting === state ? before : undefined);
    cancelProcessing();
    return true;
  } catch (e) {
    if (job.signal.aborted || calculation !== job) return false;
    const status = (e as { status?: number }).status;
    if (status === 401 || status === 403) {
      clearComparison();
      return false;
    }
    const detail = (e as { detail?: string }).detail;
    processing.set({ ids, fitting, error: detail || (e instanceof Error ? e.message : 'Processing unavailable') });
    return false;
  }
}

export async function editGroup(
  edited: ComparisonRow, group: Selection, signal: AbortSignal, resolve: Resolver,
) {
  if (edited.request.source.kind !== 'group' || group.source.kind !== 'group') {
    throw new Error('Choose whole scans.');
  }
  const generation = session;
  const original = edited.request;
  // Corrections belong to the combined signal and must be recomputed after any member edit.
  const recipe = { ...original.recipe };
  delete recipe.fitting;
  if (recipe.despike_method !== 'modz' || group.recipe.despike_method === 'ml') {
    recipe.despike_method = group.recipe.despike_method;
    delete recipe.despike_params;
  }
  const request: RowRequest = {
    row_id: original.row_id, revision: original.revision + 1, recipe, source: group.source,
    membership_reviewed: group.membershipReviewed, expected_source_digest: group.expectedSourceDigest,
  };
  const [result] = await resolveAll([request], signal, resolve);
  if (generation !== session || signal.aborted) return;
  const state = get(comparison);
  const index = state.rows.findIndex(r => r.request.row_id === original.row_id);
  if (index < 0 || state.rows[index].result !== edited.result) throw new Error('Selection changed.');
  if (state.rows.some((r, i) => i !== index && selectionKey(r.request) === selectionKey(request))) {
    throw new Error('This selection is already included.');
  }
  const rows = state.rows.slice();
  rows[index] = { ...rows[index], request, result, beforeFit: undefined, opened: undefined, scan: group.scan, memberScans: group.memberScans };
  commit(rows, original.row_id);
}
