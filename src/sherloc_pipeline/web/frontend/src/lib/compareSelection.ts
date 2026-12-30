import type { Average, ComparisonScan, Region, RowRequest, RowResult } from './compareTypes';
import type { ScanFilterParams, ScanListResponse } from './types';

export const pageSize = 50;
export const maxRows = 32;

export interface Filters {
  target: string;
  name: string;
  from: string;
  to: string;
  type: string;
}

export function scanFilters(query: Record<string, string> = {}): Filters {
  return {
    target: query.target ?? '', name: '',
    from: query.sol_from ?? query.sol ?? '', to: query.sol_to ?? query.sol ?? '',
    type: query.scan_type ?? '',
  };
}

function sol(text: string): number | undefined {
  if (!text) return undefined;
  const value = Number(text);
  if (!/^\d+$/.test(text) || !Number.isSafeInteger(value)) {
    throw new Error('Sol must be a nonnegative integer.');
  }
  return value;
}

export function searchParams(filters: Filters, offset: number): ScanFilterParams {
  const from = sol(filters.from);
  const to = sol(filters.to);
  if (from !== undefined && to !== undefined && from > to) {
    throw new Error('Sol from must be less than or equal to Sol to.');
  }
  return {
    target: filters.target || undefined, literal_target: true, scan_name: filters.name || undefined,
    sol_from: from, sol_to: to, scan_type: filters.type || undefined,
    sort_by: 'sol', sort_order: 'asc', offset, limit: pageSize,
  };
}

export function parsePoints(text: string, available: Set<number>): number[] {
  if (!text.trim()) return [];
  const indices = new Set<number>();
  for (const item of text.split(',')) {
    const match = /^(\d+)(?:\s*[-–]\s*(\d+))?$/.exec(item.trim());
    if (!match) throw new Error('Enter point indices or ranges, for example 0, 4–6, 9.');
    const start = Number(match[1]);
    const end = Number(match[2] ?? match[1]);
    if (start > end) throw new Error('Enter point ranges in ascending order.');
    for (const index of [start, end]) {
      if (!Number.isSafeInteger(index) || !available.has(index)) {
        throw new Error('Point ' + index + ' is unavailable in this scan.');
      }
    }
    // Bound work by the actual scan even for widely separated valid endpoints.
    if (end - start + 1 > available.size) throw new Error('Range includes unavailable points.');
    for (let i = start; i <= end; i++) {
      if (!available.has(i)) throw new Error('Point ' + i + ' is unavailable in this scan.');
      indices.add(i);
    }
  }
  return [...indices];
}

export type Mode = 'each' | 'subset' | 'scan';
export const defaultAverage: Average = { method: 'trim_mean' };

export interface Pending {
  mode: Mode;
  average: Average;
  bulk?: boolean;
  linkIndex?: number;
  scan: ComparisonScan['scan'];
  indices: number[];
}

export interface Selection {
  scan?: ComparisonScan['scan'];
  source: RowRequest['source'];
  recipe: RowRequest['recipe'];
  expectedSourceDigest?: string;
  memberScans?: ComparisonScan['scan'][];
  membershipReviewed?: boolean;
}

function initialRecipe(scan: Pending['scan'], region: Region): RowRequest['recipe'] {
  return { region, level: 'norm', despike_method: scan.ml_mask_count && scan.data_source !== 'pds4' ? 'ml' : 'none' };
}

export function pointSelection(scan: Pending['scan'], index: number, region: Region = 'R1'): Selection {
  return { scan, source: { kind: 'point', id: scan.id, point_index: index }, recipe: initialRecipe(scan, region) };
}

export function groupSelections(group: Pending, region: Region = 'R1'): Selection[] {
  const { scan, indices, mode, average } = group;
  if (mode === 'each') return indices.map(i => pointSelection(scan, i, region));
  if (mode === 'subset' && !indices.length) return [];
  return [{
    scan, recipe: initialRecipe(scan, region),
    source: mode === 'scan' ? { kind: 'scan', id: scan.id, average }
      : { kind: 'subset', id: scan.id, point_indices: indices, average },
  }];
}

// A combined selection takes the place of all whole scans.
export function selections(groups: Pending[], region: Region = 'R1', combined: Selection | null = null) {
  const byKey = new Map<string, Selection>();
  for (const group of groups) {
    const items = combined && group.mode === 'scan' ? [combined] : groupSelections(group, region);
    for (const item of items) byKey.set(selectionKey(item), item);
  }
  return [...byKey.values()];
}

export function updateGroup(groups: Pending[], selection: Pending): Pending[] {
  const matches = (group: Pending) => !group.bulk && group.linkIndex === selection.linkIndex && group.scan.id === selection.scan.id;
  if (selection.mode !== 'scan' && !selection.indices.length) {
    return groups.filter(group => !matches(group));
  }
  if (!groups.some(matches)) return [...groups, selection];
  return groups.map(group => matches(group) ? selection : group);
}

export function selectionKey(item: Pick<Selection, 'source' | 'recipe'>) {
  const { source, recipe } = item;
  if (source.kind === 'reference') {
    return JSON.stringify([source.kind,source.release_id,source.trace_revision_id,recipe.region,recipe.level,recipe.baseline]);
  }
  if (source.kind === 'group') {
    return JSON.stringify([source.kind, source.option, source.members, source.average,
      recipe.region, recipe.level, recipe.despike_method, recipe.despike_params, recipe.background, recipe.baseline]);
  }
  const average = source.kind === 'point' ? null : source.average;
  return JSON.stringify([source.kind, source.id,
    source.kind === 'subset' ? source.point_indices : source.point_index,
    average?.method, average?.trim_pct, recipe.region, recipe.level, recipe.despike_method,
    recipe.despike_params, recipe.background, recipe.baseline]);
}

export function validAverage(average: Average) {
  const p = average.trim_pct;
  return p === undefined || (average.method === 'trim_mean' && p >= 0 && p <= 0.49);
}

export function needsReview(result: RowResult) {
  const info = result.selection;
  return !!info?.average && (info.n_requested !== info.n_used ||
    (info.average.resolved_trim_pct === 0 && info.average.cut_per_tail > 0));
}

export async function matchingIds(
  filters: Filters, signal: AbortSignal,
  read: (params: ScanFilterParams, signal: AbortSignal) => Promise<ScanListResponse>,
): Promise<string[]> {
  const ids: string[] = [];
  let total: number | undefined;
  do {
    const page = await read(searchParams(filters, ids.length), signal);
    signal.throwIfAborted();
    if (page.total > maxRows) throw new Error('Select at most ' + maxRows + ' spectra.');
    if ((total !== undefined && page.total !== total) || page.offset !== ids.length ||
      (!page.scans.length && ids.length < page.total)) throw new Error('Matching scans changed. Review the selection.');
    total = page.total;
    ids.push(...page.scans.map(scan => scan.id));
  } while (ids.length < total);
  if (ids.length !== total || new Set(ids).size !== total) {
    throw new Error('Matching scans changed. Review the selection.');
  }
  return ids;
}
