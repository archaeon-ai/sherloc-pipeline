import type { ComparisonScan, RowRequest } from './compareTypes';
import type { ScanFilterParams } from './types';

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

export interface Pending {
  scan: ComparisonScan['scan'];
  indices: number[];
}

export interface Selection {
  scan: ComparisonScan['scan'];
  source: RowRequest['source'];
  recipe: RowRequest['recipe'];
  expectedSourceDigest?: string;
}

export function pointSelection(scan: Pending['scan'], index: number): Selection {
  return {
    scan, source: { kind: 'point', id: scan.id, point_index: index },
    recipe: { region: 'R1', level: 'norm', despike_method: scan.ml_mask_count ? 'ml' : 'none' },
  };
}

export function selections(groups: Pending[]) {
  return groups.flatMap(group => group.indices.map(i => pointSelection(group.scan, i)));
}

export function updateGroup(groups: Pending[], selection: Pending): Pending[] {
  const others = groups.filter(group => group.scan.id !== selection.scan.id);
  if (!selection.indices.length) return others;
  if (others.length === groups.length) return [...groups, selection];
  return groups.map(group => group.scan.id === selection.scan.id ? selection : group);
}

export function selectionKey(item: Pick<Selection, 'source' | 'recipe'>) {
  const { source, recipe } = item;
  return JSON.stringify([source.kind, source.id, source.point_index,
    recipe.region, recipe.level, recipe.despike_method]);
}
