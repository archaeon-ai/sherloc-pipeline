import { getComparisonScan, getScans } from './api';
import { defaultAverage, type Pending } from './compareSelection';
import { exactScans, validateLinkSelection, type LinkSelection } from './scanLink';
import type { Average } from './compareTypes';
import type { ScanListItem } from './types';

const maxBytes = 8192;
const maxItems = 32;
const uuid = /^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/i;

type Identity = { id: string } | { scan_name: string; sol: number };
type Choice =
  | { point: number }
  | { points: number[]; as: 'each' }
  | ({ points: number[]; as: 'subset' } & Partial<Average>)
  | ({ as: 'scan' } & Partial<Average>);
export type LinkItem = Identity & Choice;
export type ComparisonLaunch = {
  page: 'workbench' | 'map';
  scanId: string;
  busy: boolean;
  href: string;
};

function index(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function validItem(value: unknown): value is LinkItem {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const item = value as Record<string, unknown>;
  const allowed = new Set<string>();
  if ('id' in item) {
    if (typeof item.id !== 'string' || !uuid.test(item.id)) return false;
    allowed.add('id');
  } else {
    if (typeof item.scan_name !== 'string' || !item.scan_name.trim() || !index(item.sol)) return false;
    allowed.add('scan_name');
    allowed.add('sol');
  }
  if ('point' in item) {
    if (!index(item.point)) return false;
    allowed.add('point');
  } else {
    if (item.as !== 'scan' && item.as !== 'each' && item.as !== 'subset') return false;
    allowed.add('as');
    if (item.as !== 'scan') {
      if (!Array.isArray(item.points) || !item.points.length || !item.points.every(index)
        || new Set(item.points).size !== item.points.length) return false;
      allowed.add('points');
    }
    if (item.as !== 'each') {
      if ('method' in item && !['mean', 'median', 'trim_mean'].some(m => m === item.method)) return false;
      if ('trim_pct' in item && ((item.method ?? 'trim_mean') !== 'trim_mean'
        || typeof item.trim_pct !== 'number' || !Number.isFinite(item.trim_pct)
        || item.trim_pct < 0 || item.trim_pct > 0.49)) return false;
      allowed.add('method');
      allowed.add('trim_pct');
    }
  }
  return Object.keys(item).every(k => allowed.has(k));
}

export function parseComparisonLink(hash: string): LinkItem[] {
  if (!hash.startsWith('#/compare?') || new TextEncoder().encode(hash).length > maxBytes) {
    throw new Error('Invalid comparison link or link longer than 8 KiB.');
  }
  const params = new URLSearchParams(hash.slice('#/compare?'.length));
  if (params.get('v') !== '1' || params.getAll('items').length !== 1 || [...params].length !== 2) {
    throw new Error('A comparison link requires one version and one selection.');
  }
  let items: unknown;
  try {
    items = JSON.parse(params.get('items')!);
  } catch {
    throw new Error('Invalid comparison selection.');
  }
  if (!Array.isArray(items) || !items.length || items.length > maxItems || !items.every(validItem)) {
    throw new Error('A comparison link must specify 1 to 32 valid selections.');
  }
  return items;
}

export function comparisonHref(items: LinkItem[]): string {
  if (!items.length || items.length > maxItems || !items.every(validItem)) return '#/compare';
  const query = new URLSearchParams({ v: '1', items: JSON.stringify(items) });
  const href = '#/compare?' + query;
  return new TextEncoder().encode(href).length <= maxBytes ? href : '#/compare';
}

export function workbenchSelection(
  id: string, region: string, selection: LinkSelection, method: Average['method'], trim?: number,
): LinkItem[] {
  if (region !== 'R1') return [];
  if (selection.mode === 'point') return [{ id, point: selection.indices[0] }];
  const average: Average = method === 'trim_mean' && trim !== undefined
    ? { method, trim_pct: trim } : { method };
  return selection.mode === 'average' ? [{ id, as: 'scan', ...average }]
    : [{ id, as: 'subset', points: [...selection.indices], ...average }];
}

export function mapSelection(id: string, mode: string, point: number | null): LinkItem[] {
  return mode === 'single_point' && point !== null ? [{ id, point }] : [];
}

export async function resolveComparisonLink(
  item: LinkItem, signal: AbortSignal, choice?: string,
): Promise<{ pending: Pending } | { matches: ScanListItem[] }> {
  let id = choice ?? ('id' in item ? item.id : undefined);
  if (!id && 'scan_name' in item) {
    const matches = await exactScans(item.scan_name, item.sol,
      params => getScans(params, signal), () => !signal.aborted, true);
    signal.throwIfAborted();
    if (matches.length > 1) return { matches };
    id = matches[0]?.id;
  }
  if (!id) throw new Error('Scan unavailable in this tier.');
  const { scan, points } = await getComparisonScan(id, signal);
  signal.throwIfAborted();
  if (scan.id !== id.toLowerCase() ||
    ('scan_name' in item && (scan.sol_number !== item.sol || scan.scan_name !== item.scan_name))) {
    throw new Error('Scan unavailable in this tier.');
  }
  const indices = 'point' in item ? [item.point] : 'points' in item ? item.points : [];
  const mode = 'point' in item ? 'each' : item.as;
  validateLinkSelection({ mode: mode === 'scan' ? 'average' : 'subset', indices }, points);
  const average: Average = {
    method: 'method' in item && item.method ? item.method : defaultAverage.method,
    ...('trim_pct' in item ? { trim_pct: item.trim_pct } : {}),
  };
  return { pending: { scan, indices, mode, average } };
}
