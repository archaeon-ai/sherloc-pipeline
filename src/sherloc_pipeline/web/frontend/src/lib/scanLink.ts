import type { ScanFilterParams, ScanListResponse, ScanListItem, ScanPoint } from './types';

export type LinkSelection =
  | { mode: 'average'; indices: number[] }
  | { mode: 'point' | 'subset'; indices: number[] };

function nonnegativeInteger(value: string | undefined, label: string): number {
  if (value === undefined || !/^\d+$/.test(value) || !Number.isSafeInteger(Number(value))) {
    throw new Error(`${label} must be a nonnegative whole number.`);
  }
  return Number(value);
}

export function parseLinkSelection(params: Record<string, string>): LinkSelection {
  if (params.point !== undefined && params.points !== undefined) {
    throw new Error('Use either point or points in the link, not both.');
  }
  if (params.point !== undefined) {
    return { mode: 'point', indices: [nonnegativeInteger(params.point, 'Point index')] };
  }
  if (params.points !== undefined) {
    const indices = params.points.split(',').map((value) => nonnegativeInteger(value, 'Point index'));
    return { mode: 'subset', indices: [...new Set(indices)] };
  }
  return { mode: 'average', indices: [] };
}

// A link may name the Raman domain of the clicked detection; the Workbench then
// starts its fit step in that domain. (Drawing that domain's stored bands is
// hidden until issue #277 is resolved.)
export const LINK_DOMAINS = ['minerals', 'organics', 'hydration'] as const;
export type LinkDomain = (typeof LINK_DOMAINS)[number];

export function isLinkDomain(value: string | undefined): value is LinkDomain {
  return value !== undefined && (LINK_DOMAINS as readonly string[]).includes(value);
}

export function parseLinkDomain(params: Record<string, string>): LinkDomain | undefined {
  if (params.domain === undefined) return undefined;
  if (!isLinkDomain(params.domain)) throw new Error(`domain must be one of ${LINK_DOMAINS.join(', ')}.`);
  return params.domain;
}

export function parseScanLink(params: Record<string, string>) {
  if (!params.scan_name?.trim()) throw new Error('The link must include a scan_name.');
  return {
    scanName: params.scan_name,
    sol: nonnegativeInteger(params.sol, 'Sol'),
    selection: parseLinkSelection(params),
    domain: parseLinkDomain(params),
  };
}

export function validateLinkSelection(
  selection: LinkSelection,
  points: Pick<ScanPoint, 'point_index'>[],
): void {
  const available = new Set(points.map((point) => point.point_index));
  const missing = selection.indices.filter((index) => !available.has(index));
  if (missing.length) {
    throw new Error(`Point index out of range for this scan: ${missing.join(', ')}. Choose an available point from the scan browser.`);
  }
}

export function workbenchLink(scanId: string, selection: LinkSelection, domain?: LinkDomain): string {
  const parts: string[] = [];
  if (selection.mode !== 'average') {
    parts.push(`${selection.mode === 'point' ? 'point' : 'points'}=${selection.indices.join(',')}`);
  }
  if (domain) parts.push(`domain=${domain}`);
  const query = parts.length ? `?${parts.join('&')}` : '';
  return `#/scan/${encodeURIComponent(scanId)}/workbench${query}`;
}

/** Resolve all same-tier collisions before either page may choose a scan. */
export async function exactScans(
  scanName: string, sol: number,
  read: (params: ScanFilterParams) => Promise<ScanListResponse>,
  active: () => boolean,
  stable = false,
): Promise<ScanListItem[]> {
  const matches: ScanListItem[] = [];
  let total: number | undefined;
  do {
    const result = await read({ scan_name: scanName, sol, offset: matches.length, limit: 200 });
    if (!active()) return [];
    if ((stable && total !== undefined && total !== result.total)
      || (!result.scans.length && matches.length < result.total)) {
      throw new Error('The scan list changed. Reload this link to try again.');
    }
    total = result.total;
    matches.push(...result.scans);
  } while (matches.length < total);
  return matches;
}
