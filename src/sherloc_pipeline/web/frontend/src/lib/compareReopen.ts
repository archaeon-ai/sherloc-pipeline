import { ApiError, getComparisonScan, getScans, resolveComparisonRow } from './api';
import { stack } from './compareDisplay';
import { verifyReference } from './compareReferences';
import type { SavedComparison, SavedRow, SavedSource, ScanIdentity } from './compareDocument';
import { discardRefusedReference, refusalMark, refusedSince, type Comparison } from './compareStore';
import type { ComparisonRow, ComparisonScan, RowRequest, RowResult } from './compareTypes';
import { exactScans } from './scanLink';
import type { ScanListItem } from './types';

export interface AmbiguousScan {
  key: string;
  identity: ScanIdentity;
  matches: ScanListItem[];
}

export interface RowReview {
  saved: SavedRow;
  status: 'Changed' | 'Unchanged' | 'No longer available' | 'Choose a scan' | 'Unavailable';
  ambiguous?: AmbiguousScan;
  row?: ComparisonRow;
  message?: string;
}

type Selection = Pick<ComparisonRow,'scan'|'memberScans'> & { source:RowRequest['source'] };
class Missing extends Error {}

// Acknowledging incomplete membership is recorded in the selection, and so in the result digest.
function coverage(result: RowResult) {
  return JSON.stringify({ ...result.selection, membership_reviewed:undefined });
}

function sameScan(a: ScanIdentity, b: Record<string,unknown>) {
  return a.scan_name === b.scan_name && a.sol === b.sol;
}

function verifyIdentity(source: SavedSource, result: RowResult) {
  const id = result.identity;
  if (source.kind === 'reference') {
    verifyReference(source,result);
    return id?.release_id === source.release_id && id.trace_revision_id === source.trace_revision_id;
  }
  if (source.kind === 'group') {
    const members = id?.members;
    return Array.isArray(members) && members.length === source.members.length &&
      source.members.every((m,i) => sameScan(m,members[i]) && members[i].point_indices === 'all');
  }
  if (!id || !sameScan(source.scan,id)) return false;
  if (source.kind === 'point') return id.point_index === source.point;
  if (source.kind === 'scan') return id.point_indices === 'all';
  const points = id.point_indices;
  return Array.isArray(points) && points.length === source.points.length && points.every((v,i) => v === source.points[i]);
}

function scanResolver(choices: Map<string,string>, signal: AbortSignal) {
  // Share lookups within one review only. Final confirmation starts over.
  const lists = new Map<string,Promise<ScanListItem[]>>();
  const details = new Map<string,Promise<ComparisonScan>>();
  async function read(identity: ScanIdentity, key: string) {
    const { scan_name, sol } = identity;
    const query = JSON.stringify([scan_name,sol]);
    if (!lists.has(query)) {
      lists.set(query,exactScans(scan_name,sol,params => getScans(params,signal),() => !signal.aborted,true));
    }
    const matches = (await lists.get(query)!).filter(m => m.scan_name === scan_name && m.sol_number === sol);
    signal.throwIfAborted();
    if (!matches.length) throw new Missing();
    const choice = choices.get(key);
    if (matches.length > 1 && !matches.some(m => m.id === choice)) return { key, identity, matches };
    const id = matches.length > 1 ? choice! : matches[0].id;
    if (choice && id !== choice) throw new Missing();
    if (!details.has(id)) details.set(id,getComparisonScan(id,signal));
    const detail = await details.get(id)!;
    signal.throwIfAborted();
    if (detail.scan.id !== id || detail.scan.sol_number !== sol || detail.scan.scan_name !== scan_name) throw new Missing();
    return detail;
  }

  return async function resolve(saved: SavedRow): Promise<Selection | AmbiguousScan> {
    const src = saved.source;
    if (src.kind === 'reference') return {source:src};
    if (src.kind === 'group') {
      const memberScans = [];
      for (const [i,identity] of src.members.entries()) {
        const chosen = await read(identity,saved.id+'/'+i);
        if ('matches' in chosen) return chosen;
        memberScans.push(chosen.scan);
      }
      if (new Set(memberScans.map(s => s.id)).size !== memberScans.length) {
        throw new Error('Choose each scan only once.');
      }
      const source: RowRequest['source'] = src.option === 'all_points'
        ? { kind:'group', option:src.option, members:memberScans.map(s => ({ id:s.id })), average:src.average }
        : { kind:'group', option:src.option, members:memberScans.map((s,i) => ({ kind:'scan', id:s.id, average:src.averages[i] })) };
      return { scan:memberScans[0],memberScans,source };
    }
    const detail = await read(src.scan,saved.id);
    if ('matches' in detail) return detail;
    const { scan, points } = detail;
    const ids = new Set(points.map(p => p.point_index));
    if (src.kind === 'point') {
      if (!ids.has(src.point)) throw new Missing();
      return { scan, source:{kind:'point',id:scan.id,point_index:src.point} };
    }
    if (src.kind === 'subset') {
      if (!src.points.every(i => ids.has(i))) throw new Missing();
      return {scan,source:{ kind:'subset',id:scan.id,point_indices:[...src.points],average:src.average }};
    }
    return {scan,source:{kind:'scan',id:scan.id,average:src.average}};
  };
}

function statusFor(saved: SavedRow, result: RowResult): NonNullable<ComparisonRow['opened']> {
  return {
    status:result.native_digest === saved.native ? 'Unchanged' : 'Changed',
    resultChanged:result.signal_digest !== saved.signal, fitNotRestored:saved.fitted,
  };
}

export async function reviewComparison(
  saved: SavedComparison, choices: Map<string,string>, signal: AbortSignal, prior?: RowReview[],
): Promise<RowReview[]> {
  const lookup = scanResolver(choices, signal);
  const mark = refusalMark();
  async function review(entry: SavedRow, previous?: ComparisonRow): Promise<RowReview> {
    try {
      signal.throwIfAborted();
      const resolved = await lookup(entry);
      if ('matches' in resolved) return { saved:entry, status:'Choose a scan', ambiguous:resolved };
      const { source, ...scans } = resolved;
      const request: RowRequest = {
        row_id:entry.id, revision:previous ? 2 : 1, source, recipe:entry.recipe,
        ...(previous ? {
          expected_source_digest:previous.result.source_digest,
          expected_native_digest:previous.result.native_digest,
          membership_reviewed:!!previous.result.selection.membership_incomplete,
        } : {}),
      };
      const result = await resolveComparisonRow(request,signal);
      signal.throwIfAborted();
      if (result.row_id !== entry.id || result.revision !== request.revision || result.fit ||
        !verifyIdentity(entry.source,result) || (previous && (
          previous.result.native_digest !== result.native_digest ||
          previous.result.source_digest !== result.source_digest ||
          previous.result.signal_digest !== result.signal_digest ||
          coverage(previous.result) !== coverage(result) ||
          (!previous.result.selection.membership_incomplete &&
            previous.result.result_digest !== result.result_digest)
        ))) throw new Error('Source changed. Refresh the selection.');
      const opened = statusFor(entry,result);
      return { saved:entry, status:opened.status, row:{...entry.presentation, ...scans, request, result, opened} };
    } catch (e) {
      discardRefusedReference(entry.source as RowRequest['source'],e);
      signal.throwIfAborted();
      if (e instanceof ApiError && e.status === 401) throw e;
      if (e instanceof Missing || (e instanceof ApiError && [403,404].includes(e.status))) {
        return { saved:entry, status:'No longer available' };
      }
      return {saved:entry,status:'Unavailable',message: e instanceof ApiError ? e.detail :
        e instanceof Error ? e.message : undefined};
    }
  }
  const results: RowReview[] = [];
  for (let i = 0; i < saved.rows.length;) {
    const size = saved.rows[i].source.kind === 'reference' && saved.rows[i+1]?.source.kind === 'reference' ? 1 : 2;
    signal.throwIfAborted();
    results.push(...await Promise.all(saved.rows.slice(i,i+size).map((entry,j) => review(entry,prior?.[i+j]?.row))));
    i += size;
  }
  return results.map((r): RowReview => r.row && refusedSince(mark,r.row.request.source)
    ? { saved:r.saved, status:'No longer available' } : r);
}

export function needsConfirmation(review: RowReview) {
  return review.status === 'Changed' || !!review.row?.opened?.resultChanged
    || !!review.row?.result.selection.membership_incomplete;
}

export function reviewedState(
  saved:SavedComparison, reviews:RowReview[], version: string | undefined, resetAxes=false,
): Omit<Comparison,'revision'> {
  if (reviews.length !== saved.rows.length || reviews.some((r,i) => !r.row || r.saved !== saved.rows[i])) {
    throw new Error('Resolve every spectrum before opening.');
  }
  const rows = reviews.map(r => r.row!);
  const { mode, activeId, page, outputs } = saved;
  const xRange = resetAxes ? undefined : saved.xRange;
  const options = !resetAxes ? saved.options : {
    ...saved.options,
    x_axis:{ ...saved.options.x_axis, minimum:undefined, maximum:undefined, interval:undefined },
    y_axis:{ ...saved.options.y_axis, minimum:undefined, maximum:undefined, interval:undefined },
  };
  let match = saved.match;
  if (match) {
    const measured = stack(rows,xRange,mode,match,options);
    if (!measured.valid || reviews.some((r,i) => r.status === 'Changed' || r.row?.opened?.resultChanged ||
      Math.abs(measured.scales[i]-r.saved.factor) > 1e-12 * Math.max(1,r.saved.factor))) match = undefined;
  }
  const geometry = stack(rows,xRange,mode,match,options);
  if (!geometry.valid || geometry.hidden || geometry.absent.length) throw new Error('Check the display settings.');
  return {
    rows, mode, activeId, page, outputs, xRange, match, options,
    matchCleared: !!saved.match && !match,
    pipelineChange: version && version !== saved.pipeline ? {previous:saved.pipeline,current:version} : undefined,
  };
}
