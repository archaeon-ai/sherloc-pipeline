import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/svelte';
import { get } from 'svelte/store';
import * as api from '../../lib/api';
import { canUndo, comparison, clearComparison, exportRequest, undoComparison } from '../../lib/compareStore';
import { combinedSelection, editMembers, maskChoice, memberText } from '../../lib/compareGroups';
import { selections, type Pending } from '../../lib/compareSelection';
import type { ComparisonScan, GroupSource, RowRequest, RowResult } from '../../lib/compareTypes';
import type { ScanListItem } from '../../lib/types';
import Compare from './Compare.svelte';

vi.mock('plotly.js-basic-dist-min', () => ({ react: vi.fn(), purge: vi.fn() }));

const members: Pending[] = [12,9,11].map((n_points,i) => ({
  scan: {
    id: 's' + i, scan_name: 'synthetic_detail_' + (i+1), sol_number: 9000 + i, n_points, scan_type: 'detail',
    target: 'Synthetic rock A', ml_mask_count: 0, data_source: 'loupe', synthetic: true,
    shots_per_point: [300,500,900][i],
  } as ComparisonScan['scan'],
  mode: 'scan', indices: [], average: { method: 'trim_mean' },
}));

function answer(request: RowRequest) {
  const source = request.source;
  const record = { method: 'trim_mean', cut_per_tail: 1, requested_trim_pct: null };
  const grouped = source.kind === 'group';
  const selected = grouped ? source.members.map(m => members.find(g => g.scan.id === m.id)!) : [];
  const selection = grouped ? {
    option: source.option,
    n_requested: 32, n_used: 32,
    members: selected.map(({ scan },i) => ({
      sol: scan.sol_number, scan_name: scan.scan_name, n_used: scan.n_points,
      n_requested: scan.n_points, shots_per_point: scan.shots_per_point,
      omitted_indices: [], average: source.option === 'scan_averages' ? source.members[i].average : undefined,
    })),
    membership_incomplete: true,
    exposure: { mixed: true, per_shot: true, reference_count: 900, weight_basis: 'shots', unit: 'point', weights: [300,500,900] },
    average: source.option === 'all_points' ? { ...record, ...source.average } : undefined,
  } : {};
  return {
    row_id: request.row_id, revision: request.revision, selection, warnings: grouped ? ['Check membership.'] : [],
    source_digest: JSON.stringify(source), result_digest: JSON.stringify(source), native_digest: 'identity',
    x: [700,900,1100], y: [4,7,3], label: 'Synthetic rock A', path: ['norm'],
    axis: { unit: 'cm-1', break_before: [] }, y_unit: 'counts', provenance: {}, synthetic: true,
  } as unknown as RowResult;
}
beforeEach(() => {
  clearComparison();
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  HTMLDialogElement.prototype.close = function () { this.open = false; };
  vi.spyOn(api,'getScans').mockResolvedValue({
    scans: members.map(g => g.scan as ScanListItem), schema_version:'1', offset:0, limit:50, total:3,
  });
  vi.spyOn(api,'getComparisonScan').mockImplementation(async id => ({
    scan: members.find(g => g.scan.id === id)!.scan, points: [], n_points: 12,
  }));
  vi.spyOn(api,'resolveComparisonRow').mockImplementation(async r => answer(r));
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  clearComparison();
});

async function groupDraft() {
  render(Compare);
  await fireEvent.click(await screen.findByLabelText('Select 3 scans'));
  await fireEvent.click(await screen.findByLabelText('Average scans'));
}

it('uses one average for the entire pool and retains separate point selections', () => {
  const group=combinedSelection(members,'R1','all_points',{ method:'trim_mean',trim_pct:0 },'none')!;
  expect(group.source).toEqual({
    kind:'group',option:'all_points',members:[{id:'s0'},{id:'s1'},{id:'s2'}],
    average:{method:'trim_mean',trim_pct:0},
  });
  const draft: Pending[]=[{...members[0],mode:'each',indices:[0,2]},...members];
  expect(selections(draft,'R1',group).map(s=>s.source.kind)).toEqual(['point','point','group']);
  expect(selections(draft,'R1',null)).toHaveLength(5);
  expect(combinedSelection(members.slice(0,1),'R1','all_points',{method:'mean'},'none')).toBeNull();
  expect(maskChoice(members)).toBe('none');
  const mixed=[...members,{...members[0],scan:{...members[0].scan,ml_mask_count:1}}];
  expect(maskChoice(mixed)).toBeUndefined();
  expect(combinedSelection(mixed,'R1','scan_averages',{method:'mean'},maskChoice(mixed))).toBeNull();
});

it('waits for a group check, records membership review and edits the same row atomically', async () => {
  await groupDraft();
  const add=screen.getByRole('button',{name:'Add 1'});
  expect(add).toBeDisabled();
  expect(screen.getByLabelText('Across scans')).toHaveValue('all_points');
  await screen.findByText('Check membership.');
  await fireEvent.click(add);
  await waitFor(() => expect(get(comparison).rows).toHaveLength(1));
  const row=get(comparison).rows[0];
  expect(row.request.membership_reviewed).toBe(true);
  expect(editMembers(row).map(g=>g.scan.id)).toEqual(['s0','s1','s2']);
  expect(memberText(row.result.selection)[0]).toContain('12 points · 300 shots per point');
  const id=row.request.row_id;
  await fireEvent.click(screen.getByRole('button',{name:'Edit scans'}));
  const edit=within(screen.getByRole('dialog',{name:'Edit scans'}));
  await fireEvent.change(edit.getByLabelText('Across scans'),{target:{value:'scan_averages'}});
  await fireEvent.change(edit.getAllByLabelText('Average')[1],{target:{value:'median'}});
  const apply=edit.getByRole('button',{name:'Apply'});
  await waitFor(() => expect(apply).toBeEnabled());
  await fireEvent.click(apply);
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
  const updated=get(comparison).rows[0];
  expect(updated.request.row_id).toBe(id);
  expect(updated.paletteSlot).toBe(row.paletteSlot);
  expect(screen.getByText(/Weight 500\/1700/)).toBeInTheDocument();
  const source=exportRequest(get(comparison)).rows[0].request.source as GroupSource;
  expect(source).toEqual({kind:'group', option:'scan_averages',members:[
    {kind:'scan',id:'s0',average:{method:'trim_mean'}},
    {kind:'scan',id:'s1',average:{method:'median'}},
    {kind:'scan',id:'s2',average:{method:'trim_mean'}},
  ]});
  await undoComparison(new AbortController().signal,api.resolveComparisonRow);
  expect(get(comparison).rows[0].request.source).toEqual(row.request.source);
});

interface Held { request: RowRequest; signal?: AbortSignal; done: () => void; fail: (cause: unknown) => void }

// A kept point of the first scan beside a group whose check has not come back.
async function pendingGroup() {
  vi.mocked(api.getComparisonScan).mockImplementation(async id => ({
    scan: members.find(g => g.scan.id === id)!.scan, n_points: 12,
    points: [{ point_index: 0 }] as ComparisonScan['points'],
  }));
  const held: Held[] = [];
  vi.mocked(api.resolveComparisonRow).mockImplementation((request, signal) => new Promise((resolve, reject) => {
    held.push({ request, signal, done: () => resolve(answer(request)), fail: reject });
  }));
  await fireEvent.click(await screen.findByText('synthetic_detail_1',{selector:'.scan span'}));
  await fireEvent.click(await screen.findByRole('button',{name:'Point 0'}));
  await fireEvent.click(screen.getByLabelText('Select 3 scans'));
  await fireEvent.click(await screen.findByLabelText('Average scans'));
  await waitFor(() => expect(held.some(h => h.request.source.kind === 'group')).toBe(true));
  const checks = () => held.filter(h => h.request.source.kind === 'group' && !h.signal?.aborted);
  return { held, checks };
}

it('finishes the check of a group while a kept point is previewed', async () => {
  render(Compare);
  const { held, checks } = await pendingGroup();
  await fireEvent.click(screen.getByRole('button',{name:'Preview point 0 on sol 9000'}));
  await waitFor(() => expect(held.at(-1)!.request.source.kind).toBe('point'));
  held.filter(h => !h.signal?.aborted).forEach(h => h.done());
  await waitFor(() => expect(checks()).toHaveLength(1));
  held.filter(h => !h.signal?.aborted).forEach(h => h.done());
  await waitFor(() => expect(screen.getByRole('button',{name:'Add 2'})).toBeEnabled());
});

it.each(['before','after'])('finishes the check of a group when a kept point is removed %s its preview', async when => {
  render(Compare);
  const { checks } = await pendingGroup();
  if (when === 'after') await fireEvent.click(screen.getByRole('button',{name:'Preview point 0 on sol 9000'}));
  await fireEvent.click(screen.getAllByRole('button',{name:'Remove selection for sol 9000'})[0]);
  await waitFor(() => expect(checks()).toHaveLength(1));
  checks()[0].done();
  await waitFor(() => expect(screen.getByRole('button',{name:'Add 1'})).toBeEnabled());
});

it('finishes the check of a group when selecting all matching scans fails', async () => {
  const held: Held[] = [];
  render(Compare);
  for (const name of ['synthetic_detail_1','synthetic_detail_2']) {
    await fireEvent.click(await screen.findByText(name,{selector:'.scan span'}));
    await fireEvent.click(await screen.findByRole('button',{name:'Scan average'}));
  }
  vi.mocked(api.resolveComparisonRow).mockImplementation((request, signal) => new Promise((resolve, reject) => {
    held.push({ request, signal, done: () => resolve(answer(request)), fail: reject });
  }));
  await fireEvent.click(screen.getByLabelText('Average scans'));
  await waitFor(() => expect(held).toHaveLength(1));
  vi.mocked(api.getScans).mockRejectedValueOnce(new Error('Search unavailable'));
  await fireEvent.click(screen.getByLabelText('Select 3 scans'));
  await screen.findByText('Search unavailable');
  const checks = held.filter(h => !h.signal?.aborted);
  expect(checks).toHaveLength(1);
  checks[0].done();
  await waitFor(() => expect(screen.getByRole('button',{name:'Add 1'})).toBeEnabled());
});

it('ends the check of a group when the picker is canceled', async () => {
  await groupDraft();
  await screen.findByText('Check membership.');
  await fireEvent.click(screen.getByRole('button',{name:'Add 1'}));
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
  const before = get(comparison);
  await fireEvent.click(screen.getByRole('button',{name:/Add spectra/}));
  const { held, checks } = await pendingGroup();
  await fireEvent.click(screen.getByRole('button',{name:'Preview point 0 on sol 9000'}));
  await waitFor(() => expect(checks()).toHaveLength(1));
  await fireEvent.click(screen.getByRole('button',{name:'Cancel'}));
  held.forEach(h => h.fail(new api.ApiError(403,'forbidden','Not available in this tier.')));
  await new Promise(done => setTimeout(done));
  expect(get(comparison)).toBe(before);
  expect(get(canUndo)).toBe(true);
  expect(held.every(h => h.signal?.aborted)).toBe(true);
});

it('keeps the comparison when an edited group is refused for an unavailable ancestor', async () => {
  await groupDraft();
  await screen.findByText('Check membership.');
  await fireEvent.click(screen.getByRole('button',{name:'Add 1'}));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(1));
  const before=get(comparison);
  vi.mocked(api.resolveComparisonRow).mockRejectedValue(
    new api.ApiError(422,'invalid','A related scan is unavailable in this tier.'));
  await fireEvent.click(screen.getByRole('button',{name:'Edit scans'}));
  const edit=within(screen.getByRole('dialog',{name:'Edit scans'}));
  await edit.findByText(/A related scan is unavailable/);
  expect(edit.getByRole('button',{name:'Apply'})).toBeDisabled();
  expect(get(comparison)).toBe(before);
});

it('leaves malformed point input behind when scans are combined', async () => {
  render(Compare);
  await fireEvent.click(await screen.findByLabelText('Select 3 scans'));
  await waitFor(() => expect(screen.getByRole('button',{name:'Add 3'})).toBeEnabled());
  await fireEvent.click(screen.getByText('synthetic_detail_1',{selector:'.scan span'}));
  await fireEvent.input(await screen.findByLabelText('Points'),{target:{value:'5'}});
  expect(screen.getByRole('alert')).toHaveTextContent(/unavailable/);
  await fireEvent.click(screen.getByLabelText('Average scans'));
  await screen.findByText('Check membership.');
  await waitFor(() => expect(screen.getByRole('button',{name:'Add 1'})).toBeEnabled());
});

it('a method edit invalidates a late group preview, and a failed member stays visible', async () => {
  let finish!: () => void;
  vi.mocked(api.resolveComparisonRow).mockImplementation(r => {
    if (r.source.kind==='group' && r.source.average?.method==='trim_mean') {
      return new Promise(resolve => { finish=()=>resolve(answer(r)); });
    }
    if (r.source.kind==='group') return Promise.reject(new api.ApiError(422,'invalid','Axes differ.'));
    return Promise.resolve(answer(r));
  });
  await groupDraft();
  await waitFor(()=>expect(finish).toBeDefined());
  await fireEvent.change(screen.getByLabelText('Average'),{target:{value:'mean'}});
  finish();
  await screen.findByText('Axes differ.');
  expect(screen.getByRole('button',{name:'Add 1'})).toBeDisabled();
  expect(screen.queryByText('Check membership.')).toBeNull();
  await fireEvent.click(screen.getByLabelText('Average scans'));
  expect(screen.getByRole('button',{name:'Add 3'})).toBeEnabled();
  expect(get(comparison).rows).toHaveLength(0);
});
