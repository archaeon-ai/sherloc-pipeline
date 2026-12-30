import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/svelte';
import { afterEach, beforeEach, expect, it, onTestFinished, vi } from 'vitest';
import { get } from 'svelte/store';
import * as api from '../../lib/api';
import { readComparisonFile } from '../../lib/compareArchive';
import { parseComparison } from '../../lib/compareDocument';
import { needsConfirmation, reviewComparison, reviewedState } from '../../lib/compareReopen';
import { addSelections, canUndo, clearComparison, comparison, exportRequest } from '../../lib/compareStore';
import { pointSelection } from '../../lib/compareSelection';
import type { ComparisonScan, RowRequest, RowResult } from '../../lib/compareTypes';
import type { ScanListItem } from '../../lib/types';
import OpenFile from './OpenFile.svelte';

const native='a'.repeat(64);
const signal='b'.repeat(64);
const source='c'.repeat(64);
const other='d'.repeat(64);
const stamp='2026-01-01T00:00:00Z';
const identity={ scan_name:'synthetic_detail',sol:9000 };
const scan={ id:'current-id',scan_name:identity.scan_name,sol_number:identity.sol,target:'Synthetic A' } as ComparisonScan['scan'];
const point={...identity,point_index:0};
const dataset = {
  schema_version:'sherloc-comparison/1',software:{pipeline:'previous'},
  account:{subject:'file-account',provider:'test'},created_utc:stamp,analysis_started_utc:stamp,analysis_completed_utc:stamp,
  csv:{filename:'spectra.csv',rows:5,sha256:other},
  configuration:{native_digests:{r1:native},source_digests:{r1:source},signal_digests:{r1:signal},result_digests:{r1:other}},
  nodes:[{
    id:'r1',kind:'point',count:5,parents:[] as string[],source:{ identity:point, intensity:[99,50] },
    selection:{
      selector:{kind:'point',id:'old-id',point_index:0},
      recipe:{
        region:'R1', level:'base', despike_method:'none', fitting:{domain:'minerals',curve:[134,135]},
        baseline:{method:'aspls',lam:1e6,max_iter:10,wavenumber_range:[700,730],raw:[12,13]},
      },
    },
    input_sha256_le_f64:native,axis:{x_sha256_le_f64:other},curve_sha256:other,
    fit:{provenance:{input_result_digest:other,input_sha256_le_f64:signal},peaks:[{intensity:44}]},
  }],
  display:{
    order:['r1'],active_id:'r1',mode:'overlay',
    rows:[{id:'r1',order:1,palette_slot:2,label:'Synthetic point',color_mode:'manual',color:'#3456AB',
      line_mode:'manual',line:'dot',scale_source:'manual',scale:3,manual_offset:-12,keep_own_settings:true}],
    axes:{x:{mode:'explicit',limits:[700,730]}},peak_match:null,
    options:{styles:{r1:{name:'Synthetic point',width_pt:1.25}},reverse_x:true,legend_position:'right',
      x_axis:{title:'Shift',interval:10},grid:'x',grid_line:'dotted',page:{preset:'two_columns',height_mm:97}},
  },
  outputs:[{format:'pdf',filename:'figure.pdf'},{format:'png',filename:'figure.png',dpi:360}],
};

function response(r:RowRequest):RowResult {
  return {
    row_id:r.row_id,revision:r.revision,identity:point,native_digest:native,signal_digest:signal,
    input_digest:native,source_digest:source,result_digest:other,fit:null,
    x:[700,710,720,730,740], y:[0,2,6,0,1], y_unit:'counts',
    axis:{unit:'cm-1',break_before:[],x_sha256_le_f64:other}, selection:{},
    label:'Synthetic A', path:['norm','base'],warnings:[],provenance:{application:{version:'current'}},
  } as unknown as RowResult;
}
const live = vi.fn(async (r: RowRequest) => response(r));
const detail = (id:string) => ({
  scan:{...scan,id},points:[0,2,6].map(point_index => ({point_index})),n_points:3,
} as ComparisonScan);
const button = (name:string) => screen.getByRole('button',{name});
const read = async (value:unknown=dataset) => {
  const file = new File([JSON.stringify(value)],'metadata.json',{type:'application/json'});
  await fireEvent.change(screen.getByLabelText(/metadata.json or comparison.zip/),{target:{files:[file]}});
};

beforeEach(() => {
  clearComparison();
  vi.clearAllMocks();
  HTMLDialogElement.prototype.showModal = function () { this.open=true; };
  HTMLDialogElement.prototype.close = function () { this.open=false; };
  vi.spyOn(api,'getScans').mockResolvedValue({schema_version:'1',total:1,offset:0,limit:200,scans:[scan as ScanListItem]});
  vi.spyOn(api,'getComparisonScan').mockImplementation(async id => detail(id));
  vi.spyOn(api,'resolveComparisonRow').mockImplementation(live);
});

afterEach(() => { cleanup(); clearComparison(); vi.restoreAllMocks(); });

it('resolves name, sol and actual index twice without transmitting the former account, keys, arrays or fit',async () => {
  render(OpenFile);
  await read();
  expect(await screen.findByText('Unchanged')).toBeVisible();
  expect(screen.getByText('Pipeline version changed')).toBeVisible();
  expect(screen.getByText('Fit not restored')).toBeVisible();
  expect(get(comparison).rows).toHaveLength(0);
  await fireEvent.click(button('Open'));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(1));
  expect(api.getScans).toHaveBeenCalledTimes(2);
  expect(api.getScans).toHaveBeenCalledWith({scan_name:identity.scan_name,sol:9000,offset:0,limit:200},expect.any(AbortSignal));
  expect(api.getComparisonScan).toHaveBeenCalledWith('current-id',expect.any(AbortSignal));
  expect(live).toHaveBeenCalledTimes(2);
  for (const [request] of live.mock.calls) {
    expect(request.source).toEqual({kind:'point',id:'current-id',point_index:0});
    expect(request.recipe).toEqual({region:'R1',level:'base',despike_method:'none',
      baseline:{method:'aspls',lam:1e6,max_iter:10,wavenumber_range:[700,730]}});
    expect(JSON.stringify(request)).not.toMatch(/old-id|file-account|intensity|curve|fitting|raw/);
  }
  expect(live.mock.calls[1][0].expected_source_digest).toBe(source);
  expect(get(canUndo)).toBe(false);
  const state=get(comparison);
  expect(state.pipelineChange).toEqual({previous:'previous',current:'current'});
  expect(state.rows[0].result.y).toEqual([0,2,6,0,1]);
  expect(state.rows[0].opened?.fitNotRestored).toBe(true);
  expect(exportRequest(state)).toMatchObject({
    outputs:[{format:'pdf'},{format:'png',dpi:360}],
    display:{active_id:'r1',x_limits:[700,730],mode:'overlay',manual_offsets:{r1:-12},
      manual_scales:{r1:3},palette_slots:{r1:2},keep_own_settings:['r1'],
      options:{reverse_x:true,legend_position:'right',grid:'x',grid_line:'dotted',page:{preset:'two_columns',height_mm:97},
        styles:{r1:{color:'#3456AB',line:'dot',width_pt:1.25,name:'Synthetic point'}}}},
  });
  await addSelections([pointSelection(scan,6)],new AbortController().signal,live);
  expect(get(comparison).rows.map(r => r.request.row_id)).toEqual(['r1','r2']);
});

it.each(['native_digest','signal_digest'] as const)('requires explicit review after a change in %s',async field => {
  vi.mocked(api.resolveComparisonRow).mockImplementation(async r => ({...response(r),[field]:other}));
  render(OpenFile);
  await read();
  expect(await screen.findByText(field==='native_digest'?'Changed':'Result changed')).toBeVisible();
  if (field==='signal_digest') expect(screen.getByText('Unchanged')).toBeVisible();
  expect(button('Open')).toBeDisabled();
  await fireEvent.click(screen.getByRole('checkbox'));
  await fireEvent.click(button('Open'));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(1));
});

it('requires a new review if an input changes between the preview and confirmation',async () => {
  vi.mocked(api.resolveComparisonRow).mockImplementationOnce(live)
    .mockImplementationOnce(async r => ({...response(r),native_digest:other}));
  render(OpenFile);
  await read();
  await screen.findByText('Unchanged');
  await fireEvent.click(button('Open'));
  expect(await screen.findByText('Unavailable')).toBeVisible();
  expect(button('Open')).toBeDisabled();
  expect(get(comparison).rows).toHaveLength(0);
});

it.each(['missing','forbidden','sparse'] as const)('retains the open comparison with a %s source and never selects a substitute',async condition => {
  await addSelections([pointSelection(scan,2)],new AbortController().signal,live);
  const before=get(comparison);
  live.mockClear();
  if (condition==='missing') vi.mocked(api.getScans).mockResolvedValue({schema_version:'1',total:0,offset:0,limit:200,scans:[]});
  if (condition==='forbidden') vi.mocked(api.getComparisonScan).mockRejectedValue(new api.ApiError(403,'forbidden','Withheld'));
  if (condition==='sparse') vi.mocked(api.getComparisonScan).mockResolvedValue({...detail(scan.id),points:[]});
  render(OpenFile);
  await read();
  expect(await screen.findByText('No longer available')).toBeVisible();
  expect(button('Open')).toBeDisabled();
  expect(screen.queryByText('Withheld')).toBeNull();
  expect(live).not.toHaveBeenCalled();
  await fireEvent.click(button('Cancel'));
  expect(get(comparison)).toBe(before);
});

it('reads all collision pages and requires the user to select an available scan',async () => {
  vi.mocked(api.getScans).mockImplementation(async (p = {}) => ({
    schema_version:'1',total:2,offset:p.offset!,limit:1,scans:[{...scan,id:p.offset?'second-id':'first-id'} as ScanListItem],
  }));
  render(OpenFile);
  await read();
  const choice=await screen.findByRole('combobox');
  expect(button('Open')).toBeDisabled();
  expect(live).not.toHaveBeenCalled();
  await fireEvent.change(choice,{target:{value:'second-id'}});
  await screen.findByText('Unchanged');
  await fireEvent.click(button('Open'));
  await waitFor(() => expect(get(comparison).rows[0]?.scan.id).toBe('second-id'));
  expect(live.mock.calls[0][0].source.id).toBe('second-id');
});

it('drops a late response after cancellation, even if the transport returns it',async () => {
  let complete!: () => void;
  vi.mocked(api.resolveComparisonRow).mockImplementationOnce(request=>new Promise(done=>{
    complete=()=>done(response(request));
  }));
  const {unmount}=render(OpenFile);
  await read();
  await waitFor(() => expect(api.resolveComparisonRow).toHaveBeenCalledOnce());
  unmount();
  expect(vi.mocked(api.resolveComparisonRow).mock.calls[0][1].aborted).toBe(true);
  complete();
  expect(get(comparison).rows).toHaveLength(0);
});

it.each([
  (d: typeof dataset) => d.schema_version='unsupported',
  (d: typeof dataset) => d.nodes[0].source.identity.point_index=1,
  (d: typeof dataset) => d.nodes[0].parents=['missing'],
  (d: typeof dataset) => d.display.order.push('r1'),
  (d: typeof dataset) => d.display.rows[0].scale=0,
  (d: typeof dataset) => d.display.rows[0].color='invalid',
  (d: typeof dataset) => d.outputs[1].dpi=1500,
  (d: typeof dataset) => d.outputs[0].filename='somewhere',
  (d: typeof dataset) => d.nodes[0].selection.recipe.baseline.wavenumber_range=[900,800],
])('rejects invalid documents before any source lookup',async edit => {
  const invalid=structuredClone(dataset);
  edit(invalid);
  render(OpenFile);
  await read(invalid);
  expect(await screen.findByRole('alert')).toBeVisible();
  expect(button('Open')).toBeDisabled();
  expect(api.getScans).not.toHaveBeenCalled();
});

it('rebuilds subset selections from explicit identity indices and never accepts an absent member',async () => {
  const node = dataset.nodes[0];
  const subset = {
    ...node,kind:'subset',fit:null,source:{identity:{...identity,point_indices:[0,2]}},
    selection:{...node.selection,selector:{kind:'subset',id:'untrusted',point_indices:[0,2],average:{method:'median'}}},
  };
  const saved=parseComparison({...dataset,nodes:[subset]});
  vi.mocked(api.resolveComparisonRow).mockImplementation(async r=>({...response(r),identity:subset.source.identity}));
  const reviews=await reviewComparison(saved,new Map(),new AbortController().signal);
  expect(needsConfirmation(reviews[0])).toBe(false);
  expect(reviews[0].row?.request.source).toEqual({kind:'subset',id:scan.id,point_indices:[0,2],average:{method:'median'}});
  expect(() => reviewedState(saved,[],undefined)).toThrow(/every spectrum/);
});

it('refuses a truncated archive before source access',async () => {
  const file=new File([new Uint8Array([80,75,3,4,255])],'comparison.zip');
  await expect(readComparisonFile(file,new AbortController().signal)).rejects.toThrow(/metadata.json/);
});

it.each(['all_points','scan_averages'] as const)('reconstructs %s groups by ordered member identities and current IDs', async option => {
  const members = [9000,9001].map(sol => ({ ...identity, sol, point_indices:'all' }));
  const ids = ['current-9000','current-9001'];
  const methods = [{method:'mean'},{method:'trim_mean',trim_pct:0.03}];
  const selection = {
    members,recipe:{ region:'R1',level:'norm',despike_method:'none' },
    selector:{kind:'group',option,members:members.map((_,i) => ({id:'discard-'+i,average:methods[i]})),
      ...(option === 'all_points' ? {average:{method:'median'}} : {})},
  };
  const group = {...dataset.nodes[0],kind:'group',selection,fit:null,source:{identity:{members}}};
  const saved = parseComparison({...dataset,nodes:[group]});
  vi.mocked(api.getScans).mockImplementation(async (params = {}) => ({
    schema_version:'1',total:1,offset:0,limit:200,
    scans:[{...scan,sol_number:params.sol,id:'current-'+params.sol} as ScanListItem],
  }));
  vi.mocked(api.getComparisonScan).mockImplementation(async id => ({
    ...detail(id),scan:{...scan,id,sol_number:Number(id.split('-')[1])},
  }));
  vi.mocked(api.resolveComparisonRow).mockImplementation(async r=>({
    ...response(r),identity:{members},result_digest:r.membership_reviewed ? native : other,
    selection:{membership_incomplete:true,membership_reviewed:!!r.membership_reviewed},
  } as unknown as RowResult));
  const reviewed = await reviewComparison(saved,new Map(),new AbortController().signal);
  expect(needsConfirmation(reviewed[0])).toBe(true);
  expect(reviewed[0].row?.memberScans?.map(s => s.id)).toEqual(ids);
  expect(reviewed[0].row?.request.source).toEqual(option === 'all_points'
    ? {kind:'group',option,members:ids.map(id=>({id})),average:{method:'median'}}
    : {kind:'group',option,members:ids.map((id,i)=>({kind:'scan',id,average:methods[i]}))});
  const confirmed = await reviewComparison(saved,new Map(),new AbortController().signal,reviewed);
  expect(confirmed[0].row?.request.membership_reviewed).toBe(true);
});

it('remeasures an unchanged match and clears it if any participating source changed', async () => {
  const saved = parseComparison(dataset);
  const first = saved.rows[0];
  first.presentation.displayScale=undefined;
  first.factor=1;
  const second={...first,id:'r2',factor:2,
    presentation:{...first.presentation,paletteSlot:1,style:{name:'Synthetic second'}}};
  saved.rows.push(second);
  saved.match={interval:[700,730],anchor_id:'r1'};
  const signal = new AbortController().signal;
  const resolvePair = (changed: boolean) => async (r:RowRequest) => ({
    ...response(r),
    y:r.row_id==='r1' ? [0,2,6,0,1] : [0,1,3,0,2],
    native_digest:changed && r.row_id==='r2' ? other : native,
  });
  vi.mocked(api.resolveComparisonRow).mockImplementation(resolvePair(false));
  const reviews=await reviewComparison(saved,new Map(),signal);
  expect(reviewedState(saved,reviews,'previous').match).toEqual(saved.match);
  vi.mocked(api.resolveComparisonRow).mockImplementation(resolvePair(true));
  const altered=await reviewComparison(saved,new Map(),signal);
  const next=reviewedState(saved,altered,'previous');
  expect(next.matchCleared).toBe(true);
  expect(next.match).toBeUndefined();
  expect(next.pipelineChange).toBeUndefined();
});

it('recognizes the numerical input of an early starting row independently of record revisions', async () => {
  const node = dataset.nodes[0];
  const earlier = parseComparison({
    ...dataset,
    configuration:{source_digests:{r1:source},result_digests:{r1:other}},
    nodes:[{...node,fit:null,input_sha256_le_f64:signal,
      selection:{...node.selection,recipe:{region:'R1',level:'norm',despike_method:'none'}}}],
  });
  vi.mocked(api.resolveComparisonRow).mockImplementation(async r=>({
    ...response(r),input_digest:signal,result_digest:native,
  }));
  const reviews=await reviewComparison(earlier,new Map(),new AbortController().signal);
  expect(reviews[0].status).toBe('Unchanged');
  expect(needsConfirmation(reviews[0])).toBe(false);
});

it('gives every opened row a fresh local id and never sends an identifier of the file', async () => {
  const two = JSON.parse(JSON.stringify(dataset).replaceAll('r1','ArchiveMarkerA'));
  const second = JSON.parse(JSON.stringify(two).replaceAll('ArchiveMarkerA','ArchiveMarkerB'));
  two.csv.rows = 10;
  two.nodes.push(second.nodes[0]);
  for (const name of Object.keys(two.configuration)) {
    Object.assign(two.configuration[name],second.configuration[name]);
  }
  two.display.order.push('ArchiveMarkerB');
  two.display.active_id = 'ArchiveMarkerB';
  two.display.rows.push({...second.display.rows[0],order:2,palette_slot:1,
    scale_source:'peak',scale:1});
  Object.assign(two.display.rows[0],{scale_source:'peak',scale:1});
  Object.assign(two.display.options.styles,second.display.options.styles);
  two.display.options.styles.ArchiveMarkerB.name = 'Synthetic second';
  two.display.peak_match = {rule:'endpoint-chord/1',participants:['ArchiveMarkerA','ArchiveMarkerB'],
    anchor_id:'ArchiveMarkerB',interval:[700,730]};
  render(OpenFile);
  await read(two);
  await waitFor(() => expect(button('Open')).toBeEnabled());
  await fireEvent.click(button('Open'));
  await waitFor(() => expect(live.mock.calls.length).toBeGreaterThanOrEqual(4));
  expect(JSON.stringify(live.mock.calls.map(c => c[0]))).not.toContain('ArchiveMarker');
  await waitFor(() => expect(get(comparison).rows).toHaveLength(2));
  const state = get(comparison);
  expect(state.rows.map(r => r.request.row_id)).toEqual(['r1','r2']);
  expect(state.activeId).toBe('r2');
  expect(state.match).toEqual({anchor_id:'r2',interval:[700,730]});
  await addSelections([pointSelection(scan,6)],new AbortController().signal,live);
  expect(get(comparison).rows.map(r => r.request.row_id)).toEqual(['r1','r2','r3']);
});

it('reports a changed result together with a changed source', async () => {
  vi.mocked(api.resolveComparisonRow).mockImplementation(async r =>
    ({...response(r),native_digest:other,signal_digest:other}));
  render(OpenFile);
  await read();
  expect(await screen.findByText('Changed')).toBeVisible();
  expect(screen.getByText('Result changed')).toBeVisible();
  await fireEvent.click(screen.getByRole('checkbox'));
  await fireEvent.click(button('Open'));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(1));
  expect(get(comparison).rows[0].opened).toMatchObject({status:'Changed',resultChanged:true});
});

it.each([
  ['changed',other,native,true],
  ['equal',source,other,false],
] as const)('judges a processed row of an earlier document with a %s prepared source and result',
  async (_, prepared, result, changed) => {
    // No signal digest, no fit and a baseline: nothing numerical proves the signal.
    const node = {...dataset.nodes[0],fit:null};
    const earlier = {...dataset,
      configuration:{native_digests:{r1:native},source_digests:{r1:source},result_digests:{r1:other}},
      nodes:[node]};
    vi.mocked(api.resolveComparisonRow).mockImplementation(async r =>
      ({...response(r),source_digest:prepared,result_digest:result}));
    render(OpenFile);
    await read(earlier);
    expect(await screen.findByText('Unchanged')).toBeVisible();
    expect(screen.queryByText('Result changed') !== null).toBe(changed);
    expect(screen.queryByRole('checkbox') !== null).toBe(changed);
    expect((button('Open') as HTMLButtonElement).disabled).toBe(changed);
  });

it('refuses to open if the averaged membership changed after review with the same signal', async () => {
  await addSelections([pointSelection(scan,2)],new AbortController().signal,live);
  const before = get(comparison);
  const covered = (n_used:number, n_requested:number, result_digest:string) => async (r:RowRequest) =>
    ({...response(r),result_digest,selection:{n_requested,n_used,omitted_indices:n_used<n_requested?[6]:[]}} as
      unknown as RowResult);
  vi.mocked(api.resolveComparisonRow).mockImplementationOnce(covered(2,2,other))
    .mockImplementationOnce(covered(2,3,native));
  render(OpenFile);
  await read();
  await screen.findByText('Unchanged');
  await fireEvent.click(button('Open'));
  expect(await screen.findByText('Unavailable')).toBeVisible();
  expect(button('Open')).toBeDisabled();
  expect(get(comparison)).toBe(before);
});

it.each(['result_digest','selection'] as const)('refuses a change of the %s alone between review and opening',
  async field => {
    vi.mocked(api.resolveComparisonRow).mockImplementationOnce(live).mockImplementationOnce(async r =>
      ({...response(r),[field]:field==='selection'?{n_requested:3}:native} as RowResult));
    render(OpenFile);
    await read();
    await screen.findByText('Unchanged');
    await fireEvent.click(button('Open'));
    expect(await screen.findByText('Unavailable')).toBeVisible();
    expect(get(comparison).rows).toHaveLength(0);
  });

it('looks up no source for an archive whose metadata fails its checksum', async () => {
  const name = 'metadata.json';
  const data = new Uint8Array(new TextEncoder().encode(JSON.stringify(dataset)));
  const names = [name,'spectra.csv','figure.svg'];
  const le = (size:number, ...fields:[number,number,number][]) => {
    const view = new DataView(new ArrayBuffer(size));
    for (const [at,width,value] of fields) width === 2 ? view.setUint16(at,value,true) : view.setUint32(at,value,true);
    return new Uint8Array(view.buffer);
  };
  const text = (value:string) => new Uint8Array(new TextEncoder().encode(value));
  // Stored entries with a CRC of 1, which matches none of them.
  const locals = names.map(n => [le(30,[0,4,0x04034b50],[14,4,1],[18,4,data.length],[22,4,data.length],
    [26,2,n.length]),text(n),data]);
  const size = (n:number) => 30 + names[n].length + data.length;
  const central = names.map((n,i) => [le(46,[0,4,0x02014b50],[16,4,1],[20,4,data.length],[24,4,data.length],
    [28,2,n.length],[42,4,names.slice(0,i).reduce((sum,_,j) => sum+size(j),0)]),text(n)]);
  const start = names.reduce((sum,_,i) => sum+size(i),0);
  const length = names.reduce((sum,n) => sum+46+n.length,0);
  const end = le(22,[0,4,0x06054b50],[8,2,3],[10,2,3],[12,4,length],[16,4,start]);
  const file = new File([...locals.flat(),...central.flat(),end],'comparison.zip');
  // The test document's Blob has no stream(); the browser's has.
  Object.defineProperty(Blob.prototype,'stream',{configurable:true,value(this:Blob) {
    const blob = this;
    return new ReadableStream<Uint8Array>({ start: controller => new Promise<void>(done => {
      const reader = new FileReader();
      reader.onload = () => {
        controller.enqueue(new Uint8Array(reader.result as ArrayBuffer));
        controller.close();
        done();
      };
      reader.readAsArrayBuffer(blob);
    }) });
  } });
  onTestFinished(() => { delete (Blob.prototype as { stream?: unknown }).stream; });
  render(OpenFile);
  await fireEvent.change(screen.getByLabelText(/metadata.json or comparison.zip/),{target:{files:[file]}});
  expect(await screen.findByRole('alert')).toHaveTextContent('Choose metadata.json or the original comparison ZIP.');
  expect(api.getScans).not.toHaveBeenCalled();
});
