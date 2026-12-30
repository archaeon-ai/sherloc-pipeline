import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/svelte';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';
import { tick } from 'svelte';
import * as api from '../../lib/api';
import { rowLabels } from '../../lib/compareFormat';
import { measure, nearest, stack } from '../../lib/compareDisplay';
import { conciseWarnings, referenceRecipe, referenceSelection, referenceWarnings, sourceCredits } from '../../lib/compareReferences';
import { pointSelection } from '../../lib/compareSelection';
import {
  addSelections, applyRecipe, canUndo, clearComparison, comparison, discardRefusedReference,
  exportRequest, processTargets, removeRow, setKeepOwn, undoComparison,
} from '../../lib/compareStore';
import OpenFile from './OpenFile.svelte';
import Picker from './Picker.svelte';
import type { ComparisonScan, Proof, RowRequest, RowResult } from '../../lib/compareTypes';
import type { ComparisonReference, ConfigResponse, ScanListItem } from '../../lib/types';
import { appConfig, clearSessionState } from '../../lib/stores';
import Compare from './Compare.svelte';

vi.mock('plotly.js-basic-dist-min', () => ({ react:vi.fn(),purge:vi.fn() }));

const release='a'.repeat(64);
const config={ access_mode:'internal',tier:'team',capabilities:{comparison:true,references:true},
  reference_release_id:release } as ConfigResponse;
const baseline={method:'aspls',lam:1e6,max_iter:10};
const scan={id:'synthetic',scan_name:'synthetic_detail',target:'Synthetic A',sol_number:9000,synthetic:true} as ComparisonScan['scan'];

function record(name:string,index:number,normalized=false):ComparisonReference {
  return {
    sample_name:name, sample_form:'Powder',instrument:'Synthetic instrument',record_id:'record-'+index,
    file_id:'file-'+index,trace_index:0,point_count:4,modality:'raman',x_unit:'cm-1',x_quantity:'raman_shift',
    y_unit:'counts',x_evidence:'Synthetic axis',excitation_value:248.6,excitation_unit:null,
    release_id:release,trace_revision_id:String(index).padStart(64,'0'),source_digest:'source-'+index,
    available_levels:normalized ? ['supplied','norm','base']:['supplied'],
    baseline_defaults:normalized ? {...baseline,wavenumber_range:null} : null,
    source_processing_state:'unknown',column_role:normalized ? 'measurement':'source_mean',
    evidence:{ numeric_export:true,citation_export:true,saturated:false,
      normalization_basis:normalized ? 'Synthetic basis':null },
    citation_text:'Synthetic publication '+index,license_identifier:'TEST-ONLY',license_source:'Synthetic permission',
  } as ComparisonReference;
}
const entries=[record('Mineral A',1),record('Mineral B',2),record('Mineral C',3,true)];
const ref = (i:number) => referenceSelection({item:entries[i],level:'supplied'});

function result(r:RowRequest):RowResult {
  const src=r.source;
  const item=src.kind==='reference'?entries.find(v=>v.trace_revision_id===src.trace_revision_id):undefined;
  const level=r.recipe.level;
  return {
    row_id:r.row_id,revision:r.revision,reference:item,source_digest:item?.source_digest ?? 'scan',
    native_digest:'native-'+r.row_id,result_digest:level+r.row_id, selection:{},
    x:[700,750,800,820],y:level==='base'?[0,0,3,0]:[1,1,4,1],
    axis:{unit:'cm-1',break_before:[],median_spacing:50,repeated_adjacent:0},
    defaults:{baseline,modz:{}}, warnings:[],provenance:{}, level,
    y_unit:item?'counts':'au', synthetic:!item,
    label:item?.sample_name ?? 'Synthetic point', path:level==='supplied'?['As supplied']:level==='base'?['norm','base']:['norm'],
  } as unknown as RowResult;
}
const resolve=vi.fn(async (r:RowRequest)=>result(r));
const button = (name:string|RegExp) => screen.getByRole('button',{name});
const add = async () => {
  await addSelections([pointSelection(scan,0),ref(0),ref(1)],new AbortController().signal,resolve);
  resolve.mockClear();
};

beforeEach(() => {
  clearComparison();
  vi.clearAllMocks();
  appConfig.set(config);
  HTMLDialogElement.prototype.showModal=function(){this.open=true;};
  HTMLDialogElement.prototype.close=function(){this.open=false;};
  vi.spyOn(api,'getScans').mockResolvedValue({schema_version:'1',scans:[scan as ScanListItem],total:1,offset:0,limit:50});
  vi.spyOn(api,'getComparisonScan').mockResolvedValue({scan,points:[{point_index:0}],n_points:1} as ComparisonScan);
  vi.spyOn(api,'searchComparisonReferences').mockImplementation(async q=>({
    items:entries.filter(r=>r.sample_name.includes(q.q ?? '')),next_cursor:null,
  }));
  vi.spyOn(api,'getComparisonReference').mockRejectedValue(new Error('Unexpected native read'));
  vi.spyOn(api,'resolveComparisonRow').mockImplementation(resolve);
});

afterEach(() => { cleanup(); vi.restoreAllMocks(); clearSessionState(); });

it.each([
  {...config,access_mode:'public'},
  {...config,tier:'public'},
  {...config,reference_release_id:null},
  {...config,capabilities:{comparison:true,references:false}},
  {...config,capabilities:{comparison:false,references:true}},
])('omits the Library tab outside the approved tier and release',async policy => {
  appConfig.set(policy as ConfigResponse);
  render(Compare);
  await screen.findByRole('button',{name:/synthetic_detail/});
  expect(screen.queryByRole('button',{name:'Library'})).toBeNull();
  expect(api.searchComparisonReferences).not.toHaveBeenCalled();
  expect(api.getComparisonReference).not.toHaveBeenCalled();
});

it('keeps an unavailable export projection out of a configured read release',async () => {
  vi.mocked(api.searchComparisonReferences).mockRejectedValue(new api.ApiError(404,'disabled','Unavailable'));
  render(Compare);
  await screen.findByRole('button',{name:/synthetic_detail/});
  expect(api.searchComparisonReferences).toHaveBeenCalledOnce();
  expect(screen.queryByRole('button',{name:'Library'})).toBeNull();
  expect(api.getComparisonReference).not.toHaveBeenCalled();
});

it('keeps a point and two checked references across filters and reads native rows only on Add',async () => {
  render(Compare);
  const dlg=within(screen.getByRole('dialog',{name:'Add spectra'}));
  await fireEvent.click(await dlg.findByRole('button',{name:/synthetic_detail/}));
  await fireEvent.click(await dlg.findByRole('button',{name:'Point 0'}));
  await fireEvent.click(button('Library'));
  await fireEvent.input(dlg.getByLabelText('Sample'),{target:{value:'Mineral A'}});
  await fireEvent.click(await dlg.findByRole('checkbox',{name:'Select Mineral A file-1:0'}));
  expect(dlg.getByRole('combobox',{name:'Level'})).toBeDisabled();
  expect(dlg.getByText('Synthetic publication 1')).toBeVisible();
  await fireEvent.input(dlg.getByLabelText('Sample'),{target:{value:'Mineral B'}});
  await fireEvent.click(await dlg.findByRole('checkbox',{name:'Select Mineral B file-2:0'}));
  expect(dlg.getByRole('button',{name:'Remove Mineral A file-1:0'})).toBeVisible();
  expect(dlg.getByRole('button',{name:'Fluorescence'})).toBeDisabled();
  expect(resolve.mock.calls.filter(([r])=>r.source.kind==='reference')).toHaveLength(0);
  expect(api.getComparisonReference).not.toHaveBeenCalled();
  await fireEvent.click(button('Add 3'));
  await waitFor(()=>expect(get(comparison).rows).toHaveLength(3));
  const rows=get(comparison).rows;
  expect(rows.map(r=>r.request.source.kind)).toEqual(['point','reference','reference']);
  expect(rows[1].scan).toBeUndefined();
  expect(rows[1].request.expected_source_digest).toBe(entries[0].source_digest);
  expect(stack(rows).label).toBe('Intensity (source units, offset)');
  expect(screen.getByText(/Instrument settings and processing/)).toBeVisible();
  await fireEvent.click(button(/2 Mineral A/));
  expect(screen.getByText('Selected reference')).toBeVisible();
  expect(screen.queryByRole('button',{name:'Process'})).toBeNull();
  expect(screen.queryByText('Keep own settings')).toBeNull();
  expect(screen.queryByText('Fit Spectrum')).toBeNull();
  expect(screen.getByText('Synthetic publication 1')).toBeVisible();
  const out=exportRequest(get(comparison));
  expect(JSON.stringify(out)).not.toMatch(/citation|raw_path|Synthetic publication/);
  expect(out.rows[1].request.source).toEqual({kind:'reference',release_id:release,trace_revision_id:entries[0].trace_revision_id});
});

it('keeps laboratory measurements outside shared processing and rejects unsupported individual steps',async () => {
  await add();
  const before=get(comparison);
  expect(processTargets(before.rows,'r1',true)).toEqual([before.rows[0]]);
  setKeepOwn('r2',true);
  expect(get(comparison)).toBe(before);
  const recipe={...before.rows[0].request.recipe,level:'base' as const,baseline};
  await applyRecipe('r1',true,recipe,resolve);
  expect(resolve).toHaveBeenCalledOnce();
  expect(get(comparison).rows[1]).toBe(before.rows[1]);
  expect(get(comparison).rows[2]).toBe(before.rows[2]);
  await expect(applyRecipe('r2',false,recipe,resolve)).rejects.toThrow(/documented/);
  await expect(applyRecipe('r2',true,recipe,resolve)).rejects.toThrow(/documented/);
  expect(()=>referenceRecipe({item:entries[0],level:'norm'})).toThrow(/unavailable/);
  expect(resolve).toHaveBeenCalledOnce();
});

it('uses the explicitly supported shared baseline with no implicit cleaning or fit',async () => {
  const choice=referenceSelection({item:entries[2],level:'norm'});
  await addSelections([choice],new AbortController().signal,resolve);
  render(Compare);
  const level=screen.getByRole('combobox',{name:'Level'});
  await fireEvent.change(level,{target:{value:'base'}});
  await fireEvent.input(screen.getByLabelText('Iterations'),{target:{value:'18'}});
  await fireEvent.click(button('Apply'));
  await waitFor(()=>expect(get(comparison).rows[0].result.level).toBe('base'));
  expect(resolve.mock.calls.at(-1)![0].recipe).toEqual({
    region:'R1',level:'base',despike_method:'none',baseline:{...baseline,max_iter:18},
  });
  expect(screen.getByRole('option',{name:'norm → bkg → base'})).toBeDisabled();
  expect(screen.queryByText('Despike')).toBeNull();
  expect(screen.queryByText('Fit Spectrum')).toBeNull();
});

it('serializes reference reads, refuses a partial result and never treats two revisions as duplicates', async () => {
  let running=0, maximum=0;
  const read=async (r:RowRequest)=>{
    running++;
    maximum=Math.max(maximum,running);
    await Promise.resolve();
    running--;
    return result(r);
  };
  await addSelections([ref(0),ref(1),ref(0),ref(2)],new AbortController().signal,read);
  expect(maximum).toBe(1);
  const rows=get(comparison).rows;
  expect(rows).toHaveLength(3);
  expect(rowLabels(rows.map(r=>({...r,result:{...r.result,label:'Same sample'}})))).toEqual([
    'Same sample · file-1:0','Same sample · file-2:0','Same sample · file-3:0',
  ]);
  clearComparison();
  await expect(addSelections([ref(0),ref(1)],new AbortController().signal,async r=>
    r.row_id==='r1' ? result(r) : {...result(r),reference:undefined})).rejects.toThrow(/Reference changed/);
  expect(get(comparison).rows).toHaveLength(0);
});

it('clears visible arrays and undo entries if the reference release changes',async () => {
  await add();
  render(Compare);
  expect(get(canUndo)).toBe(true);
  appConfig.set({...config,reference_release_id:'4'.repeat(64)});
  await tick();
  expect(get(comparison).rows).toHaveLength(0);
  expect(get(canUndo)).toBe(false);
  expect(screen.getByRole('alert')).toHaveTextContent('Reference trace unavailable.');
  expect(screen.queryByRole('img')).toBeNull();
  expect(screen.queryByText('Mineral A')).toBeNull();
  expect(button('Export')).toBeDisabled();
});

it('shows source credits and discards the whole selection on denial after proof',async () => {
  await add();
  vi.spyOn(api,'proofComparison').mockResolvedValue({
    revision:get(comparison).revision,proof_digest:'reviewed',preview_png:'AA==',warnings:[],
    account:{subject:'synthetic',provider:'dev',tier:'team',synthetic:true},
    display:{page:{font:'Test',fallback_fonts:{},width_mm:90,height_mm:76,text_pt:8,axes_width_pt:0.5},
      rows:[{id:'r1',label:'Synthetic',width_pt:0.75,offset:0}]},
  } as Proof);
  vi.spyOn(api,'downloadComparison').mockRejectedValue(new api.ApiError(404,'unavailable','Reference trace unavailable.'));
  render(Compare);
  await fireEvent.click(button('Export'));
  const dlg=within(screen.getByRole('dialog',{name:'Export'}));
  expect(await dlg.findByText('Synthetic publication 1')).toBeVisible();
  expect(dlg.getByText('Synthetic publication 2')).toBeVisible();
  await fireEvent.click(button('Download'));
  await waitFor(()=>expect(get(comparison).rows).toHaveLength(0));
  expect(get(canUndo)).toBe(false);
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(button('Export')).toBeDisabled();
});


it('groups shared credits only when both the citation and permission match',() => {
  const replica={...entries[0],file_id:'replica'};
  const credits=sourceCredits([entries[0],replica,entries[1],{...replica,license_identifier:'Other'}]);
  expect(credits).toHaveLength(3);
  expect(credits[0].labels).toHaveLength(2);
  expect(credits[0].labels[1]).toContain('replica:0');
  expect(conciseWarnings(['Excitation unit unstated.','Excitation differs or is unstated.',
    'Resolution unstated.','Resolution differs or is unstated.'])).toEqual(['Excitation unit unstated.','Resolution unstated.']);
});

const signal = () => new AbortController().signal;
const refused = (detail='Reference trace unavailable') => new api.ApiError(404,'not_found',detail);
const withdrawn = async (r:RowRequest) => {
  if (r.source.kind==='reference') throw refused();
  return result(r);
};
const noArrays = () => {
  expect(get(comparison).rows).toHaveLength(0);
  expect(get(comparison).referenceUnavailable).toBe(true);
  expect(get(canUndo)).toBe(false);
};

it.each([
  'References are disabled','Reference release unavailable','Reference trace unavailable',
  'Reference file unavailable','Comparison references unavailable',
])('drops the held copy when adding it again is refused: %s',async detail => {
  await addSelections([ref(0)],signal(),resolve);
  await expect(addSelections([ref(0)],signal(),async () => { throw refused(detail); })).rejects.toThrow();
  noArrays();
});

it.each(['References are disabled','Comparison references unavailable','Reference release unavailable'])(
  'drops every reference when adding another one of the release is refused: %s',async detail => {
  await addSelections([ref(0),ref(1)],signal(),resolve);
  removeRow('r1');
  await expect(addSelections([ref(2)],signal(),async () => { throw refused(detail); })).rejects.toThrow();
  noArrays();
});

it('drops references that only an undo entry holds when the library is refused',async () => {
  await addSelections([pointSelection(scan,0),ref(0)],signal(),resolve);
  removeRow('r2');
  await expect(addSelections([ref(2)],signal(),
    async () => { throw refused('Comparison references unavailable'); })).rejects.toThrow();
  noArrays();
});

it('drops the held references when a library search is refused',async () => {
  await addSelections([ref(0)],signal(),resolve);
  vi.mocked(api.searchComparisonReferences).mockRejectedValue(refused('Comparison references unavailable'));
  render(Picker);
  await waitFor(()=>expect(api.searchComparisonReferences).toHaveBeenCalled());
  await waitFor(noArrays);
});

it('adds nothing when a library search is refused while Add still reads a scan',async () => {
  render(Compare);
  const dlg=within(screen.getByRole('dialog',{name:'Add spectra'}));
  await fireEvent.click(await dlg.findByRole('button',{name:/synthetic_detail/}));
  await fireEvent.click(await dlg.findByRole('button',{name:'Point 0'}));
  await fireEvent.click(button('Library'));
  await fireEvent.click(await dlg.findByRole('checkbox',{name:'Select Mineral A file-1:0'}));
  let finish=() => {};
  vi.mocked(api.resolveComparisonRow).mockClear().mockImplementation(async r => {
    if (r.source.kind==='point') await new Promise<void>(done => { finish=done; });
    return result(r);
  });
  // The changed filter starts its search a moment after Add has begun to read.
  vi.mocked(api.searchComparisonReferences).mockRejectedValue(refused('Comparison references unavailable'));
  await fireEvent.input(dlg.getByLabelText('Sample'),{target:{value:'Mineral'}});
  await fireEvent.click(button('Add 2'));
  await waitFor(()=>expect(api.resolveComparisonRow).toHaveBeenCalledTimes(2));
  expect(await dlg.findByText('Unavailable')).toBeVisible();
  finish();
  expect(await dlg.findByText('Reference trace unavailable.')).toBeVisible();
  expect(get(comparison).rows).toHaveLength(0);
  expect(get(canUndo)).toBe(false);
});

it('acts on a refusal that arrived before Add was canceled',async () => {
  await addSelections([ref(0)],signal(),resolve);
  await addSelections([ref(1)],signal(),resolve);
  const controller=new AbortController();
  const adding=addSelections([ref(0),pointSelection(scan,0)],controller.signal,async (r,stop) => {
    if (r.source.kind==='reference') throw refused();
    return new Promise((_,reject) => stop.addEventListener('abort',() => reject(stop.reason)));
  });
  const ended=expect(adding).rejects.toMatchObject({name:'AbortError'});
  await tick();
  controller.abort();
  await ended;
  noArrays();
});

it('drops the held copies when undoing a removal is refused',async () => {
  await addSelections([ref(0),ref(1)],signal(),resolve);
  removeRow('r1');
  await expect(undoComparison(signal(),withdrawn)).rejects.toThrow();
  noArrays();
});

it('keeps the comparison when a reference held nowhere is refused',async () => {
  await addSelections([pointSelection(scan,0),ref(0)],signal(),resolve);
  const before=get(comparison);
  await expect(addSelections([ref(1)],signal(),withdrawn)).rejects.toThrow();
  expect(get(comparison)).toBe(before);
});

const hex = (c:string) => c.repeat(64);
const identity = {scan_name:scan.scan_name,sol:scan.sol_number,point_index:0};
function savedFile(withPoint=false,release_id=release) {
  const source={release_id,trace_revision_id:entries[0].trace_revision_id};
  const reference={
    id:'r1',kind:'reference',source:{identity:source,reference:source},
    selection:{recipe:{region:'R1',level:'supplied',despike_method:'none'}},
  };
  const point={
    id:'r2',kind:'point',source:{identity},
    selection:{selector:{kind:'point',id:'old',point_index:0},recipe:{region:'R1',level:'norm',despike_method:'none'}},
  };
  const nodes=(withPoint ? [reference,point] : [reference]).map(n => ({
    ...n,count:4,parents:[],input_sha256_le_f64:hex('a'),axis:{x_sha256_le_f64:hex('b')},curve_sha256:hex('b'),fit:null,
  }));
  const ids=nodes.map(n => n.id);
  const table=(value:string) => Object.fromEntries(ids.map(id => [id,hex(value)]));
  const stamp='2026-01-01T00:00:00Z';
  return new File([JSON.stringify({
    schema_version:'sherloc-comparison/1',software:{pipeline:'synthetic'},
    account:{subject:'synthetic',provider:'test'},created_utc:stamp,analysis_started_utc:stamp,
    analysis_completed_utc:stamp,csv:{filename:'spectra.csv',rows:4*nodes.length,sha256:hex('d')},
    configuration:{native_digests:table('a'),signal_digests:table('a'),source_digests:table('c'),
      result_digests:table('c')},nodes,
    display:{
      order:ids,active_id:'r1',mode:'stack',axes:{x:{mode:'automatic'}},peak_match:null,
      rows:ids.map((id,i) => ({id,order:i+1,palette_slot:i,label:'Saved '+id,scale_source:'native',scale:1,
        manual_offset:0,keep_own_settings:false})),
    },
    outputs:[{format:'svg',filename:'figure.svg'}],
  })],'metadata.json',{type:'application/json'});
}
const saved = (r:RowRequest):RowResult => ({
  ...result(r),identity:r.source.kind==='reference'
    ? {release_id:r.source.release_id,trace_revision_id:r.source.trace_revision_id} : identity,
  native_digest:hex('a'),signal_digest:hex('a'),
} as unknown as RowResult);
const open = (withPoint=false,from=release) => fireEvent.change(screen.getByLabelText(/metadata.json or comparison.zip/),
  {target:{files:[savedFile(withPoint,from)]}});

it('opens no reference that was refused while the other spectra of the file were read',async () => {
  let finish=() => {};
  vi.mocked(api.resolveComparisonRow).mockImplementation(async r => {
    if (r.source.kind==='point') await new Promise<void>(done => { finish=done; });
    return saved(r);
  });
  render(OpenFile);
  await open(true);
  await waitFor(()=>expect(api.resolveComparisonRow).toHaveBeenCalledTimes(2));
  discardRefusedReference({kind:'reference',release_id:release},refused('Comparison references unavailable'));
  finish();
  expect(await screen.findByText('No longer available')).toBeVisible();
  expect(button('Open')).toBeDisabled();
});

it('keeps the comparison when a file asks for the same trace of another release',async () => {
  await addSelections([ref(0),ref(1)],signal(),resolve);
  const before=get(comparison);
  vi.mocked(api.resolveComparisonRow).mockImplementation(async () => { throw refused('Library unavailable.'); });
  render(OpenFile);
  await open(false,hex('9'));
  expect(await screen.findByText('No longer available')).toBeVisible();
  expect(get(comparison)).toBe(before);
  expect(get(canUndo)).toBe(true);
});

it('drops a displayed reference that the review of a file finds withdrawn',async () => {
  await addSelections([ref(0)],signal(),resolve);
  vi.mocked(api.resolveComparisonRow).mockImplementation(withdrawn);
  render(OpenFile);
  await open();
  expect(await screen.findByText('No longer available')).toBeVisible();
  noArrays();
  expect(button('Open')).toBeDisabled();
});

it.each([
  ['the release changes',{...config,reference_release_id:'4'.repeat(64)}],
  ['reference access ends',{...config,capabilities:{comparison:true,references:false}}],
])('opens nothing when %s while the last spectrum of a file is read',async (_,next) => {
  let held=false, finish=() => {};
  vi.mocked(api.resolveComparisonRow).mockImplementation(async r => {
    if (held && r.source.kind==='point') await new Promise<void>(done => { finish=done; });
    return saved(r);
  });
  render(OpenFile);
  await open(true);
  await waitFor(()=>expect(button('Open')).toBeEnabled());
  held=true;
  vi.mocked(api.resolveComparisonRow).mockClear();
  await fireEvent.click(button('Open'));
  await waitFor(()=>expect(api.resolveComparisonRow).toHaveBeenCalledTimes(2));
  appConfig.set(next as ConfigResponse);
  finish();
  expect(await screen.findByText('No longer available')).toBeVisible();
  expect(get(comparison).rows).toHaveLength(0);
  expect(screen.queryByText(/Synthetic instrument/)).toBeNull();
  expect(button('Open')).toBeDisabled();
});

it('keeps the comparison when the export misses a scan point beside an approved reference',async () => {
  await add();
  vi.spyOn(api,'proofComparison').mockRejectedValue(refused('Point index 0 not found'));
  render(Compare);
  await fireEvent.click(button('Export'));
  expect(await screen.findByText('Point index 0 not found')).toBeVisible();
  expect(get(comparison).rows).toHaveLength(3);
  expect(get(canUndo)).toBe(true);
});

it('reads a continuous descending spectrum between its samples',() => {
  const axis={break_before:[]};
  expect(nearest({x:[900,800,700],y:[1,4,2],axis},850)).toEqual([0]);
  expect(measure({x:[900,800,700],y:[1,4,2],axis},[700,900])).toBeNull();
});

it.each([
  [['Photons per channel'],false],
  [['Photons per channel','Photons per channel'],false],
  [['Photons per channel','counts'],true],
  [['Photons per channel','Photons per second'],true],
])('compares stated intensity units %j',(units,differ) => {
  const rows=units.map(unit => ({
    y_unit:unit==='counts'?'counts':'other',reference:{y_unit:unit},warnings:[],provenance:{},axis:{},
  }) as unknown as RowResult);
  expect(referenceWarnings(rows).includes('Intensity units differ or are unstated.')).toBe(differ);
});

it('finds the common coverage of 32 overlapping reference sweeps',async () => {
  await addSelections([ref(0)],signal(),resolve);
  const [row]=get(comparison).rows;
  const sweep={...row.result,x:[700,800,700,800],y:[1,4,2,3],axis:{...row.result.axis,break_before:[2]}};
  const rows=Array.from({length:32},(_,i) => ({
    ...row,paletteSlot:i,request:{...row.request,row_id:'r'+i},result:sweep,
  }));
  expect(stack(rows).common).toBe(true);
});
