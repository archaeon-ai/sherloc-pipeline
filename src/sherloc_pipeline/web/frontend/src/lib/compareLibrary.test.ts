import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { comparisonRelease, getComparisonReference, searchComparisonReferences } from './api';
import { appConfig, clearSessionState } from './stores';
import type { ComparisonReference, ConfigResponse, ReferenceQuery } from './types';

vi.mock('./auth', () => ({
  bootstrapAuthReady: Promise.resolve(null),
  getSession: () => ({ mode:'dev' }),
}));

const release='a'.repeat(64);
const id='b'.repeat(64);
const policy={access_mode:'internal',tier:'team',reference_release_id:release,
  capabilities:{comparison:true,references:true}} as ConfigResponse;
const trace = {
  release_id:release, trace_revision_id:id, modality:'raman', x_quantity:'raman_shift', x_unit:'cm-1',
  column_role:'measurement', rights_status:'known', point_count:4, y_unit:null, excitation_unit:null,
  evidence:{numeric_export:true,citation_export:true,saturated:false},
} as ComparisonReference;
const query:ReferenceQuery={release_id:release,modality:'raman',q:'A & B_%',instrument:'Synthetic',
  form:'Powder',role:'measurement'};
const transport=vi.fn();
const signal=()=>new AbortController().signal;
const reply=(data:unknown)=>Promise.resolve(new Response(JSON.stringify(data),{status:200}));

beforeEach(() => {
  appConfig.set(policy);
  transport.mockReset();
  vi.stubGlobal('fetch',transport);
});
afterEach(() => { vi.unstubAllGlobals(); clearSessionState(); });

it.each([
  null,
  {...policy,access_mode:'public'},
  {...policy,tier:'public'},
  {...policy,capabilities:{references:true,comparison:false}},
  {...policy,capabilities:{references:false,comparison:true}},
  {...policy,reference_release_id:null},
  {...policy,reference_release_id:'invalid'},
])('does not contact the library without a permitted pinned release',async config => {
  appConfig.set(config as ConfigResponse|null);
  expect(comparisonRelease(config as ConfigResponse|null)).toBeNull();
  await expect(searchComparisonReferences(query,signal())).rejects.toMatchObject({status:404});
  await expect(getComparisonReference(release,id,signal())).rejects.toMatchObject({status:404});
  expect(transport).not.toHaveBeenCalled();
});

it('continues through empty permitted pages with all filters and the original release intact', async () => {
  transport.mockImplementationOnce(()=>reply({items:[],next_cursor:'first'}))
    .mockImplementationOnce(()=>reply({items:[],next_cursor:'second'}))
    .mockImplementationOnce(()=>reply({items:[trace],next_cursor:'third'}));
  expect(await searchComparisonReferences(query,signal())).toEqual({items:[trace],next_cursor:'third'});
  expect(transport).toHaveBeenCalledTimes(3);
  for (const [i,[url]] of transport.mock.calls.entries()) {
    const [path,fields]=url.split('?');
    expect(path).toBe('/api/references');
    const params=new URLSearchParams(fields);
    expect(Object.fromEntries(params)).toMatchObject({...query,comparison:'1'});
    expect(params.get('cursor')).toBe([null,'first','second'][i]);
  }
});

it('hands back the cursor after 20 empty pages, and Next goes on from there',async () => {
  let page=0;
  transport.mockImplementation(()=>reply(++page <= 30 ? {items:[],next_cursor:'c'+page} : {items:[trace],next_cursor:null}));
  const first=await searchComparisonReferences(query,signal());
  expect(first).toEqual({items:[],next_cursor:'c20'});
  expect(transport).toHaveBeenCalledTimes(20);
  expect(await searchComparisonReferences({...query,cursor:'c20'},signal())).toEqual({items:[trace],next_cursor:null});
  expect(new URLSearchParams(transport.mock.calls[20][0].split('?')[1]).get('cursor')).toBe('c20');
});

it('stops on a repeated cursor or a changed release during a request',async () => {
  transport.mockImplementation(()=>reply({items:[],next_cursor:'stuck'}));
  await expect(searchComparisonReferences(query,signal())).rejects.toMatchObject({status:409});
  expect(transport).toHaveBeenCalledTimes(2);
  transport.mockImplementationOnce(()=>{
    appConfig.set({...policy,reference_release_id:'9'.repeat(64)});
    return reply({items:[trace],next_cursor:null});
  });
  await expect(searchComparisonReferences(query,signal())).rejects.toMatchObject({status:404});
});

it('respects an aborted page even if the transport returns a continuation',async () => {
  const controller=new AbortController();
  transport.mockImplementationOnce(()=>{ controller.abort(); return reply({items:[],next_cursor:'unused'}); });
  await expect(searchComparisonReferences(query,controller.signal)).rejects.toMatchObject({name:'AbortError'});
  expect(transport).toHaveBeenCalledOnce();
});

it.each([
  { column_role:'uncertainty' }, { x_unit:'unknown' }, { rights_status:'unknown' },
  { evidence:{...trace.evidence,numeric_export:false} },
  { evidence:{...trace.evidence,citation_export:false} },
  { evidence:{...trace.evidence,saturated:true} },
  { release_id:'c'.repeat(64) },
])('refuses incompatible response metadata',async edit => {
  transport.mockImplementation(()=>reply({items:[{...trace,...edit}],next_cursor:null}));
  await expect(searchComparisonReferences(query,signal())).rejects.toMatchObject({status:409});
});

it('requests one approved trace, retaining repeated positions and missing units',async () => {
  const native={...trace,x:[700,800,800,900],y:[0,3,4,1]};
  transport.mockImplementationOnce(()=>reply(native))
    .mockImplementationOnce(()=>reply({...native,x:[700,800,900]}))
    .mockImplementationOnce(()=>reply({...native,y:[0,null,2,1]}));
  expect(await getComparisonReference(release,id,signal())).toEqual(native);
  expect(transport.mock.calls[0][0]).toBe('/api/references/'+id+'?release_id='+release+'&comparison=1');
  await expect(getComparisonReference(release,id,signal())).rejects.toMatchObject({status:409});
  await expect(getComparisonReference(release,id,signal())).rejects.toMatchObject({status:409});
  await expect(getComparisonReference(release,'missing',signal())).rejects.toMatchObject({status:404});
  expect(transport).toHaveBeenCalledTimes(3);
});
