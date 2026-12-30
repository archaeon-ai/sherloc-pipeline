import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/svelte';
import { afterEach, expect, it, vi } from 'vitest';
import * as api from '../../lib/api';
import type { ComparisonReference, ReferencePage } from '../../lib/types';
import LibrarySearch from './LibrarySearch.svelte';

const releaseId='a'.repeat(64);
const item={
  release_id:releaseId,trace_revision_id:'b'.repeat(64),sample_name:'Synthetic A',
  file_id:'synthetic-2',record_id:'synthetic-1',trace_index:0,modality:'raman',point_count:5,
  instrument:'Instrument A',sample_form:'Crystal',x_unit:'cm-1',y_unit:null,excitation_value:248.6,
  excitation_unit:null,source_processing_state:'unknown',column_role:'source_mean',
  citation_text:'Synthetic publication',license_identifier:'TEST-ONLY',license_source:'Synthetic record',
  evidence:{institution:'Synthetic laboratory',saturated:false,y_evidence:null},
} as ComparisonReference;
const props={releaseId,modality:'raman' as const};
const button=(name:string)=>screen.getByRole('button',{name});
const single:ReferencePage={items:[item],next_cursor:null};

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

it('shows approved evidence without inferring a unit or fetching a numerical trace',async () => {
  const search=vi.spyOn(api,'searchComparisonReferences').mockResolvedValue(single);
  const native=vi.spyOn(api,'getComparisonReference');
  render(LibrarySearch,{props});
  expect(await screen.findByText('Synthetic publication')).toBeVisible();
  const region=screen.getByRole('region',{name:'Library'});
  expect(region).toHaveTextContent('Intensity (unit unstated)');
  expect(region).toHaveTextContent('248.6 · Unit unstated');
  expect(region).toHaveTextContent('Baseline correction unknown');
  expect(region).toHaveTextContent('synthetic-1 · synthetic-2:0');
  await fireEvent.input(screen.getByLabelText('Sample'),{target:{value:'synthetic-2:0'}});
  await fireEvent.input(screen.getByLabelText('Instrument'),{target:{value:'Instrument A'}});
  await fireEvent.input(screen.getByLabelText('Form'),{target:{value:'Crystal'}});
  await fireEvent.change(screen.getByLabelText('Source'),{target:{value:'source_mean'}});
  await waitFor(()=>expect(search).toHaveBeenCalledTimes(2));
  expect(search.mock.calls[1][0]).toMatchObject({modality:'raman', release_id:releaseId,q:'synthetic-2:0',
    instrument:'Instrument A',form:'Crystal',role:'source_mean'});
  expect(native).not.toHaveBeenCalled();
});

it('drops old results on filtering and pages in both directions',async () => {
  let finish!:(page:ReferencePage)=>void;
  const first={items:[item],next_cursor:'next'};
  const search=vi.spyOn(api,'searchComparisonReferences')
    .mockImplementationOnce(()=>new Promise(resolve=>{finish=resolve;}))
    .mockResolvedValueOnce(first)
    .mockResolvedValueOnce({items:[{...item,sample_name:'Synthetic B'}],next_cursor:null})
    .mockResolvedValueOnce(first);
  render(LibrarySearch,{props});
  await waitFor(()=>expect(search).toHaveBeenCalledOnce());
  await fireEvent.input(screen.getByLabelText('Sample'),{target:{value:'new'}});
  expect(search.mock.calls[0][1].aborted).toBe(true);
  finish({items:[{...item,sample_name:'Former result'}],next_cursor:null});
  expect(await screen.findByText('Synthetic A')).toBeVisible();
  expect(screen.queryByText('Former result')).toBeNull();
  await fireEvent.click(button('Next'));
  expect(await screen.findByText('Synthetic B')).toBeVisible();
  expect(search.mock.calls[2][0].cursor).toBe('next');
  await fireEvent.click(button('Previous'));
  expect(await screen.findByText('Synthetic A')).toBeVisible();
  expect(search.mock.calls[3][0].cursor).toBeUndefined();
});
