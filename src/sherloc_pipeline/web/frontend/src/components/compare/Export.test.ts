import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/svelte';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';
import * as api from '../../lib/api';
import { pointSelection } from '../../lib/compareSelection';
import { addSelections, clearComparison, comparison } from '../../lib/compareStore';
import type { ComparisonScan, ExportRequest, Proof, RowResult } from '../../lib/compareTypes';
import Export from './Export.svelte';

const button = (name:string) => screen.getByRole('button',{name});
const check = (name:string) => screen.getByRole('checkbox',{name});
function proof(body:ExportRequest):Proof {
  return {
    revision:body.revision, proof_digest:'checked',preview_png:'AA==',
    account:{provider:'dev',subject:'synthetic-author',tier:'team',synthetic:true},
    warnings:[],
    outputs:body.outputs.map(f => ({
      format:f.format,filename:'figure.'+f.format,dpi:f.dpi ?? null,
      pixels:f.dpi ? [Math.round(90*f.dpi/25.4),Math.round(76*f.dpi/25.4)] : null,
      width_mm:90,height_mm:76,
    })),
    display:{
      page:{width_mm:90,height_mm:76,text_pt:8,axes_width_pt:0.5,font:'Test',fallback_fonts:{}},
      rows:[{id:'r1',label:'Synthetic',offset:0,width_pt:0.75}],
    },
  };
}

beforeEach(async () => {
  clearComparison();
  HTMLDialogElement.prototype.showModal=function () { this.open=true; };
  HTMLDialogElement.prototype.close=function () { this.open=false; };
  vi.spyOn(api,'proofComparison').mockImplementation(async request => proof(request));
  vi.spyOn(api,'downloadComparison').mockResolvedValue(new Blob());
  vi.spyOn(HTMLAnchorElement.prototype,'click').mockImplementation(() => {});
  vi.stubGlobal('URL',class extends URL {
    static createObjectURL() { return 'blob:synthetic'; }
    static revokeObjectURL() {}
  });
  const scan={id:'synthetic'} as ComparisonScan['scan'];
  await addSelections([pointSelection(scan,0,'R1')],new AbortController().signal,async request => ({
    ...request,source_digest:'source',result_digest:'result',x:[700,800],y:[1,4],synthetic:true,
  } as unknown as RowResult));
});

afterEach(() => {
  cleanup();
  clearComparison();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it('starts with PNG at 600 dpi, SVG and PDF and freezes only the reviewed choices',async () => {
  render(Export);
  await waitFor(() => expect(button('Download')).toBeEnabled());
  expect(check('PNG')).toBeChecked();
  expect(check('SVG')).toBeChecked();
  expect(check('PDF')).toBeChecked();
  expect(check('TIFF')).not.toBeChecked();
  expect(screen.getByLabelText('Raster dpi')).toHaveValue(600);
  expect(screen.getByText('2126 × 1795 pixels')).toBeVisible();
  expect(screen.getByText(/synthetic-author/)).toBeVisible();
  expect(screen.getByRole('img',{name:'Figure proof'}).getAttribute('src')).toContain('data:image/png');
  await fireEvent.click(check('TIFF'));
  expect(button('Download')).toBeDisabled();
  await fireEvent.click(check('EPS'));
  await fireEvent.click(check('PNG'));
  await fireEvent.input(screen.getByLabelText('Raster dpi'),{target:{value:'300'}});
  await waitFor(() => expect(button('Download')).toBeEnabled());
  const body=vi.mocked(api.proofComparison).mock.calls.at(-1)![0];
  expect(body.outputs).toEqual([{format:'svg'},{format:'pdf'},{format:'eps'},{format:'tiff',dpi:300}]);
  expect(body).not.toHaveProperty('account');
  expect(body.rows[0]).not.toHaveProperty('x');
  await fireEvent.click(button('Download'));
  await waitFor(() => expect(api.downloadComparison).toHaveBeenCalledWith(body,'checked',expect.any(AbortSignal)));
  expect(get(comparison).outputs).toEqual(body.outputs);
});

it('accepts only integers from 72 to 1200 and keeps a nonempty selection',async () => {
  render(Export);
  await waitFor(() => expect(button('Download')).toBeEnabled());
  for (const value of ['71','1201','89.5','']) {
    await fireEvent.input(screen.getByLabelText('Raster dpi'),{target:{value}});
    expect(button('Download')).toBeDisabled();
    expect(screen.getByRole('alert')).toHaveTextContent('72–1200');
  }
  for (const key of ['SVG','PDF','PNG']) await fireEvent.click(check(key));
  expect(screen.queryByLabelText('Raster dpi')).toBeNull();
  expect(screen.getByRole('alert')).toHaveTextContent('Choose at least one format');
  await fireEvent.click(check('PDF'));
  await waitFor(() => expect(button('Download')).toBeEnabled());
  expect(vi.mocked(api.proofComparison).mock.calls.at(-1)![0].outputs).toEqual([{format:'pdf'}]);
  await fireEvent.click(button('Cancel'));
  expect(get(comparison).outputs).toBeUndefined();
});

it('rejects an incomplete preview and a stale download without saving any file',async () => {
  vi.mocked(api.proofComparison).mockImplementationOnce(async request => ({...proof(request),outputs:[]}));
  vi.mocked(api.downloadComparison).mockRejectedValueOnce(new api.ApiError(409,'changed','Source changed.'));
  render(Export);
  expect(await screen.findByRole('alert')).toHaveTextContent('Figure settings changed');
  expect(button('Download')).toBeDisabled();
  await fireEvent.click(button('Retry'));
  await waitFor(() => expect(button('Download')).toBeEnabled());
  await fireEvent.click(button('Download'));
  expect(await screen.findByRole('alert')).toHaveTextContent('Source changed');
  expect(button('Download')).toBeDisabled();
  expect(HTMLAnchorElement.prototype.click).not.toHaveBeenCalled();
});

it('retains the proof after a format failure and discards everything on access denial',async () => {
  vi.mocked(api.downloadComparison)
    .mockRejectedValueOnce(new api.ApiError(422,'format','PDF could not be drawn at this size'))
    .mockRejectedValueOnce(new api.ApiError(403,'denied','Unavailable'));
  render(Export);
  await waitFor(() => expect(button('Download')).toBeEnabled());
  await fireEvent.click(button('Download'));
  expect(await screen.findByRole('alert')).toHaveTextContent('PDF could not');
  expect(screen.getByRole('img',{name:'Figure proof'})).toBeVisible();
  expect(button('Download')).toBeEnabled();
  await fireEvent.click(button('Download'));
  await waitFor(() => expect(get(comparison).rows).toHaveLength(0));
  expect(HTMLAnchorElement.prototype.click).not.toHaveBeenCalled();
});
