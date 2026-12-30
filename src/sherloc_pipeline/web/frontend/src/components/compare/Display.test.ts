import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/svelte';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';
import * as api from '../../lib/api';
import { stack } from '../../lib/compareDisplay';
import { pointSelection } from '../../lib/compareSelection';
import { addSelections, clearComparison, comparison, exportRequest, setDisplayScale } from '../../lib/compareStore';
import type { ComparisonScan, RowRequest, RowResult } from '../../lib/compareTypes';
import Compare from './Compare.svelte';
import NearestSamples from './NearestSamples.svelte';

const graph = vi.hoisted(() => ({ react: vi.fn(), purge: vi.fn() }));
vi.mock('plotly.js-basic-dist-min', () => graph);
const button = (name: string | RegExp) => screen.getByRole('button',{ name });
const chart = () => graph.react.mock.calls.at(-1)![1];
const resolve = vi.fn(async (r: RowRequest) => {
  const i = r.source.point_index!;
  const nm = r.recipe.region === 'R123';
  return {
    row_id:r.row_id, revision:r.revision, source_digest:'source'+i, result_digest:'digest'+i,
    x:nm ? [292,300,300,305,310] : [700,701,702,703,704],
    y:i===0 ? [1,2,7,4,5] : [3,3,5,3,3],
    axis:{unit:nm ? 'nm':'cm-1',break_before:[]}, y_unit:'counts',
    label:'Synthetic p'+i, level:'norm', path:['norm'], warnings:[], synthetic:true,
    selection:{}, provenance:{}, steps:[],
  } as unknown as RowResult;
});

async function seed(nm = false) {
  const scan = { id:'synthetic',target:'Synthetic A' } as ComparisonScan['scan'];
  await addSelections([0,1].map(i => pointSelection(scan,i,nm?'R123':'R1')),new AbortController().signal,resolve);
}

beforeEach(() => {
  clearComparison();
  vi.clearAllMocks();
  vi.spyOn(api,'resolveComparisonRow').mockImplementation(resolve);
});

afterEach(() => {
  cleanup();
  clearComparison();
  vi.restoreAllMocks();
});

it('previews both peaks and leaves the original rows intact after rejection and cancellation', async () => {
  await seed();
  render(Compare);
  const state = get(comparison);
  await fireEvent.click(button('Match peak'));
  const apply = button('Apply');
  expect(apply).toBeDisabled();
  expect(button('Export')).toBeDisabled();
  await fireEvent.input(screen.getByLabelText(/From /),{target:{value:'700'}});
  await fireEvent.input(screen.getByLabelText(/To /),{target:{value:'701'}});
  expect(apply).toBeDisabled();
  expect(screen.getByRole('alert')).toHaveTextContent('Choose one peak inside the interval.');
  await fireEvent.input(screen.getByLabelText(/To /),{target:{value:'704'}});
  await waitFor(() => expect(apply).toBeEnabled());
  expect(screen.getByText('Preview')).toBeVisible();
  expect(graph.react.mock.calls.at(-1)![2].shapes).toHaveLength(5);
  expect(chart()[1].y).toEqual([6,6,10,6,6]);
  expect(get(comparison)).toBe(state);
  await fireEvent.click(button('Cancel'));
  expect(chart()[1].y).toEqual(state.rows[1].result.y);
  expect(get(comparison)).toBe(state);
  expect(button('Export')).toBeEnabled();
  expect(resolve).toHaveBeenCalledTimes(2);
});

it('applies a match, protects the measured factor, then resets to manual scaling', async () => {
  await seed();
  render(Compare);
  await fireEvent.click(button('Match peak'));
  await fireEvent.input(screen.getByLabelText(/From /),{target:{value:'700'}});
  await fireEvent.input(screen.getByLabelText(/To /),{target:{value:'704'}});
  await fireEvent.click(button('Apply'));
  expect(screen.getByText(/Display ×2/)).toBeVisible();
  expect(get(comparison).match).toEqual({anchor_id:'r1',interval:[700,704]});
  await fireEvent.click(button('Format'));
  expect(screen.getByLabelText('Display scale')).toBeDisabled();
  expect(screen.getByLabelText('Display scale')).toHaveValue(1);
  await fireEvent.click(button('Cancel'));
  await fireEvent.click(button(/^2 /));
  await fireEvent.click(button('Format'));
  expect(screen.getByLabelText('Display scale')).toHaveValue(2);
  expect(button('Reset scale')).toBeDisabled();
  await fireEvent.click(button('Cancel'));
  await fireEvent.click(button(/^1 /));
  await fireEvent.click(button('Reset scale'));
  await fireEvent.click(button('Format'));
  const scale = screen.getByLabelText('Display scale');
  await fireEvent.input(scale,{target:{value:'0'}});
  expect(button('Apply')).toBeDisabled();
  await fireEvent.input(scale,{target:{value:'3'}});
  await fireEvent.click(button('Apply'));
  await fireEvent.change(screen.getByLabelText('Offset'),{target:{value:'-4'}});
  await fireEvent.click(button('Overlay'));
  expect(screen.getByLabelText('Offset')).toBeDisabled();
  expect(chart()[1].legendgroup).toBe('r1');
  expect(chart()[1].y).toEqual([3,6,21,12,15]);
  expect(chart()[0].line.dash).toBe('9,3');
  expect(exportRequest(get(comparison)).display.manual_offsets).toEqual({r1:-4});
  await fireEvent.click(button('Stack'));
  expect(screen.getByLabelText('Offset')).toHaveValue(-4);
  expect(resolve).toHaveBeenCalledTimes(2);
});

it('says so when an offset lets the stacked spectra overlap', async () => {
  await seed();
  render(Compare);
  const offset = screen.getByLabelText('Offset');
  const automatic = stack(get(comparison).rows).offsets[0];
  expect(screen.queryByText(/overlap or cross/)).toBeNull();
  await fireEvent.change(offset,{target:{value:String(-automatic)}});
  expect(await screen.findByText(/Stacked spectra overlap or cross in the current range/)).toBeVisible();
  await fireEvent.change(offset,{target:{value:'0'}});
  await waitFor(() => expect(screen.queryByText(/overlap or cross/)).toBeNull());
});

it('reads repeated wavelengths in native order with separate source and display values', async () => {
  await seed(true);
  setDisplayScale('r2',3);
  const { rows } = get(comparison);
  const geometry = stack(rows);
  render(NearestSamples, {
    props:{ rows, geometry, active:'r2', query:300, area:{left:0,top:0,width:100,height:100} },
  });
  const table = screen.getByRole('table',{name:'Nearest samples'});
  const row = table.querySelectorAll('tbody tr')[1];
  expect(row).toHaveTextContent('1 of 2 at this wavelength');
  expect(row.querySelectorAll('td')[1]).toHaveTextContent('3 counts');
  expect(row.querySelectorAll('td')[3]).toHaveTextContent('9');
  await fireEvent.click(button('Next Synthetic p1'));
  expect(row).toHaveTextContent('2 of 2 at this wavelength');
  expect(row.querySelectorAll('td')[1]).toHaveTextContent('5 counts');
  expect(row.querySelectorAll('td')[3]).toHaveTextContent('15');
  expect(button('Next Synthetic p1')).toBeDisabled();
});
