import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/svelte';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';
import * as api from '../../lib/api';
import { contrastAgainstWhite, formatTicks, palette, rowLabels, styleOf } from '../../lib/compareFormat';
import { pointSelection } from '../../lib/compareSelection';
import {
  addSelections, clearComparison, comparison, exportRequest, hasBounds, horizontalRange, removeRow,
  moveRow, undoComparison, zoom,
} from '../../lib/compareStore';
import type { ComparisonScan, Proof, RowRequest, RowResult } from '../../lib/compareTypes';
import Compare from './Compare.svelte';

const graph = vi.hoisted(() => ({ react: vi.fn(), purge: vi.fn() }));
vi.mock('plotly.js-basic-dist-min', () => graph);
const figure = {
  science_mm:{one_column:90,two_columns:183}, alternate_mm:{alternate_one:57,alternate_two:121,alternate_three:184},
  text_pt:8, axes_width_pt:0.5, trace_width_pt:0.75, font_families:['Arial','Helvetica'],
};
const resolve = vi.fn(async (r: RowRequest) => ({
  row_id:r.row_id, revision:r.revision, source_digest:'s'+r.row_id, result_digest:'h'+r.row_id,
  x:r.recipe.region === 'R1' ? [700,770,795,810,900] : [270,278,299,305,357],
  y:[0,1,3,2,0], axis:{break_before:[]}, y_unit:'counts', label:'Synthetic '+r.row_id,
  path:['norm'], warnings:[], defaults:{figure}, selection:{}, synthetic:true,
} as unknown as RowResult));

async function seed(region: 'R1'|'R123' = 'R1', n = 3) {
  const scan = {id:'synthetic',target:'Synthetic A'} as ComparisonScan['scan'];
  const selected=Array.from({length:n},(_,i) => pointSelection(scan,i,region));
  await addSelections(selected,new AbortController().signal,resolve);
  render(Compare);
  await waitFor(() => expect(graph.react).toHaveBeenCalled());
}
const button = (name: string | RegExp) => screen.getByRole('button',{name});
const input = (name: string,value: string) => fireEvent.input(screen.getByLabelText(name),{target:{value}});
const select = (name: string,value: string) => fireEvent.change(screen.getByLabelText(name),{target:{value}});
const layout = () => graph.react.mock.calls.at(-1)![2];

beforeEach(() => {
  clearComparison();
  vi.clearAllMocks();
  HTMLDialogElement.prototype.showModal = function () { this.open=true; };
  HTMLDialogElement.prototype.close = function () { this.open=false; };
  vi.spyOn(api,'resolveComparisonRow').mockImplementation(resolve);
});
afterEach(() => { cleanup(); clearComparison(); vi.restoreAllMocks(); });

it('previews a reversed Raman grid with separate ticks and labels and freezes the original native order', async () => {
  await seed();
  const original = get(comparison);
  await fireEvent.click(button('Format'));
  await input('Name','Synthetic A <1>');
  await input('Color','#3536a0');
  await input('Width (pt)','1.2');
  await select('Line','dashdot');
  await input('X Min','750');
  await input('X Max','875');
  await input('X Interval','25');
  await input('X label','Shift');
  await fireEvent.click(screen.getByLabelText('Reverse X'));
  await fireEvent.click(screen.getByLabelText('X Numbers'));
  await fireEvent.click(screen.getByLabelText('Y Tick marks'));
  await select('Grid','both');
  await select('Grid line','dotted');
  await select('Legend position','right');
  await select('Legend content','names_and_path');
  expect(get(comparison)).toBe(original);
  expect(layout().xaxis).toMatchObject({
    showticklabels:false, ticks:'outside', range:[875,750], tickvals:[750,775,800,825,850,875],
    griddash:'dot', showgrid:true, title:{text:'Shift (cm⁻¹)'},
  });
  expect(layout().yaxis).toMatchObject({showticklabels:false,ticks:'outside',showgrid:true});
  expect(screen.getByText(/Synthetic A <1>/)).toBeVisible();
  expect(graph.react.mock.calls.at(-1)![1][0].x).toEqual(original.rows[0].result.x);
  await fireEvent.click(button('Apply'));
  const state=get(comparison);
  expect(state.rows[0].result).toBe(original.rows[0].result);
  const request=exportRequest(state);
  expect(request.display.options).toMatchObject({
    styles:{r1:{color:'#3536A0',line:'dashdot',width_pt:1.2,name:'Synthetic A <1>'}},
    x_axis:{minimum:750,maximum:875,interval:25,title:'Shift'},
    reverse_x:true,legend_position:'right',legend_content:'names_and_path',grid:'both',grid_line:'dotted',
  });
  expect(horizontalRange(state)).toEqual([750,875]);
  moveRow('r1',1);
  expect(styleOf(get(comparison).rows[1],'overlay')).toEqual({color:'#3536A0',line:'dashdot',dash:'7.5,3,1.5,3',width:2.4});
  await undoComparison(new AbortController().signal,resolve);
  expect(get(comparison).rows[0].result).toBe(original.rows[0].result);
  zoom();
  expect(hasBounds(get(comparison))).toBe(false);
  expect(get(comparison).options?.reverse_x).toBe(true);
  expect(resolve).toHaveBeenCalledTimes(3);
});

it('cancels live changes, restores one automatic bound and never reverses fluorescence', async () => {
  await seed('R123');
  zoom([280,340]);
  const before=get(comparison);
  await fireEvent.click(button('Format'));
  expect(screen.queryByLabelText('Reverse X')).toBeNull();
  await input('X Max','');
  expect(layout().xaxis.range).toEqual([280,357]);
  await fireEvent.click(screen.getByLabelText('Legend'));
  expect(screen.getByLabelText('Legend position')).toBeDisabled();
  expect(screen.getByLabelText('Grid line')).toBeDisabled();
  await fireEvent.keyDown(window,{key:'Escape'});
  expect(get(comparison)).toBe(before);
  expect(layout().xaxis.range).toEqual([280,340]);
  expect(button('Format')).toHaveFocus();
});

it('warns about repeated or low-contrast colors, invalid names, ranges, steps and clipping', async () => {
  await seed();
  await fireEvent.click(button('Format'));
  await input('Color','#FFFFFF');
  expect(screen.getByText(/Low contrast/)).toBeVisible();
  await fireEvent.click(button(palette[2]));
  expect(screen.getByText(/Repeated color/)).toBeVisible();
  await input('Color','abcdef');
  expect(button('Apply')).toBeDisabled();
  await input('Color','#123abc');
  await input('Name','Synthetic r2');
  expect(button('Apply')).toBeDisabled();
  await input('Name','Synthetic A');
  await input('Width (pt)','0.1');
  expect(button('Apply')).toBeDisabled();
  await input('Width (pt)','3');
  await input('X Interval','0.00001');
  expect(button('Apply')).toBeDisabled();
  await input('X Interval','');
  await input('Y Min','0.1');
  expect(screen.getByText('Intensity cropped')).toBeVisible();
  expect(button('Apply')).toBeEnabled();
  await input('Y Max','-1');
  expect(button('Apply')).toBeDisabled();
  await input('Y Max','0.9');
  expect(button('Apply')).toBeDisabled();
});

it('never changes another row name when a name is typed, before or after a reorder', async () => {
  const scan = {id:'synthetic',target:'Synthetic A'} as ComparisonScan['scan'];
  await addSelections([0,1].map(i => pointSelection(scan,i,'R1')),new AbortController().signal,
    async r => ({ ...await resolve(r), label:'Synthetic rock A' }));
  render(Compare);
  const state = get(comparison);
  const active = state.rows.find(r => r.request.row_id === state.activeId)!;
  const other = state.rows.find(r => r !== active)!;
  const kept = 'Synthetic rock A · ' + (other.paletteSlot+1);
  const names = () => rowLabels(get(comparison).rows);
  await fireEvent.click(button('Format'));
  await input('Name',kept);
  expect(button('Apply')).toBeDisabled();
  expect(screen.getByRole('alert')).toHaveTextContent('Choose a unique name for each spectrum.');
  await input('Name','Synthetic vein');
  await fireEvent.click(button('Apply'));
  expect(names()).toContain(kept);
  expect(names()).toContain('Synthetic vein');
  moveRow(active.request.row_id,state.rows.indexOf(active) ? -1 : 1);
  expect(rowLabels(get(comparison).rows)).toContain(kept);
  expect(names()).toContain('Synthetic vein');
});

it.each(['Synthetic rock A','Synthetic ' + 'rock '.repeat(29) + 'ABCDE'])(
  'keeps names unique and the figure usable when rows are removed or added after typing one: %s', async label => {
  const scan = {id:'synthetic',target:'Synthetic A'} as ComparisonScan['scan'];
  const add = (points: number[], label: string) => addSelections(points.map(i => pointSelection(scan,i,'R1')),
    new AbortController().signal, async r => ({ ...await resolve(r), label }));
  await add([0,1],label);
  await add([2],'Synthetic rock B');
  const ids = get(comparison).rows.map(r => r.request.row_id);
  const named = () => Object.fromEntries(rowLabels(get(comparison).rows).map((label,i) =>
    [get(comparison).rows[i].request.row_id,label]));
  comparison.update(state => ({...state,activeId:ids[2]}));
  render(Compare);
  await fireEvent.click(button('Format'));
  await input('Name',label);
  await fireEvent.click(button('Apply'));
  const before = named();
  expect(new Set(Object.values(before)).size).toBe(3);
  removeRow(ids[1]);
  expect(named()).toEqual({[ids[0]]:before[ids[0]],[ids[2]]:label});
  await waitFor(() => expect(button('Export')).toBeEnabled());

  comparison.update(state => ({...state,activeId:ids[2]}));
  await waitFor(() => expect(button('Format')).toBeEnabled());
  await fireEvent.click(button('Format'));
  await input('Name','Synthetic rock C');
  await fireEvent.click(button('Apply'));
  // Giving up the typed name leaves the other row's name as it was.
  expect(named()).toEqual({[ids[0]]:before[ids[0]],[ids[2]]:'Synthetic rock C'});
  expect(exportRequest(get(comparison)).display.options?.styles?.[ids[0]]?.name).toBe(before[ids[0]]);
  await fireEvent.click(button('Format'));
  await input('Name',before[ids[0]]);
  expect(button('Apply')).toBeDisabled();
  expect(screen.getByRole('alert')).toHaveTextContent('Choose a unique name for each spectrum.');
  await fireEvent.click(button('Cancel'));
  await add([3],'Synthetic rock C');
  expect(new Set(Object.values(named())).size).toBe(3);
  expect(named()[ids[2]]).toBe('Synthetic rock C');
  await waitFor(() => expect(button('Export')).toBeEnabled());
});

it('keeps the automatic ten-row order and palette attached through keyboard movement', async () => {
  await seed('R1',10);
  const before=get(comparison).rows;
  const selected=button(/Point 0 /);
  selected.focus();
  await fireEvent.keyDown(selected,{key:'ArrowDown',altKey:true});
  const rows=get(comparison).rows;
  expect(rows[1]).toBe(before[0]);
  expect(rows[0]).toBe(before[1]);
  expect(selected).toHaveFocus();
  expect(rows.map(r => styleOf(r,'stack').line)).toEqual([...Array(5).fill('solid'),...Array(5).fill('longdash')]);
  expect(rows.map(r => styleOf(r,'stack').color)).toEqual([palette[1],palette[0],...palette.slice(2),...palette]);
  expect(layout().annotations.map((a:{text:string}) => a.text)).toEqual(rows.map((_,i) => String(i+1)));
});

it('increases decimal precision for fractional steps and rejects unbounded tick arrays', () => {
  expect(formatTicks(0.1,0.3,0.1)?.ticktext).toEqual(['0.1','0.2','0.3']);
  expect(formatTicks(-1,1,0.25)?.ticktext).toContain('0.00');
  expect(formatTicks(0,200,1e-8)).toBeUndefined();
  expect(palette.map(v => Math.round(contrastAgainstWhite(v)*100)/100)).toEqual([5.19,3.87,3.42,3.06,21]);
});

it('invalidates a proof on a page edit and keeps grayscale independent of the color document', async () => {
  await seed();
  const proof:Proof = {
    revision:get(comparison).revision, proof_digest:'print', preview_svg:'AA==',
    display:{page:{font:'Test',fallback_fonts:{},text_pt:8,width_mm:90,height_mm:76,axes_width_pt:0.5},
      rows:[{id:'r1',label:'Synthetic',offset:0,width_pt:0.75}]},
    account:{subject:'Synthetic',provider:'dev',tier:'team',synthetic:true},warnings:[],
  };
  let late!: () => void;
  const request=vi.spyOn(api,'proofComparison').mockResolvedValue(proof)
    .mockImplementationOnce(async () => new Promise(done => { late=()=>done({...proof,proof_digest:'stale'}); }));
  const original=get(comparison);
  await fireEvent.click(button('Export'));
  const dialog=within(await screen.findByRole('dialog',{name:'Export'}));
  await select('Figure','alternate_two');
  expect(request.mock.calls[0][1]?.aborted).toBe(true);
  await input('Width (mm)','400');
  late();
  expect(button('Download')).toBeDisabled();
  expect(dialog.getByRole('alert')).toBeVisible();
  await input('Width (mm)','135');
  await input('Text (pt)','9');
  await waitFor(() => expect(button('Download')).toBeEnabled());
  expect(request).toHaveBeenCalledTimes(2);
  expect(request.mock.calls[1][0].display.options.page).toMatchObject({preset:'alternate_two',width_mm:135,text_pt:9});
  await fireEvent.click(dialog.getByLabelText('Grayscale preview'));
  expect(dialog.getByRole('img',{name:'Figure proof'})).toHaveClass('gray');
  expect(request).toHaveBeenCalledTimes(2);
  await fireEvent.click(dialog.getByRole('button',{name:'Cancel'}));
  expect(get(comparison)).toBe(original);
});
