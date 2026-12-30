import { get } from 'svelte/store';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { measure, nearest, stack, stroke } from './compareDisplay';
import { pointSelection } from './compareSelection';
import {
  addSelections, applyRecipe, clearComparison, comparison, exportRequest, matchPeaks, moveRow,
  removeRow, resetScale, setDisplayMode, setDisplayScale, setOffset, undoComparison, zoom,
} from './compareStore';
import type { Bounds, ComparisonRow, ComparisonScan, RowRequest, RowResult } from './compareTypes';
import { buildFitParams } from './processingChainRun';

const interval: Bounds = [700,704];
const match = { anchor_id: 'r1', interval };
const a = [1,2,7,5], b = [3,3,5,3,3];

function signal(y: number[], x = y.map((_,i) => 700+i), breaks: number[] = []) {
  return { x, y, axis:{ break_before:breaks } };
}
const uneven = signal(a,[700,701,702,704]);
function row(y: number[], x?: number[], fit?: (number|null)[]) {
  return { result: { ...signal(y,x), fit_y:fit }, request:{ recipe:{ region:'R1' } } } as ComparisonRow;
}

it.each([
  [[0,0],[0,0],0.2,0.2],
  [[-8,-8],[2,2],1.6,11.6],
  [[-5,-1],[-7,-3],0.8,2.8],
  [[0,10],[-20,-14],2,-12],
] as [number[],number[],number,number][])('places unequal, signed and constant rows from %j', (first,second,gap,top) => {
  const view = stack([row(first),row(second)]);
  expect(view.gap).toBeCloseTo(gap);
  expect(view.offsets[0]).toBeCloseTo(top);
  expect(view.offsets[1]).toBe(0);
  expect(view.overlap).toBe(false);
});

it('uses only visible values including the model and never propagates a manual shift', () => {
  const rows = [
    { ...row([999,-5,1,2],undefined,[null,-10,4,null]), displayScale:2 },
    { ...row([999,-2,0,2]), adjustment:10 },
  ];
  const view = stack(rows,[701,703]);
  expect(view.gap).toBeCloseTo(5.6);
  expect(view.automatic).toEqual([27.6,0]);
  expect(view.offsets).toEqual([27.6,10]);
  expect(view.overlap).toBe(true);
  expect(view.bottom).toBeCloseTo(6.2);
  expect(view.top).toBeCloseTo(37);
  const flat = stack(rows,[701,703],'overlay');
  expect(flat.automatic).toEqual(view.automatic);
  expect(flat.offsets).toEqual([0,0]);
  expect(flat.bottom).toBeCloseTo(-21.4);
  expect(flat.top).toBeCloseTo(9.4);
  expect(stack([{ ...row([1,2,999]),displayScale:1e307 }],[700,701]).valid).toBe(false);
});

it('takes the union only in Auto and flags a row with no samples after zoom', () => {
  const rows = [row(a),row(b,[705,706,707,708,709])];
  expect(stack(rows)).toMatchObject({ common:false,low:700,high:709,absent:[] });
  expect(stack(rows,[706,709])).toMatchObject({ offsets:[0,0],absent:[0] });
});

it('states missing common coverage in any range and between segments', () => {
  const apart = [row([1,2,1]),row([1,2,1],[706,707,708])];
  expect(stack(apart).common).toBe(false);
  expect(stack(apart,[700.5,707.5])).toMatchObject({ common:false,absent:[] });
  const segments = (x: number[]) => {
    const value = row([1,2,1,2],x);
    value.result.axis.break_before = [2];
    return value;
  };
  const alternating = [segments([700,701,706,707]),segments([703,704,710,711])];
  expect(stack(alternating)).toMatchObject({ common:false,absent:[] });
  expect(stack([segments([700,701,706,707]),row([1,2,1],[700,703,708])]).common).toBe(true);
  expect(stack([row(b),row(b)],[701,703]).common).toBe(true);
  expect(stack([row(b)]).common).toBe(true);
});

it('finds common coverage among 32 rows whose segments overlap', () => {
  const sweeps = (x: number[]) => {
    const value = row([1,2,1,2],x);
    value.result.axis.break_before = [2];
    return value;
  };
  const rows = Array.from({length:32}, () => sweeps([700,710,705,715]));
  expect(stack(rows).common).toBe(true);
  expect(stack([...rows.slice(1),sweeps([690,695,720,725])]).common).toBe(false);
});

it('takes a unique unscaled chord height from the actual irregular coordinates', () => {
  expect(measure(uneven,interval)).toEqual({ left:0,right:3,peak:2,position:702,height:4 });
  expect(measure(signal(b),interval)?.height).toBe(2);
});

it.each([
  signal([1,4,1],[701,702,704]),
  signal([1,4,1],[700,702,703]),
  signal([1,1],[700,704]),
  signal([1,4,3,1],[700,702,702,704]),
  signal([1,4,3,1],[700,703,702,704]),
  signal([1,4,3,1],[700,701,702,704],[2]),
  signal([1,2,4,1],[699,701,702,704],[1]),
  signal([1,1,1,1,1]),signal([3,2,1,2,3]),signal([0,2,2,1,0]),
  signal([0,2,0,2,0]),signal([0,3,1,5,4]),
  signal([0,5,6,4,5]), // the greatest height above the chord is not a peak of the signal
  signal([0,5,6,6.5,7]),signal([0,1,NaN,2,0]),
])('rejects a gap, ambiguity, invalid height or unsupported interval in %j', sample => {
  expect(measure(sample,interval)).toBeNull();
});

it('keeps earlier native indices on ties, every repeated position and no reading inside a gap', () => {
  const sample = signal([4,5,6,7,8,9],[290,300,300,300,310,350],[5]);
  expect(nearest(sample,305)).toEqual([1,2,3]);
  expect(nearest(sample,300)).toEqual([1,2,3]);
  expect(nearest(sample,295)).toEqual([0]);
  expect(nearest(sample,330)).toEqual([]);
  expect(nearest(sample,351)).toEqual([]);
  expect(nearest(sample,350)).toEqual([5]);
  expect(nearest(signal([4,5,6,7],[290,300,300,310],[2]),301)).toEqual([1,2]);
  expect(nearest(signal([4,5,6,7],[290,300,300,310],[2]),299)).toEqual([1,2]);
});

it('cycles the overlay strokes by palette slot and advances each block of five', () => {
  const slots = Array.from({ length:10 },(_,i) => i);
  expect(slots.map(i => stroke(i,'overlay'))).toEqual([
    'solid','longdash','dashdot','dot','solid','longdash','dashdot','dot','solid','longdash',
  ]);
  expect(slots.map(i => stroke(i))).toEqual([...Array(5).fill('solid'),...Array(5).fill('longdash')]);
});

const select = (i: number) => pointSelection({ id:'synthetic' } as ComparisonScan['scan'],i,'R1');
const resolve = vi.fn(async (request: RowRequest) => {
  const i = request.source.point_index;
  const fitted = !!request.recipe.fitting;
  return {
    row_id: request.row_id, revision: request.revision, source_digest:'source-'+i, native_digest:'native-'+i,
    selection: {},
    result_digest: request.recipe.level+'-'+i+(fitted ? '-fit':''),
    ...(i === 0 ? uneven : signal(b)), y_unit:'counts',
    ...(fitted ? { fit:{ status:'applied' }, fit_y:[null,2.5,5,2.5,null] } : {}),
  } as unknown as RowResult;
});
const add = (...indices:number[]) => addSelections(indices.map(select),new AbortController().signal,resolve);
const view = () => {
  const state = get(comparison);
  return stack(state.rows,state.xRange,state.mode,state.match);
};
const undo = () => undoComparison(new AbortController().signal,resolve);

beforeEach(() => { clearComparison(); vi.clearAllMocks(); });
afterEach(clearComparison);

it('commits only complete matches, replaces manual gain and freezes factors through zoom, move and undo', async () => {
  await add(0,1);
  const initial = get(comparison);
  const before = JSON.stringify(initial.rows.map(r => r.result));
  expect(setDisplayScale('r2',0)).toBe(false);
  expect(setDisplayScale('r2',-1)).toBe(false);
  expect(setDisplayScale('r2',Infinity)).toBe(false);
  expect(setOffset('r2',NaN)).toBe(false);
  expect(get(comparison)).toBe(initial);
  expect(setDisplayScale('r2',3)).toBe(true);
  expect(setOffset('r2',-4)).toBe(true);
  const manual = get(comparison);
  expect(matchPeaks({ ...match, interval:[701,702] })).toBe(false);
  expect(get(comparison)).toBe(manual);
  expect(matchPeaks(match)).toBe(true);
  expect(setDisplayScale('r2',4)).toBe(false);
  expect(view().scales).toEqual([1,2]);
  expect(view().offsets[1]).toBe(-4);
  zoom([701,703]);
  expect(view().scales).toEqual([1,2]);
  moveRow('r1',1);
  expect(view().scales).toEqual([2,1]);
  setDisplayMode('overlay');
  expect(setOffset('r1',9)).toBe(false);
  expect(view().offsets).toEqual([0,0]);
  const exported = exportRequest(get(comparison));
  expect(exported.display).toMatchObject({
    manual_offsets:{r2:-4}, manual_scales:{}, mode:'overlay', x_limits:[701,703],
    peak_match:{ ...match, rule:'endpoint-chord/1', participants:['r2','r1'] },
  });
  expect(exported.rows.map(r => r.result_digest)).toEqual(['norm-1','norm-0']);
  expect(JSON.stringify(exported)).not.toMatch(/"height"|"measurement"|"fit_y"|"y"/);
  await undo();
  await undo();
  await undo();
  await undo();
  expect(view().scales).toEqual([1,3]);
  expect(JSON.stringify(get(comparison).rows.map(r => r.result))).toBe(before);
  expect(resolve).toHaveBeenCalledTimes(2);
});

it('preserves a match on fitting, clears it on correction, addition or removal, and restores it on undo', async () => {
  await add(0,1);
  const raw = get(comparison).rows[1].request.recipe;
  matchPeaks(match);
  await applyRecipe('r2',false,{ ...raw, fitting:buildFitParams('minerals') },resolve);
  expect(view().scales).toEqual([1,2]);
  expect(get(comparison).match).toEqual(match);
  await applyRecipe('r2',false,{ ...raw, level:'base' },resolve);
  expect(get(comparison).matchCleared).toBe(true);
  expect(view().scales).toEqual([1,1]);
  await undo();
  expect(view().scales).toEqual([1,2]);
  removeRow('r1');
  expect(get(comparison).match).toBeUndefined();
  await undo();
  await add(2);
  expect(get(comparison).matchCleared).toBe(true);
  expect(view().scales).toEqual([1,1,1]);
  await undo();
  expect(view().scales).toEqual([1,2]);
  resetScale();
  expect(view().scales).toEqual([1,1]);
  expect(get(comparison).matchCleared).toBe(false);
});
