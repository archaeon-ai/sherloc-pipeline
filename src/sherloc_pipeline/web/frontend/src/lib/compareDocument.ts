/** Project an untrusted document onto explicit selector, recipe and drawing fields.
 * The file's account, store keys, sample arrays, fitted model and reported peaks
 * never form part of a replay request. */
import { validStyle, validText } from './compareFormat';
import { maxRows, validAverage } from './compareSelection';
import type {
  Average, AxisOptions, Bounds, ComparisonRow, DisplayMode, FigureOptions,
  FigureOutput, Match, PageOptions, Recipe, RowStyle,
} from './compareTypes';

export const documentVersion = 'sherloc-comparison/1';

export interface ScanIdentity { scan_name: string; sol: number }
export type SavedSource =
  | { kind: 'point'; scan: ScanIdentity; point: number }
  | { kind: 'scan'; scan: ScanIdentity; average: Average }
  | { kind: 'subset'; scan: ScanIdentity; points: number[]; average: Average }
  | { kind: 'group'; members: ScanIdentity[]; option: 'all_points'; average: Average }
  | { kind: 'group'; members: ScanIdentity[]; option: 'scan_averages'; averages: Average[] }
  | { kind: 'reference'; release_id: string; trace_revision_id: string };

export interface SavedRow {
  id: string;
  label: string;
  source: SavedSource;
  recipe: Recipe;
  fitted: boolean;
  native?: string;
  signal?: string;
  prepared: string;
  result: string;
  input: string;
  axis: string;
  factor: number;
  presentation: Pick<ComparisonRow,'style'|'paletteSlot'|'adjustment'|'displayScale'|'keepOwn'>;
}

export interface SavedComparison {
  pipeline: string;
  rows: SavedRow[];
  activeId: string;
  xRange?: Bounds;
  match?: Match;
  mode: DisplayMode;
  options: FigureOptions;
  page: PageOptions;
  outputs: FigureOutput[];
}

type RecordValue = Record<string,unknown>;

function requireValue(test: unknown, message = 'Invalid comparison file.'): asserts test {
  if (!test) throw new Error(message);
}

function object(value: unknown): RecordValue {
  requireValue(value && typeof value === 'object' && !Array.isArray(value));
  return value as RecordValue;
}

function list(value: unknown, max: number, minimum = 1): unknown[] {
  requireValue(Array.isArray(value) && value.length >= minimum && value.length <= max);
  return value;
}

function text(value: unknown, limit = 256) {
  requireValue(typeof value === 'string' && value.length <= limit && value.trim() && !/[\p{Cc}\p{Cf}\p{Cs}]/u.test(value));
  return value;
}

function key(value: unknown, limit = 48) {
  const id = text(value,limit);
  requireValue(/^[A-Za-z][A-Za-z0-9_-]*$/.test(id) && !Object.hasOwn(Object.prototype,id));
  return id;
}

function digest(value: unknown) {
  const hash = text(value,64);
  requireValue(/^[a-f0-9]{64}$/.test(hash));
  return hash;
}

function choose<const T extends string>(value: unknown, ...options: T[]): T {
  requireValue(typeof value === 'string' && options.includes(value as T));
  return value as T;
}

function finite(value: unknown, min = -Infinity, max = Infinity) {
  requireValue(typeof value === 'number' && Number.isFinite(value) && value >= min && value <= max);
  return value;
}

function integer(value: unknown, min = 0, max = 2**31-1) {
  const number = finite(value,min,max);
  requireValue(Number.isSafeInteger(number));
  return number;
}

function boolean(value: unknown) {
  requireValue(typeof value === 'boolean');
  return value;
}

function pair(value: unknown): Bounds {
  const [a,b] = list(value,2,2);
  const result: Bounds = [finite(a),finite(b)];
  requireValue(result[0] < result[1]);
  return result;
}

function indices(value: unknown) {
  const points = list(value,16384).map(v => integer(v));
  requireValue(new Set(points).size === points.length);
  return points;
}

function average(value: unknown): Average {
  const data = object(value);
  const method = choose(data.method,'mean','median','trim_mean');
  const result = data.trim_pct == null ? { method } : { method, trim_pct:finite(data.trim_pct) };
  requireValue(validAverage(result));
  return result;
}

function identity(raw: unknown) {
  const value = object(raw);
  return { scan_name:text(value.scan_name), sol:integer(value.sol) };
}

function savedSource(node: RecordValue): SavedSource {
  const info = object(object(node.source).identity);
  if (node.kind === 'reference') {
    const release_id = digest(info.release_id);
    const trace_revision_id = digest(info.trace_revision_id);
    const reference = object(object(node.source).reference);
    requireValue(reference.release_id === release_id && reference.trace_revision_id === trace_revision_id);
    return {kind:'reference',release_id,trace_revision_id};
  }
  const selector = object(object(node.selection).selector);
  requireValue(selector.kind === node.kind);
  if (node.kind === 'group') {
    const members = list(info.members,64,2).map(raw => {
      requireValue(object(raw).point_indices === 'all');
      return identity(raw);
    });
    const stored = list(selector.members, members.length, members.length);
    const evidence = list(object(node.selection).members,members.length,members.length);
    for (const [i,member] of members.entries()) {
      const actual = identity(evidence[i]);
      requireValue(member.scan_name === actual.scan_name && member.sol === actual.sol);
    }
    const option = choose(selector.option,'all_points','scan_averages');
    if (option === 'all_points') return {kind:'group', members, option, average:average(selector.average)};
    return {kind:'group', members, option, averages:stored.map(r => average(object(r).average))};
  }
  const scan = identity(info);
  if (node.kind === 'point') {
    const point = integer(info.point_index);
    requireValue(point === selector.point_index);
    return { kind:'point', scan, point };
  }
  if (node.kind === 'subset') {
    const points = indices(info.point_indices);
    const selected = indices(selector.point_indices);
    requireValue(points.length === selected.length && points.every((v,i) => v === selected[i]));
    return { kind:'subset', scan, points, average:average(selector.average) };
  }
  requireValue(node.kind === 'scan' && info.point_indices === 'all');
  return { kind:'scan', scan, average:average(selector.average) };
}

function recipe(value: unknown, reference: boolean): Recipe {
  const r = object(value);
  const region = choose(r.region,'R1','R123');
  const result: Recipe = {
    region, level:reference ? choose(r.level,'supplied','norm','base') : choose(r.level,'norm','base','bkg_base'),
    despike_method:choose(r.despike_method,'none','ml','modz'),
  };
  if (reference) requireValue(result.despike_method === 'none' && r.fitting == null);
  if (result.despike_method === 'modz') {
    const params = object(r.despike_params);
    const window = integer(params.window_size,3,15);
    const threshold = finite(params.zscore_threshold,2,10);
    requireValue(region === 'R1' && window % 2 && Number.isInteger(2*threshold));
    result.despike_params = {
      window_size:window, zscore_threshold:threshold, max_iterations:integer(params.max_iterations,1,5),
      sulfate_guard:boolean(params.sulfate_guard),
    };
  } else requireValue(r.despike_params == null);
  if (result.level === 'base' || result.level === 'bkg_base') {
    const base = object(r.baseline);
    result.baseline = {
      method:choose(base.method,'aspls'), lam:finite(base.lam,1e4,1e8), max_iter:integer(base.max_iter,1,50),
    };
    if (base.wavenumber_range != null) {
      requireValue(region === 'R1');
      result.baseline.wavenumber_range = pair(base.wavenumber_range);
    }
  } else requireValue(r.baseline == null);
  if (result.level === 'bkg_base') {
    const bg = object(r.background);
    result.background = {
      bg_type:choose(bg.bg_type,'as','fs'), scale:bg.scale === 'auto' ? 'auto' : finite(bg.scale,0.1,5),
    };
  } else requireValue(r.background == null);
  return result;
}

function axis(value: unknown): AxisOptions {
  const a = object(value ?? {});
  const out: AxisOptions = {};
  if (a.title != null) {
    out.title = text(a.title,160);
    requireValue(validText(out.title));
  }
  if (a.minimum != null) out.minimum = finite(a.minimum);
  if (a.maximum != null) out.maximum = finite(a.maximum);
  if (a.interval != null) out.interval = finite(a.interval,Number.MIN_VALUE);
  if (a.numbers != null) out.numbers = boolean(a.numbers);
  if (a.ticks != null) out.ticks = boolean(a.ticks);
  if (a.visible != null) out.visible = boolean(a.visible);
  return out;
}

function pageOptions(value: unknown): PageOptions {
  const page = object(value ?? {});
  const result: PageOptions = {
    preset:choose(page.preset ?? 'one_column','one_column','two_columns','alternate_one','alternate_two','alternate_three'),
  };
  if (page.width_mm != null) result.width_mm = finite(page.width_mm,25,360);
  if (page.height_mm != null) result.height_mm = finite(page.height_mm,25,360);
  if (page.text_pt != null) result.text_pt = finite(page.text_pt,5,18);
  return result;
}

function outputs(value: unknown): FigureOutput[] {
  const items = list(value,5).map((raw): FigureOutput => {
    const item = object(raw);
    const format = choose(item.format,'png','svg','pdf','eps','tiff');
    requireValue(item.filename === 'figure.'+format);
    if (format === 'png' || format === 'tiff') return { format, dpi:integer(item.dpi,72,1200) };
    requireValue(item.dpi == null);
    return { format };
  });
  requireValue(new Set(items.map(o => o.format)).size === items.length);
  return items;
}

function appearance(resolved: RecordValue, requested: unknown, matched: boolean) {
  const options = object(requested ?? {});
  const style: RowStyle = {};
  if (options.name != null) style.name = text(options.name,160);
  if (resolved.color_mode === 'manual') style.color = text(resolved.color,7);
  if (resolved.line_mode === 'manual') style.line = choose(resolved.line,'solid','longdash','dot','dashdot');
  if (options.width_pt != null) style.width_pt = finite(options.width_pt,0.3,3);
  requireValue(validStyle(style));
  const method = choose(resolved.scale_source,'native','peak','manual');
  const factor = finite(resolved.scale,Number.MIN_VALUE);
  requireValue((method === 'peak') === matched && (method !== 'native' || factor === 1));
  return {
    style, paletteSlot:integer(resolved.palette_slot,0,31), adjustment:finite(resolved.manual_offset),
    displayScale:method === 'manual' ? factor : undefined, keepOwn:boolean(resolved.keep_own_settings),
  };
}

function graph(doc: RecordValue) {
  const nodes = new Map<string, RecordValue>();
  let count = 0;
  for (const item of list(doc.nodes,5000000)) {
    const node = object(item);
    const id = key(node.id,128);
    requireValue(!nodes.has(id) && list(node.parents,5000000,0).every(v => nodes.has(key(v,128))));
    count += integer(node.count,1,16384);
    requireValue(count <= 5000000);
    nodes.set(id,node);
  }
  const csv = object(doc.csv);
  requireValue(csv.filename === 'spectra.csv' && csv.rows === count);
  digest(csv.sha256);
  return nodes;
}

export function parseComparison(value: unknown): SavedComparison {
  const doc = object(value);
  requireValue(doc.schema_version === documentVersion,'Unsupported comparison version.');
  const pipeline = text(object(doc.software).pipeline,96);
  const account = object(doc.account);
  requireValue(typeof account.subject === 'string' && typeof account.provider === 'string');
  const stamps = [doc.analysis_started_utc,doc.analysis_completed_utc,doc.created_utc].map(value => {
    const stamp = text(value,40);
    requireValue(stamp.endsWith('Z'));
    return finite(Date.parse(stamp));
  });
  requireValue(stamps[0] <= stamps[1] && stamps[1] <= stamps[2]);
  const nodes = graph(doc);
  const config = object(doc.configuration);
  const display = object(doc.display);
  const order = list(display.order,maxRows).map(v => key(v));
  const activeId = key(display.active_id);
  const visible = new Set(order);
  requireValue([...nodes.entries()].every(([id,node]) => visible.has(id) === (node.curve_sha256 != null)));
  const reachable = new Set(order);
  for (const [id,node] of [...nodes.entries()].reverse()) {
    if (reachable.has(id)) for (const parent of node.parents as string[]) reachable.add(parent);
  }
  requireValue(reachable.size === nodes.size);
  requireValue(new Set(order).size === order.length && order.includes(activeId));
  const mode = choose(display.mode,'stack','overlay');
  const resolved = list(display.rows,order.length,order.length).map(object);
  const requested = object(display.options ?? {});
  const styles = object(requested.styles ?? {});
  const options: FigureOptions = {
    x_axis:axis(requested.x_axis), y_axis:axis(requested.y_axis), reverse_x:boolean(requested.reverse_x ?? false),
    grid:choose(requested.grid ?? 'off','off','both','x','y'),
    grid_line:choose(requested.grid_line ?? 'solid','solid','dotted'),
    legend_position:choose(requested.legend_position ?? 'below','above','below','right','off'),
    legend_content:choose(requested.legend_content ?? 'auto','auto','names','names_and_path','numbers'),
  };
  const horizontal = object(object(display.axes).x);
  const xRange = horizontal.mode === 'explicit' && options.x_axis?.minimum == null && options.x_axis?.maximum == null
    ? pair(horizontal.limits) : undefined;
  let match: Match | undefined;
  if (display.peak_match != null) {
    const rule = object(display.peak_match);
    requireValue(rule.rule === 'endpoint-chord/1' && list(rule.participants,order.length,order.length).every((v,i) => v === order[i]));
    match = { anchor_id:key(rule.anchor_id), interval:pair(rule.interval) };
    requireValue(order.includes(match.anchor_id) && order.length > 1);
  }
  const rows = order.map((id,i): SavedRow => {
    const node = object(nodes.get(id));
    const style = resolved[i];
    requireValue(style.id === id && style.order === i+1);
    const source = savedSource(node);
    const selected = object(node.selection);
    const prepared = digest(object(config.source_digests)[id]);
    digest(node.curve_sha256);
    digest(object(config.result_digests)[id]);
    const native = config.native_digests != null ? digest(object(config.native_digests)[id]) : undefined;
    const fit = node.fit == null ? null : object(node.fit);
    const beforeFit = fit?.provenance ? object(fit.provenance) : null;
    const steps = recipe(selected.recipe,source.kind === 'reference');
    if (source.kind === 'reference') requireValue(fit == null && !style.keep_own_settings);
    // For earlier documents a starting row has the input signal exactly.
    // Revisions to the result record alone do not imply a numerical change.
    const starting = steps.level === 'norm' && steps.despike_method !== 'modz';
    const savedSignal = config.signal_digests != null ? object(config.signal_digests)[id]
      : beforeFit?.input_sha256_le_f64 ?? (starting ? node.input_sha256_le_f64 : undefined);
    return {
      id,label:text(style.label,512),source, recipe:steps,
      fitted:fit != null, native, input:digest(node.input_sha256_le_f64), prepared,
      signal:savedSignal == null ? undefined : digest(savedSignal),
      result:digest(beforeFit?.input_result_digest ?? object(config.result_digests)[id]),
      axis:digest(object(node.axis).x_sha256_le_f64),
      factor:finite(style.scale,Number.MIN_VALUE),
      presentation:appearance(style,styles[id],!!match),
    };
  });
  requireValue(new Set(rows.map(r => r.presentation.paletteSlot)).size === rows.length);
  requireValue(rows.every(r => r.recipe.region === rows[0].recipe.region));
  return { pipeline,rows,mode,activeId,xRange,match,options,page:pageOptions(requested.page),outputs:outputs(doc.outputs) };
}
