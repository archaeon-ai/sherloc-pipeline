<script lang="ts">
  import { createEventDispatcher, onMount } from 'svelte';
  import type { Dash, Data, Layout, PlotMouseEvent, PlotRelayoutEvent } from 'plotly.js';
  import { colorOf, formatTicks, styleOf } from '../../lib/compareFormat';
  import PlotKey from './PlotKey.svelte';
  import NearestSamples from './NearestSamples.svelte';
  import { formatValue, median, plotText, tickInterval, type Geometry } from '../../lib/compareDisplay';
  import type { Bounds, ComparisonRow } from '../../lib/compareTypes';

  export let rows: ComparisonRow[];
  export let geometry: Geometry;
  export let active: string;
  export let matching = false;
  export let panelEditing = false;
  let query: number | undefined;
  let samples: NearestSamples | undefined;
  let frame: HTMLDivElement;
  let area: { left: number; top: number; width: number; height: number } | undefined;
  let dragging = false;
  const dispatch = createEventDispatcher<{ select: string; range: Bounds | undefined }>();
  let host: HTMLDivElement;
  let plotly: typeof import('plotly.js-basic-dist-min') | undefined;
  let live = false;
  let error = '';
  let generation = 0;
  let dimensions: { width?: number; height?: number } = {};
  let listening = false;
  $: nm = rows[0]?.request.recipe.region === 'R123';
  $: if (matching || (query != null && (query < geometry.low || query > geometry.high))) query = undefined;

  function plotBounds() {
    const box = host?.querySelector('rect.nsewdrag')?.getBoundingClientRect();
    if (!box?.width || !frame) return undefined;
    const outer = frame.getBoundingClientRect();
    return { left: box.left - outer.left, top: box.top - outer.top, width: box.width, height: box.height };
  }

  function inspect(e: PointerEvent) {
    if (matching || dragging || e.buttons || !area) return;
    const rect = frame.getBoundingClientRect();
    const horizontal = (e.clientX - rect.left - area.left) / area.width;
    const vertical = (e.clientY - rect.top - area.top) / area.height;
    if (horizontal < 0 || horizontal > 1 || vertical < 0 || vertical > 1) return;
    query = geometry.low + (geometry.options.reverse_x ? 1-horizontal : horizontal) * (geometry.high - geometry.low);
  }

  function keyboard(e: KeyboardEvent) {
    if (matching || !area) return;
    if (e.key === 'Escape') { query = undefined; return; }
    if (!['Home','End','ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key)) return;
    e.preventDefault();
    const direction = e.key === 'ArrowLeft' || e.key === 'ArrowDown' ? -1 : 1;
    if (e.key.startsWith('Arrow') && samples?.advance(active, direction)) return;
    const row = rows.find(r => r.request.row_id === active) ?? rows[0];
    const x = row.result.x.filter(v => geometry.low <= v && v <= geometry.high).sort((a,b) => a-b);
    if (geometry.options.reverse_x) x.reverse();
    if (e.key === 'Home') query = x[0];
    else if (e.key === 'End') query = x.at(-1);
    else if (direction === 1) query = x.find(v => query == null || (geometry.options.reverse_x ? v < query : v > query)) ?? x.at(-1);
    else query = x.reverse().find(v => query == null || (geometry.options.reverse_x ? v > query : v < query)) ?? x.at(-1);
  }

  let marginNumbers = false;
  $: position = geometry.options.legend_position ?? 'below';
  $: implicit = !geometry.options.legend_content || geometry.options.legend_content === 'auto';
  $: keyVisible = position !== 'off' && (rows.length <= 6 || !implicit || !marginNumbers || fitCount > 0);
  $: fitCount = rows.filter(r => r.result.fit_y).length;

  function relayout(event: PlotRelayoutEvent) {
    dragging = false;
    query = undefined;
    if (event['xaxis.autorange'] === true) dispatch('range', undefined);
    else {
      const lo = Number(event['xaxis.range[0]']);
      const hi = Number(event['xaxis.range[1]']);
      if (Number.isFinite(lo) && Number.isFinite(hi) && lo !== hi) {
        dispatch('range', lo < hi ? [lo,hi] : [hi,lo]);
      }
    }
  }

  onMount(() => {
    live = true;
    // The values table changes the space available without resizing the window.
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      if (live && width && height && (dimensions.width !== width || dimensions.height !== height)) {
        dimensions = { width, height };
      }
    });
    observer?.observe(host);
    import('plotly.js-basic-dist-min').then(module => {
      if (live) plotly = module;
    }).catch(() => {
      if (live) error = 'Spectrum unavailable';
    });
    return () => {
      live = false;
      observer?.disconnect();
      plotly?.purge(host);
    };
  });

  function trace(row: ComparisonRow, index: number, placement: Geometry, model = false): Data {
    const { result } = row;
    const offset = placement.offsets[index], scale = placement.scales[index];
    // Plotly also accepts SVG dash lengths. Its type declaration lists only
    // named patterns, whose gap proportions differ from the print strokes.
    const style = styleOf(row,placement.mode);
    const x: number[] = [];
    const y: number[] = [];
    const intensity: number[] = [];
    const values = model ? result.fit_y! : result.y;
    const breaks = new Set(result.axis.break_before);
    for (let i = 0; i < result.x.length; i++) {
      if (breaks.has(i)) {
        x.push(NaN);
        y.push(NaN);
        intensity.push(NaN);
      }
      x.push(result.x[i]);
      const value = values[i];
      y.push(value == null ? NaN : value * scale + offset);
      intensity.push(value ?? NaN);
    }
    const domain = result.fit?.request.fitting.domain ?? '';
    const fitName = (fitCount > 1 ? (index+1) + '  ' : '') + domain.charAt(0).toUpperCase() + domain.slice(1) + ' fit';
    return {
      visible: placement.absent.includes(index) ? 'legendonly' : true,
      legendgroup: row.request.row_id, legendrank: index * 2 + Number(model),
      type: 'scatter', mode: 'lines', x, y, connectgaps: false, customdata: intensity,
      name: model ? fitName : rows.length > 6 ? String(index + 1) : plotText((rows.length >= 3 ? (index + 1) + '  ' : '') + placement.labels[index]),
      line: model ? {
        color: '#1E293B', width: 1.5, dash: '4.5,2.7' as Dash, shape: 'linear', simplify: false,
      } : {
        color: style.color, width: style.width, dash: style.dash === 'none' ? 'solid' : style.dash as Dash,
        shape: 'linear', simplify: false,
      },
      hoverinfo: 'none',
    };
  }

  function previewShapes(series: ComparisonRow[], placement: Geometry) {
    const shapes: Layout['shapes'] = [];
    const markers: Layout['annotations'] = [];
    const interval = placement.match?.interval;
    if (matching && interval && interval.every(Number.isFinite) && interval[0] < interval[1]) {
      shapes.push({
        type: 'rect', layer: 'below', yref: 'paper', x0: interval[0], x1: interval[1], y0: 0, y1: 1,
        fillcolor: '#eff6ff', line: { color: '#93c5fd', width: 1 },
      });
      placement.measurements?.forEach((m,i) => {
        if (!m || !placement.valid) return;
        const { x, y } = series[i].result;
        const transform = (j: number) => y[j] * placement.scales[i] + placement.offsets[i];
        const top = transform(m.peak);
        shapes.push({
          type:'line', x0:x[m.left], x1:x[m.right], y0:transform(m.left), y1:transform(m.right),
          line: { color:'#475569', width:1, dash:'dot' },
        }, {
          type:'line', x0:m.position, x1:m.position, y0:top-m.height*placement.scales[i], y1:top,
          line: { color:'#475569', width:1 },
        });
        markers.push({
          x:m.position, y:top, text:'●', showarrow:false, xanchor:'center', yanchor:'middle',
          font: { size:13, color:colorOf(series[i]) },
        });
      });
    }
    return { shapes, markers };
  }

  async function draw(series: ComparisonRow[], placement: Geometry, size: typeof dimensions, preview: boolean) {
    if (!plotly || !host || !series.length) return;
    const drawId = ++generation;
    const { low, high, bottom, top, offsets, scales, absent } = placement;
    const overlay = placement.mode === 'overlay';
    const { options } = placement;
    const numbered = series.length >= 3 && !overlay && options.legend_position !== 'off';
    const showY = overlay && placement.comparable;
    const { shapes, markers } = preview ? previewShapes(series, placement) : { shapes: [], markers: [] };
    const annotations = !numbered ? [] : series.flatMap(({ result }, i) => absent.includes(i) ? [] : [{
      x: 1.018, xref: 'paper' as const, xanchor: 'left' as const, yref: 'y' as const,
      y: median(result.y.filter((_, j) => low <= result.x[j] && result.x[j] <= high)) * scales[i] + offsets[i],
      text: String(i + 1), showarrow: false,
    }]);
    // The external key already carries the numbers if two margins collide.
    if (annotations.some(item => item.y < bottom || item.y > top) || annotations.some((item,i) => annotations.slice(0,i).some(other =>
      Math.abs(other.y - item.y) * ((size.height ?? 500) - 126) < 15 * (top-bottom)
    ))) annotations.length = 0;
    const axis = (dim:'x'|'y') => {
      const horizontal = dim === 'x';
      const controls = (horizontal ? options.x_axis : options.y_axis) ?? {};
      const [start,end] = horizontal ? [low,high] : [bottom,top];
      const tickStep = controls.interval ?? tickInterval(end-start);
      const show = horizontal || showY;
      return {
        fixedrange: !horizontal || (panelEditing && !matching),
        range: horizontal && options.reverse_x ? [end,start] : [start,end],
        showgrid: options.grid === 'both' || options.grid === dim,
        griddash: (options.grid_line === 'dotted' ? 'dot' : 'solid') as Dash,
        gridcolor:'#CBD5E1', gridwidth:1, zeroline:false, showline:true, linecolor:'#CBD5E1',
        showticklabels: controls.numbers ?? show,
        ticks: (controls.ticks ?? show) ? 'outside' as const : '' as const, tickcolor:'#94A3B8',
        ...(tickStep && formatTicks(start,end,tickStep)),
        automargin: true, tickangle: 0,
        title:{ text:plotText(horizontal ? placement.xLabel : placement.label), standoff:horizontal ? 15 : 20 },
      };
    };
    try {
      const groups = series.map((r, i) => [
        trace(r, i, placement),
        ...(r.result.fit_y ? [trace(r, i, placement, true)] : []),
      ]);
      const traces = (overlay ? groups.reverse() : groups).flat();
      const graph = await plotly.react(host, traces, {
        font: { family: 'Inter, system-ui, sans-serif', color: '#1E293B', size: 12 },
        ...size, shapes, annotations: [...annotations, ...markers],
        margin: { t: 30, b: placement.xLabel ? 62 : 40, l: (size.width ?? 500) < 480 ? 52 : 76, r: numbered ? 46 : 26 },
        dragmode: 'zoom', xaxis: axis('x'), yaxis: axis('y'), showlegend:false,
      }, { responsive: true, displayModeBar: false, displaylogo: false, showTips: false });
      if (!live || drawId !== generation) return;
      marginNumbers = !!annotations.length;
      area = plotBounds();
      if (!listening && graph?.on) {
        graph.on('plotly_relayout', relayout);
        graph.on('plotly_click', (event: PlotMouseEvent) => {
          const item = rows.find(r => r.request.row_id === event.points[0]?.data?.legendgroup);
          if (item) dispatch('select', item.request.row_id);
        });
        listening = true;
      }
      error = '';
    } catch {
      if (live && drawId === generation) error = 'Spectrum unavailable';
    }
  }

  $: if (plotly && rows.length) void draw(rows, geometry, dimensions, matching);
</script>

{#if error}<p role="alert">{error}</p>{/if}
{#if !geometry.common && !geometry.absent.length}<p role="status">No common coverage</p>{/if}
{#each geometry.absent as i}<p role="status">{rows[i].result.label} · No samples in the current range</p>{/each}
{#if matching && geometry.valid && geometry.match}
  <div class="info"><strong>Preview</strong>{geometry.match.interval.map(v => formatValue(v,8)).join('–')} {nm ? 'nm' : 'cm⁻¹'}</div>
{/if}
<div class="frame" bind:this={frame} on:pointermove={inspect}
  on:pointerdown={e => { if (e.target instanceof Node && host.contains(e.target)) { dragging = true; query = undefined; } }}
  on:pointerup={() => dragging = false} on:pointercancel={() => dragging = false}
  on:pointerleave={() => { dragging = false; if (!frame.contains(document.activeElement)) query = undefined; }}>
  {#if keyVisible && position === 'above'}<PlotKey {rows} {geometry} />{/if}
  <div class="plot-area" class:with-key={keyVisible && position === 'right'}>
  <div class="stack" class:fitted={fitCount > 0} bind:this={host} role="img"
    aria-label={(geometry.mode === 'stack' ? 'Stacked ' : 'Overlaid ') + (nm ? 'fluorescence spectra' : 'Raman spectra')}></div>
    {#if keyVisible && position === 'right'}<PlotKey {rows} {geometry} />{/if}
  </div>
  {#if keyVisible && position === 'below'}<PlotKey {rows} {geometry} />{/if}
  {#if !matching && area}
    <div class="keyboard" role="slider" tabindex="0" aria-label="Nearest samples" on:keydown={keyboard}
      style:left={area.left+'px'} style:top={area.top+'px'} style:width={area.width+'px'} style:height={area.height+'px'}
      aria-valuemin={geometry.low} aria-valuemax={geometry.high} aria-valuenow={query ?? geometry.low}></div>
  {/if}
  {#if query != null && area && !matching}
    <NearestSamples bind:this={samples} {area} {query} {geometry} {rows} {active} />
  {/if}
</div>

<style>
  .frame { position: relative; }
  .plot-area { min-width: 0; }
  .plot-area.with-key { display: grid; grid-template-columns: minmax(0,1fr) minmax(95px,24%); align-items: center; }
  .keyboard { pointer-events: none; position: absolute; }
  .keyboard:focus-visible { outline: 2px solid var(--color-primary); outline-offset: -2px; }
  .info { display: flex; gap: 12px; font-size: 0.88rem; padding: 12px 18px 0; color: #475569; }
  .info strong { color: #1d4ed8; }
  p { color: #92400e; padding: 8px 16px; }
  .stack.fitted { height: clamp(390px, calc(100vh - 479px), 660px); }
  .stack { height: clamp(410px, calc(100vh - 276px), 875px); min-width: 0; }
</style>
