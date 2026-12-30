<script lang="ts">
  import { createEventDispatcher, onMount } from 'svelte';
  import type { Dash, Data, PlotMouseEvent, PlotRelayoutEvent } from 'plotly.js';
  import { groupMethod, memberText } from '../../lib/compareGroups';
  import { lineSample, median, palette, plotText, stack, tickInterval } from '../../lib/compareDisplay';
  import type { Bounds, ComparisonRow } from '../../lib/compareTypes';

  export let rows: ComparisonRow[];
  export let range: Bounds | undefined = undefined;
  const dispatch = createEventDispatcher<{ select: string; range: Bounds | undefined }>();
  let host: HTMLDivElement;
  let plotly: typeof import('plotly.js-basic-dist-min') | undefined;
  let live = false;
  let error = '';
  let generation = 0;
  let dimensions: { width?: number; height?: number } = {};
  let listening = false;
  $: nm = rows[0]?.request.recipe.region === 'R123';
  $: geometry = stack(rows, range);
  $: fitCount = rows.filter(r => r.result.fit_y).length;

  function relayout(event: PlotRelayoutEvent) {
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

  function trace(row: ComparisonRow, index: number, offset: number, model = false): Data {
    const { result } = row;
    const members = row.request.source.kind === 'group'
      ? [groupMethod(result.selection), ...memberText(result.selection)].map(label => '<br>' + plotText(label)).join('')
      : '';
    // Plotly also accepts SVG dash lengths. Its type declaration lists only
    // named patterns, whose gap proportions differ from the print strokes.
    const pattern = lineSample(row.paletteSlot);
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
      y.push(value == null ? NaN : value + offset);
      intensity.push(value ?? NaN);
    }
    const domain = result.fit?.request.fitting.domain ?? '';
    const fitName = (fitCount > 1 ? (index+1) + '  ' : '') + domain.charAt(0).toUpperCase() + domain.slice(1) + ' fit';
    return {
      legendgroup: row.request.row_id,
      type: 'scatter', mode: 'lines', x, y, connectgaps: false, customdata: intensity,
      name: model ? fitName : rows.length > 6 ? String(index + 1) : plotText((rows.length >= 3 ? (index + 1) + '  ' : '') + result.label),
      line: model ? {
        color: '#1E293B', width: 1.55, dash: '4.5,2.7' as Dash, shape: 'linear', simplify: false,
      } : {
        color: palette[row.paletteSlot % palette.length], width: 1.55, dash: pattern === 'none' ? 'solid' : pattern as Dash,
        shape: 'linear', simplify: false,
      },
      hovertemplate: '%{x} ' + (nm ? 'nm' : 'cm⁻¹') + ' · %{customdata}' + members + '<extra></extra>',
    };
  }

  async function draw(series: ComparisonRow[], placement: ReturnType<typeof stack>, size: typeof dimensions) {
    if (!plotly || !host || !series.length) return;
    const drawId = ++generation;
    const { low, high, bottom, top, offsets, absent } = placement;
    const unit = series.every(row => row.result.y_unit === 'counts') ? 'counts' : 'source units';
    const annotations = series.length < 3 ? [] : series.flatMap(({ result }, i) => absent.includes(i) ? [] : [{
      x: 1.018, xref: 'paper' as const, xanchor: 'left' as const, yref: 'y' as const,
      y: median(result.y.filter((_, j) => low <= result.x[j] && result.x[j] <= high)) + offsets[i],
      text: String(i + 1), showarrow: false,
    }]);
    const axis = { showgrid: false, zeroline: false, showline: true, linecolor: '#CBD5E1', fixedrange: true };
    try {
      const traces = series.flatMap((r, i) => [
        trace(r, i, offsets[i]),
        ...(r.result.fit_y ? [trace(r, i, offsets[i], true)] : []),
      ]);
      const graph = await plotly.react(host, traces, {
        font: { family: 'Inter, system-ui, sans-serif', color: '#1E293B', size: 12 },
        ...size, annotations, margin: { t: 26, b: series.length > 6 ? 72 : 100, l: 76, r: 54 },
        dragmode: 'zoom',
        xaxis: { ...axis, fixedrange: false, range: [low, high], ticks: 'outside', tickcolor: '#94A3B8',
          tickmode: 'linear', tick0: 0, dtick: tickInterval(high - low),
          title: { text: nm ? 'Wavelength (nm)' : 'Raman shift (cm⁻¹)', standoff: 15 } },
        yaxis: { ...axis, range: [bottom, top], showticklabels: false,
          title: { text: 'Intensity (' + unit + ', offset)', standoff: 20 } },
        showlegend: series.length <= 6, legend: { orientation: 'h', x: 0.5, xanchor: 'center', y: -0.15,
          yanchor: 'top', itemclick: false, itemdoubleclick: false },
      }, { responsive: true, displayModeBar: false, displaylogo: false });
      if (!live || drawId !== generation) return;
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

  $: if (plotly && rows.length) void draw(rows, geometry, dimensions);
</script>

{#if error}<p role="alert">{error}</p>{/if}
{#if geometry.union}<p role="status">No common coverage</p>{/if}
{#each geometry.absent as i}<p role="status">{rows[i].result.label} · No samples in the current range</p>{/each}
<div class="stack" class:fitted={fitCount > 0} bind:this={host} role="img" aria-label={nm ? 'Stacked fluorescence spectra' : 'Stacked Raman spectra'}></div>

<style>
  p { color: #92400e; padding: 8px 16px; }
  .stack.fitted { height: clamp(390px, calc(100vh - 429px), 660px); }
  .stack { height: clamp(410px, calc(100vh - 236px), 875px); min-width: 0; }
</style>
