<script lang="ts">
  import { onMount } from 'svelte';
  import type { RowResult } from '../../lib/compareTypes';
  import { plotText } from '../../lib/compareDisplay';

  export let result: RowResult;
  let element: HTMLDivElement;
  let error = false;

  onMount(() => {
    let live = true;
    let chart: typeof import('plotly.js-basic-dist-min') | undefined;
    async function draw() {
      const plotly = await import('plotly.js-basic-dist-min');
      if (!live) return;
      chart = plotly;
      const x: number[] = [];
      const y: number[] = [];
      const breaks = new Set(result.axis.break_before);
      result.x.forEach((value, index) => {
        if (breaks.has(index)) {
          x.push(NaN);
          y.push(NaN);
        }
        x.push(value);
        y.push(result.y[index]);
      });
      const unit = result.provenance?.intensity_unit ?? result.y_unit;
      const axis = { showgrid: false, zeroline: false, showline: true, linecolor: '#CBD5E1', fixedrange: true };
      await plotly.react(element, [{
        type: 'scatter', mode: 'lines', x, y, connectgaps: false, hoverinfo: 'skip',
        line: { color: '#1E293B', width: 1.1, shape: 'linear', simplify: false },
      }], {
        font: { family: 'Inter, system-ui, sans-serif', color: '#1E293B', size: 10 },
        margin: { t: 8, r: 20, b: 46, l: 46 }, showlegend: false,
        xaxis: { ...axis, title: { text: result.axis.unit === 'nm' ? 'Wavelength (nm)' : 'Raman shift (cm⁻¹)', standoff: 6 }, nticks: 5,
          ticks: 'outside', tickcolor: '#94A3B8' },
        yaxis: { ...axis, showticklabels: false,
          title: { text: 'Intensity (' + plotText(unit) + ')', standoff: 10 } },
      }, { responsive: true, displayModeBar: false, staticPlot: true });
    }
    draw().catch(() => { if (live) error = true; });
    return () => {
      live = false;
      chart?.purge(element);
    };
  });
</script>

{#if error}<p role="alert">Spectrum unavailable</p>{/if}
<div bind:this={element} class="preview" role="img" aria-label={result.label}></div>

<style>
  .preview { height: 196px; overflow: hidden; }
</style>
