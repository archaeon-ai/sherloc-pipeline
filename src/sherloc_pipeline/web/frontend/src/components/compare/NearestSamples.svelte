<script lang="ts">
  import { formatValue, nearest, type Geometry } from '../../lib/compareDisplay';
  import { styleOf, unitLabel } from '../../lib/compareFormat';
  import { groupMethod, memberText } from '../../lib/compareGroups';
  import type { ComparisonRow } from '../../lib/compareTypes';

  export let rows: ComparisonRow[];
  export let geometry: Geometry;
  export let query: number;
  export let area: { left: number; top: number; width: number; height: number };
  export let active: string;
  let choices: Record<string,number> = {};

  $: unit = rows[0].request.recipe.region === 'R123' ? 'nm' : 'cm⁻¹';
  $: ({ low, high, bottom, top } = geometry);
  $: reverse = geometry.options.reverse_x;
  $: left = area.left + area.width * (reverse ? high-query : query-low) / (high-low);
  $: samples = rows.map((row,i) => {
    const indices = nearest(row.result, query);
    const id = row.request.row_id;
    const choice = Math.max(0,indices.indexOf(choices[id]));
    const index = indices[choice];
    const x = row.result.x[index], y = row.result.y[index];
    const plotted = y * geometry.scales[i] + geometry.offsets[i];
    return {
      row, id, indices, choice, index, x, y, plotted, ...styleOf(row,geometry.mode), name:geometry.labels[i],
      px: area.width * (reverse ? high-x : x-low) / (high-low), py: area.height * (top-plotted) / (top-bottom),
    };
  });

  export function advance(id: string, delta: -1 | 1) {
    const item = samples.find(s => s.id === id);
    if (!item) return false;
    const next = item.indices[item.choice + delta];
    if (next == null) return false;
    choices = { ...choices, [id]: next };
    return true;
  }
</script>

<div class="crosshair" aria-hidden="true" style:left={left+'px'} style:top={area.top+'px'} style:height={area.height+'px'}>
  <span>{formatValue(query,8)}</span>
</div>
{#each samples as sample}
  {#if sample.px >= 0 && sample.px <= area.width && sample.py >= 0 && sample.py <= area.height}
    <i aria-hidden="true" style:color={sample.color} style:left={area.left+sample.px+'px'} style:top={area.top+sample.py+'px'}></i>
  {/if}
{/each}

<div class="readout">
  <h3>Nearest samples <span>{formatValue(query,8)} {unit}</span></h3>
  <table aria-label="Nearest samples">
    <thead><tr><th>Source</th><th>{unit}</th><th>Intensity</th><th>Index</th><th>Plot</th></tr></thead>
    <tbody>
      {#each samples as sample (sample.id)}
        {@const row = sample.row}
        {@const count = sample.indices.length}
        <tr class:active={sample.id === active}>
          <th scope="row">
            <svg width="22" height="8" aria-hidden="true"><line x2="22" y1="4" y2="4" stroke={sample.color} stroke-width={sample.width} stroke-dasharray={sample.dash} /></svg>
            {sample.name}
            {#if row.request.source.kind === 'group'}
              <span>{groupMethod(row.result.selection)}</span>
              {@const exposure = row.result.selection.exposure}
              {#each memberText(row.result.selection) as member,i}
                <span>{member}
                  {#if exposure?.unit === 'scan'}
                    · Weight {exposure.weights[i]}/{exposure.weights.reduce((sum,value) => sum+value,0)}
                  {/if}
                </span>
              {/each}
              {#if exposure?.unit === 'point'}
                <span>{exposure.weight_basis === 'shots' ? 'Weighted by shots' : 'Each point counts once'}</span>
              {/if}
            {/if}
          </th>
          {#if count}
            <td>{formatValue(sample.x,9)}</td>
            <td>{formatValue(sample.y,8)} {unitLabel(row.result)}</td>
            <td>
              {sample.index}
              {#if count > 1}
                <button disabled={!sample.choice} aria-label={'Previous ' + sample.name}
                  on:click={() => advance(sample.id,-1)}>‹</button>
                {sample.choice + 1} of {count} at this {unit === 'nm' ? 'wavelength' : 'position'}
                <button disabled={sample.choice === count-1} aria-label={'Next ' + sample.name}
                  on:click={() => advance(sample.id,1)}>›</button>
              {:else}
                <span>One native sample</span>
              {/if}
            </td>
            <td>{formatValue(sample.plotted,8)}</td>
          {:else}
            <td colspan="4">—</td>
          {/if}
        </tr>
      {/each}
    </tbody>
  </table>
</div>

<style>
  .crosshair, i { pointer-events: none; position: absolute; }
  .crosshair { border-left: 1px dashed #64748b; }
  .crosshair span { position: absolute; top: -22px; transform: translateX(-50%); background: #334155; color: white; padding: 1px 8px; font: 12px/17px var(--font-mono); border-radius: 4px; }
  i { background: white; border: 2px solid; width: 8px; height: 8px; border-radius: 50%; transform: translate(-50%,-50%); }
  .readout { overflow-x: auto; border-top: 1px solid var(--color-border); }
  h3 { font-size: 0.96rem; margin: 14px 16px; }
  h3 span, th span, td span { color: #475569; font-size: 0.82rem; font-weight: 400; }
  h3 span, td span { margin-left: 10px; }
  th span { display: block; margin-top: 3px; }
  th, td { padding: 8px 16px; text-transform: none; letter-spacing: normal; font-size: 0.84rem; font-variant-numeric: tabular-nums; vertical-align: top; }
  td { white-space: nowrap; }
  th[scope=row] { background: none; min-width: 170px; overflow-wrap: anywhere; }
  tr.active { background: #f6faff; }
  button { color: #1d4ed8; background: transparent; font-size: 1.15rem; line-height: 1; min-width: 26px; padding: 3px; }
</style>
