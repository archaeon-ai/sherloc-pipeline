<script lang="ts">
  import { createEventDispatcher } from 'svelte';
  import { formatValue, type Geometry } from '../../lib/compareDisplay';
  import { styleOf, unitLabel } from '../../lib/compareFormat';
  import type { Bounds, ComparisonRow, Match } from '../../lib/compareTypes';

  export let rows: ComparisonRow[];
  export let anchor: string;
  export let interval: Bounds | undefined;
  export let geometry: Geometry;
  const dispatch = createEventDispatcher<{ close: void; apply: Match }>();
  $: unit = rows[0].request.recipe.region === 'R123' ? 'nm' : 'cm⁻¹';
  $: ready = !!interval && interval.every(Number.isFinite);
  $: valid = ready && geometry.valid && !!geometry.measurements;

  function change(i: 0 | 1, input: HTMLInputElement) {
    const values: Bounds = interval ? [...interval] : [NaN, NaN];
    values[i] = input.valueAsNumber;
    interval = values;
  }
</script>

<section class="card">
  <div class="card-header">
    <h2>Match peak</h2>
    <span>Display only</span>
    <button class="close" aria-label="Close" on:click={() => dispatch('close')}>×</button>
  </div>
  <form on:submit|preventDefault={() => valid && interval && dispatch('apply', { anchor_id: anchor, interval })}>
    <div class="card-body">
      <label>Anchor
        <select bind:value={anchor}>
          {#each rows as row, i}
            <option value={row.request.row_id}>{geometry.labels[i]}</option>
          {/each}
        </select>
      </label>
      <div class="bounds">
        <label>From ({unit})
          <input type="number" step="any" required value={interval?.[0]} on:input={e => change(0,e.currentTarget)} />
        </label>
        <label>To ({unit})
          <input type="number" step="any" required value={interval?.[1]} on:input={e => change(1,e.currentTarget)} />
        </label>
      </div>
      <p>Height above the line between the two ends of the selected interval.</p>
    </div>
    <div class="results" aria-live="polite">
    {#if ready && !valid}
      <p role="alert">Choose one peak inside the interval.</p>
    {/if}
    {#if ready}
      {#each rows as row, i (row.request.row_id)}
        {@const style = styleOf(row,geometry.mode)}
        {@const measurement = geometry.measurements?.[i]}
        <div class="result">
          <div class="identity">
            <svg width="24" height="8" aria-hidden="true">
              <line x1="0" x2="24" y1="4" y2="4" stroke={style.color}
                stroke-width={style.width} stroke-dasharray={style.dash} />
            </svg>
            <strong>{geometry.labels[i]}</strong>
            {#if anchor === row.request.row_id}<span class="badge">Anchor</span>{/if}
          </div>
          {#if measurement}
            <dl>
              <dt>Position</dt><dd>{formatValue(measurement.position,8)} {unit}</dd>
              <dt>Height</dt><dd>{formatValue(measurement.height)} {unitLabel(row.result)}</dd>
              <dt>Scale</dt><dd>{valid ? formatValue(geometry.scales[i],7) : '—'}</dd>
            </dl>
          {:else}
            <p>—</p>
          {/if}
        </div>
      {/each}
    {/if}
    </div>
    <div class="card-body">
      {#if rows.length === 2}
        <p>Check that the two maxima represent the feature you want to compare. Positions stay fixed.</p>
      {:else}
        <p class="caution"><strong>Check the marked positions and factors.</strong> A small fluctuation can become prominent after scaling.</p>
      {/if}
    </div>
    <div class="footer">
      <button type="button" class="btn-secondary" on:click={() => dispatch('close')}>Cancel</button>
      <button class="btn-primary" disabled={!valid}>Apply</button>
    </div>
  </form>
</section>

<style>
  .card-header, .identity, .footer { display: flex; gap: 12px; align-items: center; }
  .close { margin-left: auto; background: transparent; color: #475569; font-size: 1.4rem; padding: 0; }
  h2 { font-size: 1.02rem; }
  span, p, dt { color: #475569; }
  form, span { font-size: 0.86rem; }
  label, .card-body { display: grid; gap: 12px; margin: 0; }
  label { gap: 6px; color: #475569; font-size: 0.84rem; font-weight: 600; }
  .bounds, dl { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 10px; }
  input, select { width: 100%; padding: 8px; min-width: 0; }
  .results { max-height: max(394px, 100vh - 560px); overflow-y: auto; }
  .result, .footer, .results + .card-body { border-top: 1px solid var(--color-border); padding: 16px 20px; }
  .result { padding-block: 11px; }
  .identity { overflow-wrap: anywhere; gap: 8px; }
  .identity svg { flex-shrink: 0; }
  .badge { margin-left: auto; background: #eff6ff; color: #1d4ed8; }
  dl { margin-top: 8px; gap: 4px; grid-template-columns: auto 1fr; }
  dd { text-align: right; font-variant-numeric: tabular-nums; }
  .caution, [role=alert] { color: #92400e; background: #fffbeb; padding: 10px; border-radius: 6px; }
  .caution strong { display: block; margin-bottom: 4px; }
  .footer { justify-content: flex-end; }
  .footer button { min-width: 92px; }
</style>
