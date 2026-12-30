<script lang="ts">
  import { createEventDispatcher } from 'svelte';
  import { comparison, setDisplayScale } from '../../lib/compareStore';
  import { stack } from '../../lib/compareDisplay';
  import type { ComparisonRow } from '../../lib/compareTypes';

  export let row: ComparisonRow;
  const dispatch = createEventDispatcher<{ close: void }>();
  const { rows, xRange, mode, match } = $comparison;
  let scale = stack(rows, xRange, mode, match).scales[rows.indexOf(row)] ?? 1;
  let invalid = false;
  $: valid = scale > 0 && Number.isFinite(scale);

  function apply() {
    if (!valid || $comparison.match) return;
    invalid = !setDisplayScale(row.request.row_id,scale);
    if (!invalid) dispatch('close');
  }
</script>

<section class="card">
  <div class="card-header">
    <h2>Format</h2>
    <span>{row.result.label}</span>
    <button class="close" aria-label="Close" on:click={() => dispatch('close')}>×</button>
  </div>
  <form class="card-body" on:submit|preventDefault={apply}>
    <label>Display scale
      <input type="number" required step="any" bind:value={scale} disabled={!!$comparison.match} on:input={() => invalid = false} />
    </label>
    {#if $comparison.match}
      <p>Reset scale before using a manual factor.</p>
    {:else if !valid || invalid}
      <p role="alert">Display scale must be positive and finite.</p>
    {/if}
    <div class="actions">
      <button type="button" class="btn-secondary" on:click={() => dispatch('close')}>Cancel</button>
      <button class="btn-primary" type="submit" disabled={!valid || !!$comparison.match}>Apply</button>
    </div>
  </form>
</section>

<style>
  .card-header, .actions, label { display: flex; gap: 12px; align-items: center; }
  .actions { justify-content: flex-end; }
  .close { margin-left: auto; background: transparent; color: #475569; font-size: 1.4rem; padding: 0; }
  h2 { font-size: 1.02rem; }
  span, p { font-weight: 400; color: #475569; overflow-wrap: anywhere; }
  form, span { font-size: 0.86rem; }
  label { font-weight: 600; margin: 0; }
  input { width: 8rem; margin-left: auto; }
  form { display: grid; gap: 16px; }
  [role=alert] { color: #92400e; }
</style>
