<script lang="ts">
  import { createEventDispatcher } from 'svelte';
  import { validAverage } from '../../lib/compareSelection';
  import type { Average } from '../../lib/compareTypes';

  export let value: Average;
  export let disabled = false;
  const dispatch = createEventDispatcher<{ change: Average }>();

  function method(name: string) {
    if (name === 'mean' || name === 'median' || name === 'trim_mean') {
      dispatch('change', { method: name });
    }
  }

  function trim(field: HTMLInputElement) {
    if (!field.value && !field.validity.badInput) dispatch('change', { method: 'trim_mean' });
    else dispatch('change', { method: 'trim_mean', trim_pct: field.validity.stepMismatch ? NaN : field.valueAsNumber / 100 });
  }
</script>

<div class="controls">
  <label>Average
    <select {disabled} value={value.method} on:change={e => method(e.currentTarget.value)}>
      <option value="trim_mean">Trimmed mean</option>
      <option value="mean">Mean</option>
      <option value="median">Median</option>
    </select>
  </label>
  {#if value.method === 'trim_mean'}
    <label>Trim per tail (%)
      <input {disabled} type="number" min="0" max="49" step="1" placeholder="Auto"
        value={value.trim_pct == null ? '' : Number((value.trim_pct * 100).toFixed(8))}
        aria-invalid={!validAverage(value)} on:input={e => trim(e.currentTarget)} />
    </label>
  {/if}
</div>
{#if !validAverage(value)}<p role="alert">Enter a whole percent from 0 to 49.</p>{/if}

<style>
  .controls { display: grid; grid-template-columns: 1.15fr 1fr; gap: 10px; align-items: end; margin-top: 12px; }
  label { color: #475569; font-size: 0.82rem; margin: 0; min-width: 0; }
  select, input { width: 100%; font-size: 0.87rem; height: 32px; margin-top: 4px; padding: 4px 8px; color: var(--color-text); }
  p { color: var(--color-error); font-size: 0.85rem; }
</style>
