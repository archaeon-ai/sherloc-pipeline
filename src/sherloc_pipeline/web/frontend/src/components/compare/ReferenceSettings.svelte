<script lang="ts">
  import { onDestroy } from 'svelte';
  import { resolveComparisonRow } from '../../lib/api';
  import { applyRecipe, cancelProcessing, comparison, horizontalRange, processing } from '../../lib/compareStore';
  import { referenceRecipe } from '../../lib/compareReferences';
  import { processingNotice } from '../../lib/stores';
  import type { ComparisonRow } from '../../lib/compareTypes';
  import type { ReferenceLevel as Level } from '../../lib/types';
  import ReferenceLevel from './ReferenceLevel.svelte';
  import ReferenceDetails from './ReferenceDetails.svelte';

  export let row: ComparisonRow;
  const item = row.result.reference!;
  const initial = row.request.recipe;
  let level: Level = initial.level === 'bkg_base' ? 'supplied' : initial.level;
  const baseline = initial.baseline ?? row.result.defaults.baseline;
  let exponent = Math.log10(baseline.lam);
  let iterations = baseline.max_iter;
  let zoomed = !!initial.baseline?.wavenumber_range;
  $: range = horizontalRange($comparison);
  $: pending = !!$processing && !$processing.error;

  function apply() {
    if (pending || (level === 'base' && zoomed && !range)) return;
    const recipe = referenceRecipe({item, level, baseline:{
      method:baseline.method,lam:10**exponent,max_iter:iterations,
      ...(zoomed && range ? { wavenumber_range:range } : {}),
    }});
    void applyRecipe(row.request.row_id,false,recipe,resolveComparisonRow);
  }

  onDestroy(cancelProcessing);
</script>

<form on:submit|preventDefault={apply} on:input={cancelProcessing}>
  <ReferenceLevel {item} value={level} disabled={pending} on:change={e => level=e.detail} />
  {#if level === 'base'}
    <label>asPLS baseline
      <select bind:value={zoomed} disabled={pending}>
        <option value={false}>Full range</option>
        <option value={true} disabled={!range}>Current zoom</option>
      </select>
    </label>
    <label>λ {Number(10**exponent).toExponential(1)}
      <input type="range" min="4" max="8" step="0.1" aria-label="Smoothness" bind:value={exponent} disabled={pending} />
    </label>
    <label>Iterations<input type="number" required min="1" max="50" bind:value={iterations} disabled={pending} /></label>
  {/if}
  {#if item.available_levels.length > 1}
    {#if $processing?.error}<p role="alert">Unavailable · {$processing.error}</p>{/if}
    <div class="actions">
      {#if pending}<span role="status">{$processingNotice?.message ?? 'Pending'}</span>{/if}
      {#if $processing}<button type="button" class="btn-secondary btn-sm" on:click={cancelProcessing}>Cancel</button>{/if}
      <button type="submit" class="btn-primary btn-sm" disabled={pending || (level==='base' && zoomed && !range)}>
        {$processing?.error ? 'Retry' : 'Apply'}
      </button>
    </div>
  {/if}
</form>
<ReferenceDetails {item} axis={row.result.axis} />

<style>
  form { padding: 14px 16px; display: grid; gap: 10px; border-bottom: 1px solid var(--color-border); }
  .actions, label { display: flex; gap: 10px; font-size: 0.83rem; align-items: center; margin: 0; }
  .actions { justify-content: flex-end; }
  input, select { width: 48%; margin-left: auto; font-size: 0.84rem; padding: 6px; }
  [role=alert] { color: var(--color-error); }
</style>
