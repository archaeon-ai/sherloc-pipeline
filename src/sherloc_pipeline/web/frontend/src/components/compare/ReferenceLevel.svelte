<script lang="ts">
  import { createEventDispatcher } from 'svelte';
  import { referenceLevels } from '../../lib/compareReferences';
  import type { ComparisonReference, ReferenceLevel } from '../../lib/types';

  export let item: ComparisonReference;
  export let value: ReferenceLevel;
  export let disabled = false;
  const dispatch = createEventDispatcher<{ change: ReferenceLevel }>();
  const levels = Object.keys(referenceLevels) as ReferenceLevel[];
  $: suppliedOnly = item.available_levels.length === 1;
  $: corrected = item.source_processing_state === 'baseline_corrected' || item.evidence.baseline_removed === true;

  function select(level: string) {
    const choice = levels.find(v => v === level && item.available_levels.includes(v));
    if (choice) dispatch('change',choice);
  }
</script>

<div class="level">
  <label>Level
    <select {value} disabled={disabled || suppliedOnly} on:change={e => select(e.currentTarget.value)}>
      {#each levels as key}
        <option value={key} disabled={!item.available_levels.includes(key)}>{referenceLevels[key]}</option>
      {/each}
      <option disabled>norm → bkg → base</option>
    </select>
  </label>
  <p>
    {#if corrected}Baseline corrected.
    {:else if suppliedOnly}
      {#if item.column_role === 'source_mean'}Only the source mean is available. {/if}
      No documented normalization or baseline history.
    {:else}
      {item.evidence.normalization_basis}
      {#if !item.available_levels.includes('base')}
        {#if item.modality !== 'raman' || !item.evidence.strictly_increasing || item.evidence.break_before.length}
          · Baseline requires a strictly increasing Raman shift axis.
        {:else}
          · Baseline correction unknown.
        {/if}
      {/if}
      · No compatible laboratory background.
    {/if}
  </p>
</div>

<style>
  .level { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: end; }
  label { color: #475569; font-size: 0.82rem; font-weight: 600; margin: 0; flex: 1 0 155px; }
  select { display: block; width: 100%; margin-top: 6px; font-size: 0.87rem; padding: 7px; }
  p { color: #475569; font-size: 0.83rem; line-height: 1.55; flex: 2 1 245px; overflow-wrap: anywhere; }
</style>
