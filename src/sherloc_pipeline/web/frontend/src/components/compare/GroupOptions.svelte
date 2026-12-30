<script lang="ts">
  import { createEventDispatcher } from 'svelte';
  import { optionLabels, type Cleaning } from '../../lib/compareGroups';
  import type { Pending } from '../../lib/compareSelection';
  import type { Average, GroupOption } from '../../lib/compareTypes';
  import AverageControls from './AverageControls.svelte';

  export let scans: Pending[];
  export let option: GroupOption;
  export let average: Average;
  export let cleaning: Cleaning | undefined;
  export let disabled: boolean;

  const dispatch = createEventDispatcher<{
    member: { scan: Pending; average: Average };
    remove: Pending;
  }>();
</script>

<div class="group-options">
  <div class="pair">
    <label>Across scans
      <select bind:value={option} {disabled}>
        <option value="all_points">{optionLabels.all_points}</option>
        <option value="scan_averages">{optionLabels.scan_averages}</option>
      </select>
    </label>
    <label>Despike
      <select bind:value={cleaning} {disabled}>
        <option value={undefined} disabled>—</option>
        <option value="none">None</option>
        <option value="ml" disabled={scans.some(g => !g.scan.ml_mask_count || g.scan.data_source === 'pds4')}>ML</option>
      </select>
    </label>
  </div>
  {#if !cleaning}<p role="status">Choose one despike method for all scans.</p>{/if}
  {#if option === 'all_points'}
    <AverageControls value={average} {disabled} on:change={e => average = e.detail} />
  {:else}
    <h3>Within each scan</h3>
    {#each scans as item (item.scan.id)}
      <div class="member">
        <span>Sol {item.scan.sol_number}<br />{item.scan.scan_name}</span>
        <AverageControls value={item.average} {disabled}
          on:change={e => dispatch('member', { scan: item, average: e.detail })} />
      </div>
    {/each}
  {/if}
  <div class="members">
    {#each scans as item (item.scan.id)}
      <button type="button" class="btn-secondary btn-sm" {disabled}
        aria-label={'Remove ' + item.scan.scan_name + ' on sol ' + item.scan.sol_number}
        on:click={() => dispatch('remove', item)}>Sol {item.scan.sol_number} ×</button>
    {/each}
  </div>
  {#if scans.length < 2}<p role="status">Choose at least two whole scans.</p>{/if}
</div>

<style>
  .group-options { border-top: 1px solid var(--color-border); margin-top: 16px; padding-top: 14px; max-width: 565px; }
  .pair, .member { display: grid; grid-template-columns: minmax(0,1.2fr) minmax(0,1fr); gap: 10px; }
  .member { grid-template-columns: minmax(100px,0.6fr) minmax(0,1.4fr); align-items: end; overflow-wrap: anywhere; }
  .member :global(.controls) { margin-top: 6px; }
  .members { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }
  .members button { color: #475569; font-weight: 500; }
  label { color: #475569; font-size: 0.82rem; margin: 0; min-width: 0; }
  select { width: 100%; font-size: 0.87rem; height: 32px; margin-top: 4px; padding: 4px 8px; }
  h3 { font-size: 0.93rem; margin-top: 14px; }
  p, span { font-size: 0.84rem; color: #475569; }
  p { margin-top: 10px; }
  @media (max-width: 580px) { .pair, .member { display: block; } }
</style>
