<script lang="ts">
  import type { HydrationBatchCheck } from '../lib/types';
  import { hydrationRatio } from '../lib/hydrationDisplay';
  import { gateLine, risingBaselineLine } from '../lib/batchCheck';

  export let check: HydrationBatchCheck | null;
  export let stored: number[] | null;
  export let wavenumber: number[];

  // A stored row gives intervals of channels, not fitted centers.
  function intervals(rows: number[], x: number[]) {
    const ranges = [];
    for (let i = 0; i < rows.length; i++) {
      const first = rows[i];
      while (rows[i + 1] === rows[i] + 1) i++;
      const last = rows[i];
      ranges.push(first === last ? x[first].toFixed(1) : `${x[first].toFixed(1)}–${x[last].toFixed(1)}`);
    }
    return ranges.join(', ');
  }
</script>

{#if stored?.length || check?.screening_note}
  <section aria-label="O-H batch decision" aria-live="polite">
    {#if stored?.length}
      <p class="caution">Stored result · O-H not measured at {intervals(stored, wavenumber)} cm⁻¹.</p>
    {/if}
    {#if check?.screening_note}
      <h4>Batch decision for this fit</h4>
      <p>{check.screening_note}</p>
      {#if !check.bands.length || !check.prefit_snr.passes || !check.r2.passes || !check.r2_storage_floor.passes}
        <p class:caution={check.outcome === 'not_measured'}>{check.summary}</p>
      {/if}
      {#each check.bands as band}
        <div class="band">
          <strong>{band.center_cm1?.toFixed(1)} cm⁻¹</strong>
          <strong class:caution={!band.kept}>{band.kept ? 'Would store' : 'Would reject'}</strong>
        </div>
        {#if band.reasons.length}
          <p>{band.reasons.join('. ')}</p>
        {/if}
        {#if band.fitted_channels && band.height_over_error}
          <p class:caution={!band.fitted_channels.passes}>Fitted channels {band.fitted_channels.value} · need ≥ {band.fitted_channels.threshold}</p>
          <p class:caution={!band.height_over_error.passes}>Height / standard error {hydrationRatio(band.height_over_error.value, band.height_over_error.threshold)} · need ≥ {band.height_over_error.threshold}</p>
        {/if}
      {/each}
      <details>
        <summary>Point rules and fit settings</summary>
        <p>{risingBaselineLine(check.rising_baseline)}</p>
        {#each [check.prefit_snr, check.r2, check.r2_storage_floor] as gate}
          <p>{gateLine(gate)}</p>
        {/each}
        {#each check.setting_differences as difference}
          <p>{difference}</p>
        {/each}
        <p>{check.input_note}</p>
      </details>
    {/if}
  </section>
{/if}

<style>
  section { margin-top: 10px; font-size: 0.8rem; line-height: 1.45; color: var(--color-text); }
  h4 { margin: 8px 0 4px; font-size: 0.85rem; }
  p { margin: 3px 0; }
  .band { display: flex; justify-content: space-between; gap: 5px; flex-wrap: wrap; border-top: 1px solid var(--color-border); padding-top: 6px; margin-top: 6px; }
  .caution { color: #92400e; font-weight: 600; }
  details { margin-top: 7px; color: var(--color-text-secondary); }
  summary { color: var(--color-primary); cursor: pointer; }
</style>
