<script lang="ts">
  import type { DisplayPoint, ScalarLayer } from '../../lib/types/map';
  import { hydrationRatio } from '../../lib/hydrationDisplay';
  import { unavailable } from '../../lib/mapHydration';

  export let layers: ScalarLayer[];
  export let points: DisplayPoint[];
  export let selected: number | null;

  $: values = layers.find(l => l.domain === 'hydration' && l.class_id === null)?.values ?? [];
  $: result = values[points.findIndex(p => p.index === selected)]?.hydration;
  $: unscreened = values.filter(v => v.hydration?.screened === false).length;
  $: hasGaps = values.some(v => unavailable(v.status));
</script>

{#if values.some(v => v.hydration)}
  <section aria-label="Live O-H fit" aria-live="polite">
    <h4>Live O-H fit{selected == null ? '' : ` · Point ${selected}`}</h4>
    {#if unscreened}
      <p class="notice">O-H not screened for cosmic rays at {unscreened} of {values.length} points.</p>
    {/if}
    {#if hasGaps}
      <p><span class="cross" aria-hidden="true">×</span> Not assessed or not measured</p>
    {/if}
    {#if result}
      {#if result.screened === false && unscreened < values.length}
        <p class="notice">Selected point · unscreened</p>
      {/if}
      {#if result.status === 'not_assessed'}
        <p class="notice">O-H not assessed. {result.reason}.</p>
      {:else if result.status === 'not_measured'}
        <p class="notice">O-H not measured. {result.reason}.</p>
      {:else if result.peaks.length}
        <p>{result.status === 'below_threshold' ? 'Below display threshold' : 'O-H detected'}</p>
        {#each result.peaks as peak}
          <p class="mono">{peak.center_cm1?.toFixed(1)} cm⁻¹ · SNR {hydrationRatio(peak.snr, 3)} · FWHM {peak.fwhm_cm1?.toFixed(1)}</p>
        {/each}
        {#if result.reason}
          <p class="notice">O-H not measured elsewhere. {result.reason}.</p>
        {/if}
      {:else}
        <p>No O-H band detected.</p>
      {/if}
    {:else}
      <p>Select a point for its O-H bands and coverage.</p>
    {/if}
  </section>
{/if}

<style>
  section { padding: 10px 12px; background: var(--color-surface); border: 1px solid var(--color-border); border-radius: var(--radius-md); font-size: 0.8rem; }
  h4 { font-size: 0.84rem; margin: 0 0 5px; }
  p { margin: 4px 0 0; line-height: 1.45; }
  .mono { font-size: 0.76rem; }
  .notice { color: #92400e; font-weight: 600; }
  .cross { background: #352306; color: #ffbf36; border-radius: 50%; display: inline-block; text-align: center; font-size: 16px; line-height: 17px; width: 17px; }
</style>
