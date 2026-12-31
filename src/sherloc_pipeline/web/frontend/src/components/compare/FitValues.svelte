<script lang="ts">
  import { unitLabel } from '../../lib/compareFormat';
  import type { ComparisonRow } from '../../lib/compareTypes';
  import BandDecision from '../BandDecision.svelte';
  import HydrationStatus from '../HydrationStatus.svelte';

  export let row: ComparisonRow;
  $: fit = row.result.fit;
  // The batch stores single points only, so other rows have no batch decision.
  $: check = row.request.source.kind === 'point' ? fit?.hydration_batch_check : null;
  $: intensity = unitLabel(row.result);
  $: unit = row.result.axis.unit === 'nm' ? 'nm' : 'cm⁻¹';
  const number = (n: number | null, digits = 2) => n == null ? '—' : n.toFixed(digits);
</script>

{#if fit?.status === 'applied' || (fit?.status === 'empty' && check)}
  <section class="card">
    <div class="card-header">
      <strong>{row.result.label}</strong>
      <span>{row.result.path.join(' → ')}</span>
      {#if fit.r_squared != null}<span>R² = {fit.r_squared.toFixed(4)}</span>{/if}
    </div>
    {#if fit.peaks.length}
      {#if check?.bands}
        <p class="decision">{check.screening_note} {check.summary}</p>
      {/if}
      <div class="table">
        <table aria-label="Fit values">
          <thead><tr>
            <th>Center ({unit})</th>
            <th>FWHM ({unit})</th>
            <th>Height ({intensity})</th>
            <th>SNR</th>
            <th>Fit range ({unit})</th>
            {#if check?.bands}<th>Batch</th>{/if}
          </tr></thead>
          <tbody>
            {#each fit.peaks as peak, i}
              <tr>
                <td data-label={'Center ('+unit+')'}>{number(peak.center_cm1)}</td>
                <td data-label={'FWHM ('+unit+')'}>{number(peak.fwhm_cm1)}</td>
                <td data-label={'Height ('+intensity+')'}>{number(peak.amplitude, 4)}</td>
                <td data-label="SNR">{number(peak.snr, 1)}</td>
                <td data-label={'Fit range ('+unit+')'}>{fit.request.fitting.wavenumber_range.join('–')}</td>
                {#if check?.bands}
                  <td data-label="Batch"><BandDecision band={check.bands[i]} /></td>
                {/if}
              </tr>
            {/each}
          </tbody>
        </table>
      </div>
    {:else if check}
      <div class="card-body">
        <HydrationStatus {check} stored={null} wavenumber={row.result.wavenumber} />
      </div>
    {:else}
      <p class="card-body">No peaks were reported in this fit range.</p>
    {/if}
  </section>
{/if}

<style>
  section { margin-top: 14px; }
  .card-header { display: flex; align-items: baseline; flex-wrap: wrap; gap: 6px 16px; }
  span { font-size: 0.85rem; font-weight: 400; color: #475569; }
  .table { overflow: auto; border-radius: 6px; }
  .decision { padding: 10px 16px; font-size: 0.85rem; color: #475569; }
  th, td { text-align: right; white-space: nowrap; }
  th { text-transform: none; letter-spacing: normal; }
  td { font-family: var(--font-mono); font-size: 0.88rem; }
  @media (max-width: 680px) {
    thead { position: absolute; width: 1px; height: 1px; clip-path: inset(50%); overflow: hidden; }
    tbody tr { display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); border-top: 1px solid var(--color-border); }
    td { display: grid; gap: 4px; padding: 8px 10px; border: none; text-align: left; white-space: normal; overflow-wrap: anywhere; }
    td:nth-child(5):last-child { grid-column: 2/-1; }
    td[data-label="Batch"] { font-family: var(--font-sans); justify-items: start; }
    td::before { content: attr(data-label); font: 600 0.79rem var(--font-sans); color: #475569; }
  }
</style>
