<script lang="ts">
  import type { ComparisonRow } from '../../lib/compareTypes';

  export let row: ComparisonRow;
  $: fit = row.result.fit;
  $: unit = row.result.axis.unit === 'nm' ? 'nm' : 'cm⁻¹';
  const number = (n: number | null, digits = 2) => n == null ? '—' : n.toFixed(digits);
</script>

{#if fit?.status === 'applied'}
  <section class="card">
    <div class="card-header">
      <strong>{row.result.label}</strong>
      <span>{row.result.path.join(' → ')}</span>
      {#if fit.r_squared != null}<span>R² = {fit.r_squared.toFixed(4)}</span>{/if}
    </div>
    {#if fit.peaks.length}
      <div class="table">
        <table aria-label="Fit values">
          <thead><tr>
            <th>Center ({unit})</th>
            <th>FWHM ({unit})</th>
            <th>Height ({row.result.y_unit})</th>
            <th>SNR</th>
            <th>Fit range ({unit})</th>
          </tr></thead>
          <tbody>
            {#each fit.peaks as peak}
              <tr>
                <td>{number(peak.center_cm1)}</td><td>{number(peak.fwhm_cm1)}</td>
                <td>{number(peak.amplitude, 4)}</td><td>{number(peak.snr, 1)}</td>
                <td>{fit.request.fitting.wavenumber_range.join('–')}</td>
              </tr>
            {/each}
          </tbody>
        </table>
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
  th, td { text-align: right; white-space: nowrap; }
  th { text-transform: none; letter-spacing: normal; }
  td { font-family: var(--font-mono); font-size: 0.88rem; }
</style>
