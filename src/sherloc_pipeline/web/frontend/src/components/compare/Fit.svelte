<script lang="ts">
  import { resolveComparisonRow } from '../../lib/api';
  import { applyRecipe, cancelProcessing, processing } from '../../lib/compareStore';
  import { buildFitParams, domainDefaults, type FitDomain } from '../../lib/processingChainRun';
  import type { ComparisonRow } from '../../lib/compareTypes';
  import { processingNotice } from '../../lib/stores';
  import HydrationStatus from '../HydrationStatus.svelte';

  export let row: ComparisonRow;
  export let dirty = false;
  const raman = row.request.recipe.region === 'R1';
  const initial = row.request.recipe.fitting;
  let domain: FitDomain = initial?.domain ?? (raman ? 'minerals' : 'fluorescence');
  let values = buildFitParams(domain, initial);
  $: unit = domainDefaults[domain].unit;
  // An outcome belongs to the settings it was made with, not to edited or cleared ones.
  $: fitted = row.request.recipe.fitting;
  $: fit = fitted && !(dirty && fitted.domain === 'hydration')
    && JSON.stringify(values) === JSON.stringify(buildFitParams(fitted.domain, fitted))
    ? row.result.fit : null;
  $: note = fit?.hydration_batch_check?.screening_note;
  // The batch stores single points only, so other rows have no batch decision.
  $: check = row.request.source.kind === 'point' ? fit?.hydration_batch_check : null;
  $: busy = !!$processing && !$processing.error;
  $: invalid = values.wavenumber_range[0] >= values.wavenumber_range[1]
    || values.fwhm_bounds[0] <= 0 || values.fwhm_bounds[0] >= values.fwhm_bounds[1];

  function changeDomain(next: string) {
    if (next !== 'minerals' && next !== 'organics' && next !== 'hydration') return;
    domain = next;
    values = buildFitParams(domain);
  }

  function edit() {
    if ($processing?.fitting) cancelProcessing();
  }

  function run() {
    if (busy || invalid || dirty) return;
    // Freeze the form's two bound pairs before submitting this one row.
    const fitting = buildFitParams(domain, {
      ...values, wavenumber_range: [...values.wavenumber_range], fwhm_bounds: [...values.fwhm_bounds],
    });
    void applyRecipe(row.request.row_id, false, { ...row.request.recipe, fitting }, resolveComparisonRow);
  }
</script>

<form class="fit card-body" on:submit|preventDefault={run} on:input={edit}>
  <div class="heading">
    <h3>Fit</h3>
    {#if fit?.status === 'applied' && fit.n_peaks}
      <span class="badge">{fit.n_peaks} {fit.n_peaks === 1 ? 'peak' : 'peaks'}</span>
      {#if fit.r_squared != null}<span>R² = {fit.r_squared.toFixed(4)}</span>{/if}
    {:else if !check && (fit?.status === 'empty' || (fit?.status === 'applied' && !fit.n_peaks))}
      <span class="badge">No peaks</span>
    {/if}
  </div>
  <div class="pair">
    <label>Domain
      <select value={domain} disabled={!raman} on:change={e => changeDomain(e.currentTarget.value)}>
        {#if raman}
          <option value="minerals">Minerals</option>
          <option value="organics">Organics</option>
          <option value="hydration">Hydration</option>
        {:else}
          <option value="fluorescence">Fluorescence</option>
        {/if}
      </select>
    </label>
    {#if domain !== 'hydration' && domain !== 'fluorescence'}
      <label>Model selection
        <select bind:value={values.model_selection}>
          <option value="aicc">AICc</option>
          <option value="f-test">F-test</option>
        </select>
      </label>
    {/if}
  </div>
  <div class="pair">
    <fieldset>
      <legend>Fit range ({unit})</legend>
      <div class="bounds">
        <input type="number" aria-label="Fit minimum" step="any" required bind:value={values.wavenumber_range[0]} />
        <input type="number" aria-label="Fit maximum" step="any" required bind:value={values.wavenumber_range[1]} />
      </div>
    </fieldset>
    <fieldset>
      <legend>FWHM ({unit})</legend>
      <div class="bounds">
        <input type="number" aria-label="FWHM minimum" step="any" required bind:value={values.fwhm_bounds[0]} />
        <input type="number" aria-label="FWHM maximum" step="any" required bind:value={values.fwhm_bounds[1]} />
      </div>
    </fieldset>
  </div>
  <div class="pair">
    <label>Max peaks<input type="number" required min="1" max="10" bind:value={values.max_peaks} /></label>
    <label>Min SNR<input type="number" required min="1" max="20" step="0.5" bind:value={values.min_snr} /></label>
  </div>
  {#if $processing?.fitting}
    <div class="status" aria-live="polite">
      {#if $processing.error}
        <p role="alert">Unavailable · {$processing.error}</p>
      {:else}
        <p role="status">{$processingNotice?.message ?? 'Pending'}</p>
      {/if}
      <button type="button" class="btn-secondary btn-sm" on:click={cancelProcessing}>Cancel</button>
    </div>
  {:else if fit?.status === 'refused' || check?.rising_baseline?.status === 'flagged'}
    <p class="refused" role="alert">Rising baseline: hydration not assessed.</p>
  {:else if fit?.status === 'skipped' || (fit?.status === 'empty' && !check)}
    <p role="status">{fit.status === 'skipped' ? 'Fit skipped.' : 'No peaks were reported in this fit range.'}</p>
  {/if}
  {#if check?.bands}
    <HydrationStatus {check} stored={null} wavenumber={row.result.wavenumber} />
  {:else if note}
    <p>{note}</p>
  {/if}
  <button type="submit" class="btn-primary" disabled={busy || invalid || dirty || (!!$processing && !$processing.fitting)}>
    {$processing?.fitting && $processing.error ? 'Retry' : 'Fit Spectrum'}
  </button>
</form>

<style>
  form { border-top: 1px solid var(--color-border); display: grid; gap: 12px; }
  .heading, .status { display: flex; gap: 10px; align-items: center; }
  .heading { font-size: 0.84rem; }
  .heading h3 { font-size: 1rem; }
  .badge { background: #dcfce7; color: #166534; }
  .pair, .bounds { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 10px; }
  .bounds { gap: 4px; }
  label, legend { font-size: 0.83rem; color: #475569; font-weight: 600; margin: 0; }
  fieldset { min-width: 0; border: 0; }
  select, input { width: 100%; margin-top: 5px; padding: 7px 6px; min-width: 0; color: var(--color-text); font-size: 0.87rem; }
  .btn-primary { justify-self: end; }
  p { color: #475569; font-size: 0.87rem; }
  .refused, [role=alert] { color: #b91c1c; }
  .status { justify-content: space-between; }
</style>
