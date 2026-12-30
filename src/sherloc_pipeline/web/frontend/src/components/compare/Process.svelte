<script lang="ts">
  import { createEventDispatcher, onDestroy } from 'svelte';
  import { resolveComparisonRow } from '../../lib/api';
  import {
    applyRecipe, cancelProcessing, comparison, horizontalRange, processing, processTargets, setKeepOwn,
  } from '../../lib/compareStore';
  import type { ComparisonRow, Recipe } from '../../lib/compareTypes';
  import Fit from './Fit.svelte';
  import GroupDetails from './GroupDetails.svelte';
  import { processingNotice } from '../../lib/stores';

  export let row: ComparisonRow;
  const dispatch = createEventDispatcher<{ close: void }>();
  const initial = row.request.recipe;
  const id = row.request.row_id;
  const raman = initial.region === 'R1';
  let all = false;
  let dirty = false;
  let editRevision = 0;
  let level = initial.level;
  let cleaning = raman || initial.despike_method !== 'modz' ? initial.despike_method : 'none';
  let modz = { ...(initial.despike_params ?? row.result.defaults.modz) };
  let background: 'as' | 'fs' | '' = initial.background?.bg_type ?? '';
  let autoScale = typeof initial.background?.scale !== 'number';
  let scale = typeof initial.background?.scale === 'number' ? initial.background.scale : 1;
  const baseline = initial.baseline ?? row.result.defaults.baseline;
  let logLambda = Math.log10(baseline.lam);
  let iterations = baseline.max_iter;
  let zoomRange = horizontalRange($comparison);
  $: zoomRange = horizontalRange($comparison);
  let range = baseline.wavenumber_range && zoomRange ? 'zoom' : 'full';

  $: targets = processTargets($comparison.rows, id, all);
  $: canMask = targets.every(r => (r.memberScans ?? [r.scan])
    .every(s => (s?.ml_mask_count ?? 0) > 0 && s?.data_source !== 'pds4'));
  $: missingExposure = targets.some(r => r.request.source.kind === 'group'
    && r.result.selection.exposure?.reference_count == null);
  $: needsBg = level === 'bkg_base';
  $: needsBase = level !== 'norm';
  $: pointWarning = needsBg && targets.some(r => r.request.source.kind === 'point');
  $: valid = targets.length > 0 && (cleaning !== 'ml' || canMask)
    && (!needsBg || (!!background && !(autoScale && missingExposure))) && (!needsBase || range !== 'zoom' || !!zoomRange);
  $: appliedBg = row.result.steps.find(step => step.operation === 'background');
  $: appliedBase = row.result.steps.find(step => step.operation === 'baseline');
  $: fitMessages = (row.result.steps.find(step => step.operation === 'fit')?.results.reasons ?? []) as string[];
  $: appliedModz = row.result.steps.find(step => step.operation === 'modz');
  $: pending = !!$processing && !$processing.error;

  function edit(e: Event) {
    cancelProcessing();
    editRevision++;
    if (!(e.target as Element)?.closest('.check-keep')) dirty = true;
  }

  async function apply() {
    if (!valid || pending) return;
    const recipe: Recipe = {
      region: initial.region,
      despike_method: cleaning,
      ...(cleaning === 'modz' ? { despike_params: { ...modz } } : {}),
      level,
    };
    if (needsBg && background) recipe.background = { bg_type: background, scale: autoScale ? 'auto' : scale };
    if (needsBase) {
      recipe.baseline = {
        method: baseline.method, lam: 10 ** logLambda, max_iter: iterations,
        ...(range === 'zoom' && zoomRange ? { wavenumber_range: zoomRange } : {}),
      };
    }
    const revision = editRevision;
    const applied = await applyRecipe(id, all, recipe, resolveComparisonRow);
    if (applied && revision === editRevision && (!all || !row.keepOwn)) {
      dirty = false;
    }
  }

  onDestroy(cancelProcessing);
</script>

<section class="card process">
  <div class="card-header">
    <h2>Process</h2>
    <span>{row.result.label}</span>
    <button class="close" aria-label="Close" on:click={() => dispatch('close')}>×</button>
  </div>
  <form class="card-body" on:submit|preventDefault={apply} on:input={edit} on:change={edit}>
    <div class="pair">
      <label>Apply to
        <select bind:value={all}>
          <option value={false}>Selected row</option>
          <option value={true}>All samples</option>
        </select>
      </label>
      <label>Despike
        <select bind:value={cleaning}>
          <option value="none">None</option>
          <option value="ml" disabled={!canMask}>ML</option>
          <option value="modz" disabled={!raman}>modz</option>
        </select>
      </label>
    </div>
    {#if cleaning === 'ml' && !canMask}
      <p class="warning">Stored mask unavailable</p>
    {/if}
    {#if cleaning === 'modz'}
      <div class="triple">
        <label>Window<input type="number" required min="3" max="15" step="2" bind:value={modz.window_size} /></label>
        <label>Threshold<input type="number" required min="2" max="10" step="0.5" bind:value={modz.zscore_threshold} /></label>
        <label>Iterations<input type="number" required min="1" max="5" step="1" bind:value={modz.max_iterations} /></label>
      </div>
      <label class="check"><input type="checkbox" bind:checked={modz.sulfate_guard} /> Sulfate guard</label>
    {/if}
    <label>Level
      <select bind:value={level}>
        <option value="norm">norm</option>
        <option value="base">norm → base</option>
        <option value="bkg_base">norm → bkg → base</option>
      </select>
    </label>
    {#if needsBg}
      <div class="pair">
        <label>Background
          <select bind:value={background} required>
            <option value="" disabled>—</option>
            <option value="as">Arm-Stowed</option>
            <option value="fs">Fused Silica</option>
          </select>
        </label>
        <label class="check"><input type="checkbox" bind:checked={autoScale} /> Auto Scale</label>
      </div>
      {#if missingExposure && autoScale}
        <p class="warning">Shots per point unavailable. Choose Manual Scale.</p>
      {/if}
      {#if !autoScale}
        <label>Manual Scale<input type="number" required min="0.1" max="5" step="0.05" bind:value={scale} /></label>
      {/if}
      {#if pointWarning}
        <p class="warning">Background subtraction on single points may introduce artifacts. Consider using averaged spectra.</p>
      {/if}
    {/if}
    {#if needsBase}
      <div class="pair">
        <label>asPLS baseline
          <select bind:value={range}>
            <option value="full">Full range</option>
            <option value="zoom" disabled={!raman || !zoomRange}>Current zoom</option>
          </select>
        </label>
        <label>Iterations<input type="number" required min="1" max="50" step="1" bind:value={iterations} /></label>
      </div>
      {#if range === 'zoom' && zoomRange}
        <p>{zoomRange.map(x => +x.toFixed(3)).join('–')} cm⁻¹</p>
      {/if}
      <label>λ &nbsp; {(10 ** logLambda).toExponential(1)}
        <input aria-label="Smoothness" type="range" min="4" max="8" step="0.1" bind:value={logLambda} />
      </label>
    {/if}
    <div class="actions">
      <label class="check check-keep">
        <input type="checkbox" checked={row.keepOwn}
          on:change={e => setKeepOwn(id, e.currentTarget.checked)} /> Keep own settings
      </label>
      <button type="submit" class="btn-primary" disabled={!valid || pending}>
        {$processing?.error && !$processing.fitting ? 'Retry' : all ? 'Apply ' + targets.length : 'Apply'}
      </button>
    </div>
    <div class="status" aria-live="polite">
      {#if $processing && !$processing.fitting}
        {#if $processing.error}
          <p role="alert"><strong>Unavailable</strong> · {$processing.error}</p>
        {:else}
          <p role="status">{$processingNotice?.message ?? 'Pending'}</p>
        {/if}
        <button type="button" class="btn-secondary btn-sm" on:click={cancelProcessing}>Cancel</button>
      {/if}
    </div>
  </form>
  <Fit {row} {dirty} />
  <div class="committed card-body">
    <h3>Selected spectrum</h3>
    <div class="path">{row.result.path.join(' → ')}</div>
    {#if row.request.source.kind === 'group'}<GroupDetails info={row.result.selection} />{/if}
    <dl>
      {#if row.request.source.kind !== 'group'}<dt>Scan</dt><dd>{row.scan?.scan_name}</dd>{/if}
      <dt>Calibration</dt><dd>{row.result.provenance.calibration_version || row.result.provenance.axis_source || '—'}</dd>
      <dt>Excitation</dt><dd>{row.result.provenance.excitation_nm ?? '—'} nm</dd>
      {#if appliedModz}
        <dt>modz</dt><dd>{appliedModz.results.n_spikes} spikes</dd>
      {/if}
      {#if appliedBg}
        <dt>Background</dt><dd>{appliedBg.parameters.bg_type === 'as' ? 'Arm-Stowed' : 'Fused Silica'}
          · Scale {Number(appliedBg.parameters.scale_used).toPrecision(5)}</dd>
      {/if}
      {#if appliedBase}
        <dt>Baseline</dt><dd>asPLS · λ {Number(appliedBase.parameters.lam).toExponential(1)}
          · {appliedBase.parameters.max_iter} iterations</dd>
      {/if}
    </dl>
    {#each row.result.warnings as warning}
      {#if (!pointWarning || !warning.startsWith("Background subtraction on single points"))
        && !(row.result.fit && row.result.steps.at(-1)?.operation === 'fit'
          && fitMessages.includes(warning))}
        <p class="warning">{warning}</p>
      {/if}
    {/each}
  </div>
</section>

<style>
  @media (min-width: 1025px) {
    .process { max-height: max(660px, calc(100vh - 151px)); overflow-y: auto; scrollbar-gutter: stable; }
  }
  .card-header, .actions, .check, .status { display: flex; align-items: center; gap: 10px; }
  .card-header { min-height: 56px; }
  h2 { font-size: 1.04rem; }
  h3 { color: var(--color-text); font-size: 0.96rem; }
  .card-header span { color: #475569; font-size: 0.82rem; font-weight: 400; overflow-wrap: anywhere; }
  .close { background: none; font-size: 1.45rem; color: #475569; padding: 0 2px; margin-left: auto; }
  form { display: grid; gap: 11px; }
  .pair, .triple { display: grid; gap: 10px; grid-template-columns: repeat(2,minmax(0,1fr)); }
  .triple { grid-template-columns: repeat(3,minmax(0,1fr)); }
  label { font-size: 0.83rem; color: #475569; font-weight: 600; margin-bottom: 0; }
  select, input { display: block; width: 100%; margin-top: 5px; font-size: 0.89rem; color: var(--color-text); min-width: 0; padding: 7px; }
  input[type=range] { padding: 0; accent-color: var(--color-primary); }
  input[type=checkbox] { display: inline; margin: 0; width: 16px; height: 16px; accent-color: var(--color-primary); }
  .check { font-size: 0.86rem; font-weight: 400; }
  .pair .check { padding-top: 22px; }
  .actions, .status { justify-content: space-between; }
  .actions button { min-width: 94px; }
  .status:empty { display: none; }
  .warning, [role=alert] { font-size: 0.85rem; color: #92400e; line-height: 1.5; }
  .warning { background: #fffbeb; padding: 8px; border-radius: 6px; }
  [role=alert] { color: #b91c1c; }
  .committed { border-top: 1px solid var(--color-border); display: grid; gap: 10px; font-size: 0.84rem; color: #475569; }
  .path { font-family: var(--font-mono); color: #1d4ed8; }
  dl { display: grid; grid-template-columns: 84px 1fr; gap: 8px; }
  dd { color: var(--color-text); overflow-wrap: anywhere; }
</style>
