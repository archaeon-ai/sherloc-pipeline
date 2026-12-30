<script lang="ts">
  import { createEventDispatcher, onDestroy, onMount } from 'svelte';
  import { ApiError, comparisonRelease } from '../../lib/api';
  import { readComparisonFile } from '../../lib/compareArchive';
  import { parseComparison, type SavedComparison } from '../../lib/compareDocument';
  import { needsConfirmation, reviewComparison, reviewedState, type RowReview } from '../../lib/compareReopen';
  import { clearComparison, comparison, replaceComparison } from '../../lib/compareStore';
  import { appConfig, healthStatus, processingNotice, sessionGeneration } from '../../lib/stores';
  import Dialog from './Dialog.svelte';

  const dispatch = createEventDispatcher<{ close: void }>();
  const generation = sessionGeneration;
  const revision = $comparison.revision;
  const choices = new Map<string,string>();
  let controller: AbortController;
  let input: HTMLInputElement;
  let saved: SavedComparison | undefined;
  let reviews: RowReview[] = [];
  let pending = false;
  let error = '';
  let reset = false;
  let confirmed = false;
  let needsReset = false;

  $: version = reviews.find(r => r.row)?.row?.result.provenance.application?.version ?? $healthStatus?.pipeline_version;
  $: changed = reviews.some(needsConfirmation);
  $: ready = saved && reviews.length === saved.rows.length && reviews.every(r => r.row);
  $: blocked = !ready || pending || !!error || (changed && !confirmed);

  onMount(() => input?.focus());
  onDestroy(() => controller?.abort());

  function active(signal: AbortSignal) {
    // A review that finds a held reference withdrawn empties the comparison and goes on.
    return !signal.aborted && sessionGeneration === generation
      && ($comparison.revision === revision || !!$comparison.referenceUnavailable);
  }

  function start() {
    controller?.abort();
    controller = new AbortController();
    pending = true;
    error = '';
    needsReset = false;
    return controller.signal;
  }

  async function read(file: File | undefined) {
    const signal = start();
    choices.clear();
    saved = undefined;
    reviews = [];
    reset = confirmed = false;
    if (!file) { pending = false; return; }
    try {
      const data = await readComparisonFile(file,signal);
      if (!active(signal)) return;
      saved = parseComparison(data);
    } catch (e) {
      if (!active(signal)) return;
      pending = false;
      error = e instanceof Error && !(e instanceof SyntaxError || e instanceof TypeError || e instanceof RangeError)
        ? e.message : 'Invalid comparison file.';
      return;
    }
    await review(false);
  }

  async function review(open: boolean) {
    if (!saved || (open && blocked)) return;
    const signal = start();
    if (!open) confirmed = false;
    try {
      const checked = await reviewComparison(saved, choices, signal, open ? reviews : undefined);
      if (!active(signal)) return;
      // The release or access can change while the other spectra of the file are read.
      const release = comparisonRelease($appConfig);
      reviews = checked.map((r): RowReview => r.row?.result.reference && r.row.result.reference.release_id !== release
        ? { saved:r.saved, status:'No longer available' } : r);
      if (!open || reviews.some(r => !r.row) || (checked.some(needsConfirmation) && !confirmed)) return;
      const currentVersion = checked[0].row?.result.provenance.application?.version ?? $healthStatus?.pipeline_version;
      if (currentVersion !== version) {
        confirmed = false;
        return;
      }
      const next = reviewedState(saved,checked,currentVersion ?? undefined,reset);
      replaceComparison(next);
      dispatch('close');
    } catch (e) {
      if (!active(signal)) return;
      if (e instanceof ApiError && [401,403].includes(e.status)) {
        clearComparison();
        dispatch('close');
        return;
      }
      error = e instanceof Error ? e.message : 'Invalid comparison file.';
      needsReset = open && !reset;
    } finally {
      if (active(signal)) pending = false;
    }
  }

  function choose(key: string, value: string) {
    if (!value) return;
    choices.set(key,value);
    void review(false);
  }
</script>

<Dialog title="Open a comparison file" on:cancel={() => dispatch('close')}>
  <section>
    <label class="input">metadata.json or comparison.zip
      <input type="file" accept=".json,.zip,application/json,application/zip" bind:this={input}
        on:change={e => read(e.currentTarget.files?.[0])} />
    </label>
    <p>The file stays in this browser. Spectra are read again using your current access.</p>
    {#if $comparison.rows.length}<p>Opening replaces the current comparison.</p>{/if}
    <div aria-live="polite">
      {#if pending}<p>{$processingNotice?.message ?? 'Pending'}</p>{/if}
      {#if error}
        <p role="alert">{error}</p>
        {#if needsReset}
          <button class="btn-secondary btn-sm" on:click={() => { reset = true; error = ''; needsReset = false; }}>Reset axes</button>
        {/if}
      {/if}
      {#if saved && version && version !== saved.pipeline}
        <p class="notice"><strong>Pipeline version changed</strong> &nbsp;{saved.pipeline} → {version}</p>
      {/if}
    </div>
    {#if reviews.length}
      <ol aria-live="polite">
        {#each reviews as item,i (item.saved.id)}
          {@const opened = item.row?.opened}
          {@const collision = item.ambiguous}
          <li>
            <span>{i+1}</span>
            <div>
              <strong>{item.saved.label}</strong>
              {#if item.row}
                {#if item.row.result.reference}
                  {@const ref = item.row.result.reference}
                  <p>{ref.instrument || 'Unstated'} · {ref.file_id}:{ref.trace_index}</p>
                {:else}
                  {#each item.row.memberScans ?? (item.row.scan ? [item.row.scan] : []) as scan}
                    <p>Sol {scan.sol_number} · {scan.scan_name}</p>
                  {/each}
                {/if}
                <p>{item.row.result.path.join(' → ')}</p>
                {#if item.row.result.selection.membership_incomplete}
                  <p class="notice">Check membership</p>
                {/if}
              {/if}
              {#if collision}
                <label>Sol {collision.identity.sol} · {collision.identity.scan_name}
                  <select aria-label={'Choose a scan for '+item.saved.label} disabled={pending}
                    on:change={e => choose(collision.key,e.currentTarget.value)}>
                    <option value="">Choose a scan</option>
                    {#each collision.matches as choice}
                      <option value={choice.id}>{choice.target} · {choice.scan_type ?? '—'} · {choice.id}</option>
                    {/each}
                  </select>
                </label>
              {/if}
              {#if item.message}<p>{item.message}</p>{/if}
            </div>
            <div class="disposition">
              <span>Source · <strong class:unchanged={item.status === 'Unchanged'}>{item.status}</strong></span>
              {#if opened?.resultChanged}<strong>Result changed</strong>{/if}
              {#if item.saved.fitted}<span>Fit not restored</span>{/if}
            </div>
          </li>
        {/each}
      </ol>
      {#if ready && changed}
        <label class="confirm"><input type="checkbox" bind:checked={confirmed} disabled={pending} />
          Use the reviewed sources and results
        </label>
      {/if}
    {/if}
  </section>
  <svelte:fragment slot="footer">
    {#if reviews.some(r => !r.row && !r.ambiguous)}
      <button disabled={pending} class="btn-secondary" on:click={() => review(false)}>Retry</button>
    {/if}
    <button class="btn-secondary" on:click={() => dispatch('close')}>Cancel</button>
    <button class="btn-primary" disabled={blocked} on:click={() => review(true)}>Open</button>
  </svelte:fragment>
</Dialog>

<style>
  section { padding: 24px; max-width: 820px; margin: auto; color: #475569; font-size: 0.9rem; overflow-wrap: anywhere; }
  p { margin-top: 6px; }
  label { display: block; color: var(--color-text); margin: 10px 0; }
  .input { margin: 0 0 16px; }
  input[type=file], select { display: block; width: 100%; padding: 10px; margin-top: 8px; font-size: 0.88rem; }
  input[type=file]::file-selector-button { background: #eff6ff; border-radius: 5px; color: #1d4ed8; border: 0; padding: 7px 12px; margin-right: 14px; cursor: pointer; }
  ol { list-style: none; margin-top: 16px; border: 1px solid var(--color-border); border-radius: 8px; }
  li { display: grid; gap: 14px; grid-template-columns: auto minmax(0,1fr) auto; padding: 14px; }
  li + li { border-top: 1px solid var(--color-border); }
  li p { font-size: 0.83rem; margin-top: 3px; }
  strong { color: var(--color-text); }
  .disposition { display: flex; flex-direction: column; align-items: flex-end; gap: 3px; font-size: 0.85rem; }
  .disposition strong { color: #92400e; }
  .disposition .unchanged { color: #166534; }
  .notice { color: #92400e; background:#fffbeb; border-radius: 5px; padding: 10px; margin-top: 12px; }
  .confirm { display: flex; gap: 10px; align-items: center; margin: 16px 0 0; }
  .confirm input { width: 16px; height: 16px; accent-color: var(--color-primary); }
  [role=alert] { color: var(--color-error); }
  @media (max-width: 570px) {
    section { padding: 14px; }
    li { grid-template-columns: auto minmax(0,1fr); gap: 6px 12px; }
    .disposition { grid-column: 2; align-items: flex-start; }
  }
</style>
