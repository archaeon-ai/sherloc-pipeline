<script lang="ts">
  import { createEventDispatcher, onMount } from 'svelte';
  import { ApiError, downloadComparison, proofComparison } from '../../lib/api';
  import { clearComparison, comparison, exportRequest, setPage } from '../../lib/compareStore';
  import type { PageOptions, Proof } from '../../lib/compareTypes';
  import { processingNotice, sessionGeneration } from '../../lib/stores';
  import Artwork from './Artwork.svelte';
  import Dialog from './Dialog.svelte';

  const dispatch = createEventDispatcher<{ close: void }>();
  const generation = sessionGeneration;
  const first = exportRequest($comparison);
  const defaults = $comparison.rows[0]?.result.defaults?.figure;
  let page: PageOptions = $comparison.page ?? { preset:'one_column' };
  let body = first;
  let controller = new AbortController();
  let timer: ReturnType<typeof setTimeout>;
  let proof: Proof | null = null;
  let error = '';
  let busy = false;
  let saving = false;
  let gray = false;
  $: invalid = (page.width_mm != null && !(page.width_mm >= 25 && page.width_mm <= 360))
    || (page.height_mm != null && !(page.height_mm >= 25 && page.height_mm <= 360))
    || (page.text_pt != null && !(page.text_pt >= 5 && page.text_pt <= 18));

  onMount(() => {
    void review();
    return () => { clearTimeout(timer); controller.abort(); };
  });

  function current(signal: AbortSignal) {
    return !signal.aborted && sessionGeneration === generation && first.revision === $comparison.revision;
  }

  function failure(cause: unknown) {
    if (cause instanceof ApiError && [401, 403].includes(cause.status)) {
      clearComparison();
      dispatch('close');
      return;
    }
    error = cause instanceof ApiError && cause.detail ? cause.detail : 'Figure unavailable';
  }

  function changePage(next: PageOptions) {
    if (saving) return;
    page = next;
    clearTimeout(timer);
    controller.abort();
    controller = new AbortController();
    proof = null;
    error = '';
    busy = true;
    body = { ...first, display:{ ...first.display, options:{ ...first.display.options, page } } };
    timer = setTimeout(() => review(),250);
  }

  async function review() {
    const { signal } = controller;
    if (invalid || !current(signal)) { busy = false; return; }
    busy = true;
    error = '';
    try {
      const response = await proofComparison(body, signal);
      if (current(signal) && response.revision === body.revision) proof = response;
    } catch (e) {
      if (current(signal)) failure(e);
    } finally {
      if (current(signal)) busy = false;
    }
  }

  async function download() {
    const { signal } = controller;
    if (busy || !proof || !current(signal)) return;
    saving = busy = true;
    try {
      const blob = await downloadComparison(body, proof.proof_digest, signal);
      if (!current(signal)) return;
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = 'comparison.zip';
      try {
        link.click();
      } finally {
        setTimeout(() => URL.revokeObjectURL(link.href), 0);
      }
      if (body.display.options.page) setPage(page);
      dispatch('close');
    } catch (e) {
      if (current(signal)) {
        if (e instanceof ApiError && e.status === 409) proof = null;
        failure(e);
      }
    } finally {
      if (current(signal)) saving = busy = false;
    }
  }
</script>

<Dialog title="Export" on:cancel={() => dispatch('close')}>
  <div class="content">
    <section>
      {#if defaults}
        <Artwork {defaults} {page} disabled={saving} on:change={e => changePage(e.detail)} />
      {:else}
        <h3>Figure</h3>
      {/if}
      {#if proof}
        {@const actual = proof.display.page}
        <p>{[actual.font, ...Object.keys(actual.fallback_fonts)].join(', ')} · {actual.text_pt} pt · RGB</p>
        <p>Axes {actual.axes_width_pt} pt &nbsp; · &nbsp; Traces {Array.from(new Set(proof.display.rows.map(r => r.width_pt))).join(', ')} pt</p>
        <h3>Download</h3>
        <ul><li>figure.svg</li><li>spectra.csv</li><li>metadata.json</li></ul>
        <h3>Account</h3>
        <p>metadata.json &nbsp; · &nbsp; {proof.account.provider} / {proof.account.subject} / {proof.account.tier}</p>
        {#each proof.warnings as warning}<p class="warning">{warning}</p>{/each}
      {/if}
      <div aria-live="polite">
        {#if invalid}<p role="alert">Width and height 25–360 mm · Text 5–18 pt</p>
        {:else if busy}<p>{$processingNotice?.message ?? 'Pending'}</p>{/if}
        {#if error}
          <p role="alert">{error}</p>
          {#if !proof}<button class="btn-secondary" on:click={review}>Retry</button>{/if}
        {/if}
      </div>
    </section>
    <aside>
      <div class="tools">
        <h3>Preview</h3>
        <label><input type="checkbox" bind:checked={gray} />Grayscale preview</label>
        {#if proof}<span>{Number(proof.display.page.width_mm.toFixed(2))} × {Number(proof.display.page.height_mm.toFixed(2))} mm</span>{/if}
      </div>
      <svg width="0" height="0" aria-hidden="true">
        <defs>
          <filter id="comparison-luminance" color-interpolation-filters="linearRGB">
            <feColorMatrix type="matrix" values="0.2126 0.7152 0.0722 0 0  0.2126 0.7152 0.0722 0 0  0.2126 0.7152 0.0722 0 0  0 0 0 1 0" />
          </filter>
        </defs>
      </svg>
      {#if proof}
        {@const ratio = proof.display.page.width_mm / proof.display.page.height_mm}
        <img alt="Figure proof" class:gray style:max-width={'min(100%, calc((92vh - 220px) * ' + ratio + '))'}
          src={'data:image/svg+xml;base64,' + proof.preview_svg} />
      {/if}
    </aside>
  </div>
  <svelte:fragment slot="footer">
    <button class="btn-secondary" on:click={() => dispatch('close')}>Cancel</button>
    <button class="btn-primary" disabled={busy || !proof || invalid} on:click={download}>Download</button>
  </svelte:fragment>
</Dialog>

<style>
  .content { display: grid; grid-template-columns: minmax(308px,35%) minmax(0,1fr); min-height: 52vh; }
  section { padding: 22px; overflow-wrap: anywhere; }
  h3 { margin: 20px 0 8px; font-size: 0.99rem; }
  h3:first-child { margin: 0; }
  p { color: #475569; margin-bottom: 8px; font-size: 0.86rem; }
  ul { list-style: none; font: 0.86rem/1.8 var(--font-mono); }
  .warning { color: #92400e; background: #fffbeb; padding: 6px 8px; border-radius: 5px; }
  [role=alert] { color: var(--color-error); }
  aside { background: var(--color-background); padding: 22px; display: flex; flex-direction: column; align-items: center; }
  .tools, .tools label { display: flex; align-items: center; gap: 10px; }
  .tools { width: 100%; flex-wrap: wrap; font-size: 0.84rem; color: #475569; margin-bottom: 15px; }
  .tools h3 { margin-right: auto; color: var(--color-text); }
  .tools label { margin: 0; font-size: inherit; gap: 5px; }
  .tools input { width: 16px; height: 16px; accent-color: var(--color-primary); }
  img { box-shadow: var(--shadow-md); width: min(100%,640px); margin-block: auto; }
  .gray { filter: url(#comparison-luminance); }
  @media (max-width: 1024px) {
    .content { display: flex; flex-direction: column-reverse; }
    aside, section { padding: 16px; }
  }
</style>
