<script lang="ts">
  import { createEventDispatcher, onMount } from 'svelte';
  import { ApiError, downloadComparison, proofComparison } from '../../lib/api';
  import { clearComparison, comparison, exportRequest } from '../../lib/compareStore';
  import type { Proof } from '../../lib/compareTypes';
  import { processingNotice, sessionGeneration } from '../../lib/stores';
  import Dialog from './Dialog.svelte';

  const dispatch = createEventDispatcher<{ close: void }>();
  const generation = sessionGeneration;
  const body = exportRequest($comparison);
  const controller = new AbortController();
  const signal = controller.signal;
  let proof: Proof | null = null;
  let error = '';
  let busy = false;

  onMount(() => {
    void review();
    return () => controller.abort();
  });

  function current() {
    return !signal.aborted && sessionGeneration === generation && body.revision === $comparison.revision;
  }

  function failure(cause: unknown) {
    if (cause instanceof ApiError && [401, 403].includes(cause.status)) {
      clearComparison();
      dispatch('close');
      return;
    }
    proof = null;
    error = cause instanceof ApiError && cause.detail ? cause.detail : 'Figure unavailable';
  }

  async function review() {
    busy = true;
    error = '';
    try {
      const response = await proofComparison(body, signal);
      if (current() && response.revision === body.revision) proof = response;
    } catch (e) {
      if (current()) failure(e);
    } finally {
      if (current()) busy = false;
    }
  }

  async function download() {
    if (busy || !proof || !current()) return;
    busy = true;
    try {
      const blob = await downloadComparison(body, proof.proof_digest, signal);
      if (!current()) return;
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = 'comparison.zip';
      try {
        link.click();
      } finally {
        setTimeout(() => URL.revokeObjectURL(link.href), 0);
      }
      dispatch('close');
    } catch (e) {
      if (current()) failure(e);
    } finally {
      if (current()) busy = false;
    }
  }
</script>

<Dialog title="Export" on:cancel={() => dispatch('close')}>
  <div class="content">
    <section>
      <h3>Figure</h3>
      {#if proof}
        {@const page = proof.display.page}
        <p>{Number(page.width_mm.toFixed(2))} × {Number(page.height_mm.toFixed(2))} mm &nbsp; · &nbsp; {page.text_pt} pt
          {[page.font, ...Object.keys(page.fallback_fonts)].join(', ')}</p>
        <p>Axes {page.axes_width_pt} pt &nbsp; · &nbsp; Traces {proof.display.rows[0].width_pt} pt</p>
        <h3>Download</h3>
        <ul><li>figure.svg</li><li>spectra.csv</li><li>metadata.json</li></ul>
        <h3>Account</h3>
        <p>metadata.json &nbsp; · &nbsp; {proof.account.provider} / {proof.account.subject} / {proof.account.tier}</p>
        {#each proof.warnings as warning}<p>{warning}</p>{/each}
      {/if}
      <div aria-live="polite">
        {#if busy}<p>{$processingNotice?.message ?? 'Pending'}</p>{/if}
        {#if error}<p role="alert">{error}</p><button class="btn-secondary" on:click={review}>Retry</button>{/if}
      </div>
    </section>
    <aside>
      {#if proof}
        {@const ratio = proof.display.page.width_mm / proof.display.page.height_mm}
        <img alt="Figure proof" style:max-width={'min(100%, calc((92vh - 180px) * ' + ratio + '))'} src={'data:image/svg+xml;base64,' + proof.preview_svg} />
      {/if}
    </aside>
  </div>
  <svelte:fragment slot="footer">
    <button class="btn-secondary" on:click={() => dispatch('close')}>Cancel</button>
    <button class="btn-primary" disabled={busy || !proof} on:click={download}>Download</button>
  </svelte:fragment>
</Dialog>

<style>
  .content { display: grid; grid-template-columns: 35% 65%; min-height: 52vh; }
  section { padding: 24px; overflow-wrap: anywhere; }
  h3 { margin: 20px 0 8px; font-size: 1rem; }
  h3:first-child { margin-top: 0; }
  p { color: #475569; margin-bottom: 8px; font-size: 0.9rem; }
  ul { list-style: none; font: 0.9rem/1.9 var(--font-mono); }
  [role=alert] { color: var(--color-error); }
  aside { background: var(--color-background); padding: 22px; display: grid; place-items: center; }
  img { box-shadow: var(--shadow-md); width: min(100%, 640px); }
  @media (max-width: 1024px) { .content { display: block; } }
</style>
