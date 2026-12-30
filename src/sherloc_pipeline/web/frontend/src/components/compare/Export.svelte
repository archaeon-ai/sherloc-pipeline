<script lang="ts">
  import { createEventDispatcher, onMount } from 'svelte';
  import { ApiError, downloadComparison, proofComparison } from '../../lib/api';
  import { clearComparison, comparison, discardUnavailableReference, exportRequest, setExportOptions } from '../../lib/compareStore';
  import type { FigureOutput, PageOptions, Proof } from '../../lib/compareTypes';
  import { processingNotice, sessionGeneration } from '../../lib/stores';
  import { conciseWarnings, sourceCredits } from '../../lib/compareReferences';
  import { formatValue } from '../../lib/compareDisplay';
  import Formats from './Formats.svelte';
  import Artwork from './Artwork.svelte';
  import Dialog from './Dialog.svelte';

  const dispatch = createEventDispatcher<{ close: void }>();
  const generation = sessionGeneration;
  const first = exportRequest($comparison);
  const defaults = $comparison.rows[0]?.result.defaults?.figure;
  let page: PageOptions = $comparison.page ?? { preset:'one_column' };
  const rows = $comparison.rows;
  const fitCount = rows.filter(row => row.result.fit_y).length;
  const scans = new Set(rows.flatMap(row => row.memberScans?.map(s => s.id) ?? (row.scan ? [row.scan.id] : [])));
  const references = rows.flatMap(r => r.result.reference ? [r.result.reference] : []);
  const credits = sourceCredits(references);
  let outputs = first.outputs;
  let body = first;
  let controller = new AbortController();
  let timer: ReturnType<typeof setTimeout>;
  let proof: Proof | null = null;
  let error = '';
  let busy = false;
  let saving = false;
  let gray = false;
  $: badOutputs = outputs.length === 0 || outputs.some(o => (o.format === 'png' || o.format === 'tiff')
      && !(Number.isInteger(o.dpi) && o.dpi >= 72 && o.dpi <= 1200));
  $: invalid = badOutputs || (page.width_mm != null && !(page.width_mm >= 25 && page.width_mm <= 360))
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
    if (cause instanceof ApiError && cause.status === 404 && references.length) {
      discardUnavailableReference();
      dispatch('close');
      return;
    }
    if (cause instanceof ApiError && [401, 403].includes(cause.status)) {
      clearComparison();
      dispatch('close');
      return;
    }
    error = cause instanceof ApiError && cause.detail ? cause.detail : 'Figure unavailable';
  }

  function change(next: PageOptions, choices: FigureOutput[]) {
    if (saving) return;
    page = next;
    outputs = choices;
    clearTimeout(timer);
    controller.abort();
    controller = new AbortController();
    proof = null;
    error = '';
    busy = true;
    body = { ...first, outputs, display:{ ...first.display, options:{ ...first.display.options, page } } };
    timer = setTimeout(() => review(),250);
  }

  async function review() {
    const { signal } = controller;
    if (invalid || !current(signal)) { busy = false; return; }
    busy = true;
    error = '';
    try {
      const response = await proofComparison(body, signal);
      if (!current(signal)) return;
      if (response.revision !== body.revision || (response.outputs && (
        response.outputs.length !== body.outputs.length || response.outputs.some((out,i) =>
          out.format !== body.outputs[i].format || (out.dpi ?? null) !== (body.outputs[i].dpi ?? null))
      ))) {
        error = 'Figure settings changed. Review the proof again.';
        return;
      }
      proof = response;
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
      setExportOptions(page,outputs);
      dispatch('close');
    } catch (e) {
      if (current(signal)) {
        if (e instanceof ApiError && [404,409].includes(e.status)) proof = null;
        failure(e);
      }
    } finally {
      if (current(signal)) saving = busy = false;
    }
  }
</script>

<Dialog title="Export" on:cancel={() => dispatch('close')}>
  <svelte:fragment slot="heading">
    {#if rows.some(r => r.result.synthetic)}<span class="badge">Synthetic sample</span>{/if}
  </svelte:fragment>
  <div class="content">
    <section>
      {#if defaults}
        <Artwork {defaults} {page} disabled={saving} on:change={e => change(e.detail,outputs)} />
      {:else}
        <h3>Figure</h3>
      {/if}
      <div class="metrics">
      {#if proof}
        {@const actual = proof.display.page}
        <p>{[actual.font, ...Object.keys(actual.fallback_fonts)].join(', ')} · {actual.text_pt} pt · RGB</p>
        <p>Axes {actual.axes_width_pt} pt &nbsp; · &nbsp; Traces {Array.from(new Set(proof.display.rows.map(r => r.width_pt))).join(', ')} pt</p>
      {/if}
      </div>
      <Formats {outputs} files={proof?.outputs ?? []} disabled={saving} on:change={e => change(page,e.detail)} />
      {#if proof}
        <h3>Included data</h3>
        <p class="data">spectra.csv &nbsp; metadata.json</p>
        <p>{rows.length} {rows.length === 1 ? 'spectrum' : 'spectra'}
          {#if fitCount} · {fitCount} {fitCount === 1 ? 'fit' : 'fits'}{/if}
          {#if scans.size} · {scans.size} {scans.size === 1 ? 'source scan' : 'source scans'}{/if}
          {#if references.length} · {references.length} {references.length === 1 ? 'reference' : 'references'}{/if}</p>
        <h3>Account</h3>
        <p>metadata.json &nbsp; · &nbsp; {proof.account.provider} / {proof.account.subject} / {proof.account.tier}</p>
        {#each credits as credit}
          {@const item = credit.source}
          <div class="credit">
            {#each credit.labels as label}<strong>{label}</strong>{/each}
            <p>{item.citation_text || item.citation_doi}</p>
            {#if item.citation_text && item.citation_doi && !item.citation_text.includes(item.citation_doi)}
              <p>{item.citation_doi}</p>
            {/if}
            <p>{item.license_identifier || item.license_text} · {item.license_source}</p>
          </div>
        {/each}
        {#if proof.warnings.length}<p class="warning">{conciseWarnings(proof.warnings).join(' ')}</p>{/if}
      {/if}
      <div aria-live="polite">
        {#if badOutputs}
          <p role="alert">{outputs.length ? 'Raster dpi · 72–1200' : 'Choose at least one format.'}</p>
        {:else if invalid}<p role="alert">Width and height 25–360 mm · Text 5–18 pt</p>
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
        <img alt="Figure proof" class:gray style:max-width={'min(100%, calc((92vh - 280px) * ' + ratio + '))'}
          src={proof.preview_png ? 'data:image/png;base64,' + proof.preview_png : 'data:image/svg+xml;base64,' + proof.preview_svg} />
        <div class="summary">
          {#if proof.display.axes}
            {@const axes = proof.display.axes}
            <span>{axes.x.limits.map(x => formatValue(x,7)).join('–')} {axes.x.unit === 'nm' ? 'nm' : 'cm⁻¹'}</span>
            <span>{axes.y.limits.map(y => formatValue(y,7)).join('–')} {axes.y.unit}</span>
          {/if}
          {#if proof.display.peak_match}
            <span>Peak match · {proof.display.peak_match.interval.map(v => formatValue(v,7)).join('–')}</span>
          {/if}
          <span>{proof.display.mode === 'overlay' ? 'Overlay' : 'Vertical offsets'}</span>
        </div>
        <ol aria-label="Spectra">
          {#each proof.display.rows as row,i}
            <li>{i+1} &nbsp;{row.label}
              {#if row.scale != null && row.scale !== 1} · Display ×{formatValue(row.scale,7)}{/if}
            </li>
          {/each}
        </ol>
      {/if}
    </aside>
  </div>
  <svelte:fragment slot="footer">
    <span class="note">The ZIP includes the selected figures, spectra and metadata.</span>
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
  .metrics { min-height: 44px; }
  .data { font: 0.84rem/1.6 var(--font-mono); }
  .badge { margin-right: auto; background: #f1f5f9; color: #475569; }
  .note { margin-right: auto; font-size: 0.84rem; color: #475569; }
  .summary, ol { color: #475569; display: flex; gap: 4px 16px; flex-wrap: wrap; justify-content: center; font-size: 0.81rem; margin-top: 12px; }
  ol { list-style: none; margin-top: 6px; overflow-wrap: anywhere; }
  .credit { border: 1px solid #bfdbfe; background: #f5f9ff; padding: 10px; border-radius: 6px; font-size: 0.84rem; margin: 10px 0; }
  .credit strong { display: block; }
  .credit p { margin: 6px 0 0; font-size: 0.8rem; }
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
  @media (min-width: 1025px) {
    aside { position: sticky; top: 0; align-self: start; min-height: min(64vh,660px); max-height: calc(92vh - 132px); overflow: auto; }
  }
  @media (max-width: 1024px) {
    .content { display: flex; flex-direction: column-reverse; }
    aside, section { padding: 16px; }
    .note { font-size: 0.79rem; }
  }
</style>
