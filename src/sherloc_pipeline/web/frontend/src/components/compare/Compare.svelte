<script lang="ts">
  import { tick, onDestroy } from 'svelte';
  import { appConfig, currentHash } from '../../lib/stores';
  import { ApiError, comparisonRelease, resolveComparisonRow } from '../../lib/api';
  import {
    canUndo, comparison, clearComparison, checkReferenceRelease, hasBounds, matchPeaks, moveRow, processing, removeRow, resetScale,
    setDisplayMode, setKeepOwn, setOffset, undoComparison, zoom,
  } from '../../lib/compareStore';
  import type { Bounds, FormatDraft, Match } from '../../lib/compareTypes';
  import { styleOf, unitLabel } from '../../lib/compareFormat';
  import OpenFile from './OpenFile.svelte';
  import Format from './Format.svelte';
  import MatchPeak from './MatchPeak.svelte';
  import { formatValue, stack } from '../../lib/compareDisplay';
  import AverageSummary from './AverageSummary.svelte';
  import { referenceKey } from '../../lib/compareReferences';
  import ReferenceSettings from './ReferenceSettings.svelte';
  import GroupDetails from './GroupDetails.svelte';
  import { memberText } from '../../lib/compareGroups';
  import FitValues from './FitValues.svelte';
  import Process from './Process.svelte';
  import Picker from './Picker.svelte';
  import Export from './Export.svelte';
  import StackPlot from './StackPlot.svelte';

  let panel: 'picker' | 'edit' | 'export' | 'process' | 'match' | 'format' | 'file' | null = $comparison.rows.length ? null : 'picker';
  let launch = '';
  let launchRevision = 0;

  function consume(hash: string) {
    launch = hash;
    launchRevision++;
    panel = 'picker';
    window.history.replaceState(null, '', '#/compare');
    currentHash.set('#/compare');
  }

  $: if ($currentHash.startsWith('#/compare?')) consume($currentHash);

  let add: HTMLButtonElement;
  let exportButton: HTMLButtonElement;
  let processButton: HTMLButtonElement;
  let fileButton: HTMLButtonElement;
  let matchButton: HTMLButtonElement;
  let formatButton: HTMLButtonElement;
  let anchor = '';
  let interval: Bounds | undefined;
  let formatDraft: FormatDraft | undefined;
  $: formatting = panel === 'format';
  let badOffset = '';
  $: matching = panel === 'match';
  $: mode = $comparison.mode;
  $: scaled = !!$comparison.match || $comparison.rows.some(r => r.displayScale != null);
  $: rows = $comparison.rows;
  onDestroy(appConfig.subscribe(config => {
    if (!checkReferenceRelease(comparisonRelease(config))) {
      panel = null;
      formatDraft = undefined;
    }
  }));
  $: wavelength = rows[0]?.request.recipe.region === 'R123';
  $: selected = rows.find(row => row.request.row_id === $comparison.activeId);

  $: placement = stack(rows, $comparison.xRange, mode, $comparison.match, $comparison.options);
  $: formatPreview = formatting && formatDraft
    ? stack(formatDraft.rows, undefined, mode, $comparison.match, formatDraft.options) : undefined;
  $: previewStyle = formatPreview?.valid && !formatPreview.hidden && !formatPreview.absent.length;
  $: plotted = previewStyle && formatDraft ? formatDraft.rows : rows;
  $: draft = matching && interval ? stack(rows, $comparison.xRange, mode, { anchor_id: anchor, interval }, $comparison.options) : undefined;
  $: geometry = previewStyle && formatPreview ? formatPreview
    : draft?.valid ? draft : matching ? { ...placement, match: undefined } : placement;
  $: total = placement.offsets[rows.findIndex(r => r === selected)] ?? 0;

  function moveWithKey(e: KeyboardEvent, id: string) {
    if (!e.altKey || restoring || (e.key !== 'ArrowDown' && e.key !== 'ArrowUp')) return;
    e.preventDefault();
    select(id);
    moveRow(id,e.key === 'ArrowUp' ? -1 : 1);
    void reveal(id);
  }

  function escapePanel(event: KeyboardEvent) {
    if (event.key === 'Escape' && (panel === 'match' || panel === 'format')) void close();
  }

  function startMatch() {
    if (matching) { void close(); return; }
    anchor = $comparison.match?.anchor_id ?? $comparison.activeId;
    interval = $comparison.match?.interval;
    panel = 'match';
  }

  function applyMatch(match: Match) {
    if (matchPeaks(match)) void close();
  }

  function changeRange(bounds: Bounds | undefined) {
    if (matching) interval = bounds;
    else zoom(bounds);
  }

  function adjust(id: string, input: HTMLInputElement) {
    badOffset = setOffset(id,input.valueAsNumber) ? '' : id;
    if (badOffset) input.value = String(selected?.adjustment ?? 0);
  }

  let restoring = false;
  let restored = 0;
  let undoError = '';
  let restoration: AbortController | undefined;
  let list: HTMLDivElement;
  onDestroy(() => restoration?.abort());

  async function undo() {
    if (restoring) return;
    undoError = '';
    restoration = new AbortController();
    restoring = true;
    try {
      await undoComparison(restoration.signal, resolveComparisonRow);
      restored++;
    } catch (e) {
      if (e instanceof ApiError && [401,403].includes(e.status)) clearComparison();
      else undoError = e instanceof Error ? e.message : 'Spectrum unavailable';
    } finally {
      restoring = false;
    }
  }

  async function reveal(activeId: string) {
    await tick();
    const active = [...(list?.querySelectorAll<HTMLElement>('[data-row]') ?? [])]
      .find(node => node.dataset.row === activeId);
    active?.scrollIntoView?.({ block: 'nearest' });
  }

  $: if (selected && !panel) void reveal(selected.request.row_id);

  function select(id: string) {
    if (formatting || $processing) return;
    if (panel === 'process' && rows.find(r => r.request.row_id === id)?.result.reference) panel = null;
    if (matching) anchor = id;
    else $comparison = { ...$comparison, activeId: id };
  }

  async function close() {
    const closing = panel;
    panel = closing === 'file' && !$comparison.rows.length ? 'picker' : null;
    formatDraft = undefined;
    launch = '';
    await tick();
    const opener = closing === 'file' ? fileButton : closing === 'match' ? matchButton : closing === 'format' ? formatButton : closing === 'edit' ? processButton : closing === 'picker' ? add : closing === 'process' ? processButton : exportButton;
    opener?.focus();
  }

</script>

<svelte:window on:keydown={escapePanel} />

<div class="page-container">
  <header>
    <h1 class="page-title">Compare</h1>
    <span aria-live="polite">{wavelength ? 'Fluorescence' : 'Raman'} &nbsp; / &nbsp; {rows.length} {rows.length === 1 ? 'spectrum' : 'spectra'}</span>
    {#if rows.some(r => r.result.synthetic)}<span class="badge">{new Set(rows.filter(r => r.result.synthetic).map(r => r.scan?.target ?? r.result.reference?.sample_name)).size > 1 ? 'Synthetic samples' : 'Synthetic sample'}</span>
    {:else if rows.length && rows.every(r => r.result.reference)}<span class="badge">Laboratory references</span>{/if}
    {#if panel !== 'picker'}
      <button class="file" bind:this={fileButton} disabled={restoring || !!$processing || matching || formatting}
        on:click={() => panel = 'file'}>Open a comparison file</button>
    {/if}
    <button class="undo" disabled={!$canUndo || restoring || matching || panel === 'format'} on:click={undo}>↶ &nbsp; Undo</button>
    <button class="btn-secondary format-link" bind:this={formatButton}
      disabled={!rows.length || restoring || !!$processing || matching || formatting} on:click={() => panel = 'format'}>Format</button>
    <button class="btn-primary export" bind:this={exportButton}
      disabled={!rows.length || restoring || !!$processing || matching || panel === 'format' || !placement.valid || placement.hidden || !!placement.absent.length}
      on:click={() => panel = 'export'}>Export</button>
  </header>
  {#if $comparison.referenceUnavailable}<p role="alert">Reference trace unavailable.</p>{/if}
  {#if $comparison.pipelineChange}
    <p role="status">Pipeline version changed · {$comparison.pipelineChange.previous} → {$comparison.pipelineChange.current}</p>
  {/if}
  {#if $comparison.matchCleared}<p role="status">Peak match cleared.</p>{/if}
  {#if undoError}<p role="alert">{undoError}</p>{/if}
  <div class="workspace">
    <div class="sidebar">
      {#if matching && selected}
        <MatchPeak {rows} bind:anchor bind:interval geometry={draft ?? placement} on:apply={e => applyMatch(e.detail)} on:close={close} />
      {:else if panel === 'format' && selected}
        {#key selected.request.row_id}<Format row={selected} bind:draft={formatDraft} on:close={close} />{/key}
      {:else if panel === 'process' && selected && !selected.result.reference}
        {#key selected.request.row_id + ':' + restored}<Process row={selected} on:close={close} />{/key}
      {:else}
      <section class="card">
        <div class="card-header">
          <h2>Spectra</h2>
          <button class="btn-primary" bind:this={add} aria-label="Add spectra"
            on:click={() => panel = 'picker'}>+ Add spectra</button>
        </div>
        <div class="rows" class:dense={rows.length > 6} bind:this={list}>
          {#each rows as row, i (row.request.row_id)}
            {@const id = row.request.row_id}
            {@const name = placement.labels[i]}
            {@const style = styleOf(row,mode)}
            <div class="item" class:active={row === selected} data-row={id}>
              <button class="choose" aria-pressed={row === selected} on:click={() => select(id)}
                aria-keyshortcuts="Alt+ArrowUp Alt+ArrowDown" on:keydown={e => moveWithKey(e,id)}>
                <span class="index">{i+1}</span>
                <span class="identity">
                  <strong>
                    <svg width="22" height="8" aria-hidden="true">
                      <line x1="0" x2="22" y1="4" y2="4" stroke={style.color}
                        stroke-width={style.width} stroke-dasharray={style.dash} />
                    </svg>
                    {#if row.style?.name}{name}
                    {:else if row.result.reference}{name}
                    {:else}{row.scan?.target || 'Unnamed target'} &nbsp; · &nbsp;
                    {#if row.request.source.kind === 'point'}Point {row.request.source.point_index}
                    {:else if row.request.source.kind === 'group'}{row.result.selection.members?.length} scans
                    {:else if row.request.source.kind === 'scan'}Scan average
                    {:else}Point average{/if}{/if}
                  </strong>
                  <span class="meta">
                    {#if row.result.reference}
                      {@const ref = row.result.reference}
                      <span>{ref.instrument || 'Unstated'} &nbsp; / &nbsp; {ref.sample_form || 'Unstated'} &nbsp; / &nbsp; {referenceKey(ref)}</span>
                    {:else if row.request.source.kind === 'group'}
                      {#each memberText(row.result.selection) as member}<span>{member}</span>{/each}
                    {:else}
                      <span>Sol {row.scan?.sol_number} &nbsp; / &nbsp; {row.scan?.scan_name}</span>
                    {/if}
                    <span class="level">{row.result.path.join(' → ')}
                      {#if scaled && placement.scales[i] !== 1} · Display ×{formatValue(placement.scales[i],7)}{/if}
                      <span>{unitLabel(row.result)}</span></span>
                  </span>
                  {#if row.result.selection?.average}
                    <span>{row.result.selection.n_used} of {row.result.selection.n_requested} points</span>
                  {/if}
                  {#if row.opened}
                    <span class:warning={row.opened.status === 'Changed' || row.opened.resultChanged}>
                      Source · {row.opened.status}{#if row.opened.resultChanged} · Result changed{/if}
                      {#if row.opened.fitNotRestored && !row.request.recipe.fitting} · Fit not restored{/if}
                    </span>
                  {/if}
                  {#each row.result.reference ? [] : row.result.warnings as warning}
                    <span class="warning">{warning === row.result.selection?.exposure?.warning
                      ? row.result.selection.exposure.assumption : warning}</span>
                  {/each}
                </span>
              </button>
              <div class="actions">
                <button aria-label={'Move ' + name + ' up'} disabled={restoring || !i}
                  on:click={() => moveRow(id, -1)}>↑</button>
                <button aria-label={'Move ' + name + ' down'} disabled={restoring || i === rows.length-1}
                  on:click={() => moveRow(id, 1)}>↓</button>
                <button aria-label={'Remove ' + name} disabled={restoring}
                  on:click={() => removeRow(id)}>×</button>
              </div>
            </div>
          {/each}
        </div>
      </section>
      {#if selected}
        <section class="card">
          <div class="card-header">
            {#if selected.result.reference}
              <h2>Selected reference</h2>
            {:else}
              <h2>Selected spectrum</h2>
              <button class="btn-secondary btn-sm" bind:this={processButton} disabled={restoring}
                on:click={() => panel = 'process'}>Process</button>
            {/if}
          </div>
          <div class="offset">
            <label>Offset
              <input type="number" step="any" disabled={mode === 'overlay'}
                value={selected.adjustment ?? 0} on:change={e => adjust($comparison.activeId,e.currentTarget)} />
            </label>
            <span>Total</span><output>{total >= 0 ? '+' : ''}{formatValue(total,7)}</output>
          </div>
          {#if badOffset === selected.request.row_id}<p role="alert">Choose a finite offset.</p>{/if}
          {#if selected.result.reference}
            {#key selected.result}<ReferenceSettings row={selected} />{/key}
          {:else if selected.scan}
          <dl class="card-body">
            <dt>Source</dt><dd>{selected.scan.target || 'Unnamed target'}</dd>
            {#if selected.request.source.kind === 'group'}
              <dt>Source scans</dt><dd><button class="btn-secondary btn-sm" on:click={() => panel = 'edit'}>Edit scans</button></dd>
              <dd class="members"><GroupDetails info={selected.result.selection} /></dd>
            {:else}
              <dt>Scan</dt><dd>{selected.scan.scan_name}</dd>
            {/if}
            {#if selected.request.source.kind === 'point'}
              <dt>Point</dt><dd>{selected.request.source.point_index}</dd>
            {:else if selected.request.source.kind === 'subset'}
              <dt>Points</dt><dd>{selected.request.source.point_indices.join(', ')}</dd>
            {/if}
            <dt>Level</dt><dd>{selected.result.path.join(' → ')}</dd>
            {#if selected.result.selection?.average && selected.request.source.kind !== 'group'}
              <dt>Average</dt><dd><AverageSummary result={selected.result} /></dd>
            {/if}
            <dt>Median step</dt><dd>{selected.result.axis.median_spacing == null ? 'Unstated'
              : formatValue(selected.result.axis.median_spacing) + (wavelength ? ' nm' : ' cm⁻¹')}</dd>
            <dt>Resolution</dt><dd>{selected.result.axis.reported_resolution?.value ?? 'Unstated'}</dd>
            <dt>Excitation</dt><dd>{selected.result.provenance?.excitation_nm == null ? 'Unstated'
              : selected.result.provenance.excitation_nm + ' nm'}</dd>
            <dt>Processing</dt>
            <dd><label class="protect"><input type="checkbox" checked={selected.keepOwn}
              on:change={e => setKeepOwn($comparison.activeId, e.currentTarget.checked)} />Keep own settings</label></dd>
          </dl>
          {/if}
        </section>
      {/if}
      {/if}
    </div>
    <div class="figures">
    <section class="card plot">
      <div class="card-header"><h2>Spectrum</h2>
        <div class="mode">
          <button aria-pressed={mode === 'stack'} disabled={matching || formatting} on:click={() => setDisplayMode('stack')}>Stack</button>
          <button aria-pressed={mode === 'overlay'} disabled={matching || formatting} on:click={() => setDisplayMode('overlay')}>Overlay</button>
        </div>
        <button class="btn-sm match" class:btn-primary={matching} class:btn-secondary={!matching}
          bind:this={matchButton} aria-pressed={matching}
          disabled={rows.length < 2 || restoring || !!$processing || panel === 'format'} on:click={startMatch}>Match peak</button>
        {#if scaled || matching}
          <button class="btn-secondary btn-sm" disabled={formatting} on:click={() => { if (matching) void close(); if (scaled) resetScale(); }}>Reset scale</button>
        {/if}
        <button class="btn-secondary btn-sm" disabled={!hasBounds($comparison) || matching || formatting} on:click={() => zoom()}>Reset axes</button>
      </div>
      {#if !formatting}
        {#if placement.warnings.length}<p role="status">{placement.warnings.join(' ')}</p>{/if}
      {/if}
      {#if rows.length && (placement.valid || previewStyle)}
        <StackPlot rows={plotted} {geometry} {matching} panelEditing={formatting} active={$comparison.activeId} on:range={e => changeRange(e.detail)} on:select={e => select(e.detail)} />
      {:else if rows.length}
        <p role="alert">Choose finite, distinct axis limits.</p>
      {:else}
        <div class="empty-state"><button class="btn-secondary" on:click={() => panel = 'picker'}>Add spectra</button></div>
      {/if}
    </section>
    {#if selected}<FitValues row={selected} />{/if}
    </div>
  </div>
</div>

{#if panel === 'picker'}
  {#key launchRevision}<Picker {launch} on:openFile={() => panel = 'file'} on:close={close} />{/key}
{:else if panel === 'file'}
  <OpenFile on:close={close} />
{:else if panel === 'edit' && selected}
  <Picker editing={selected} on:close={close} />
{:else if panel === 'export'}<Export on:close={close} />{/if}

<style>
  header, .card-header { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
  header { margin-bottom: 20px; color: #475569; font-size: 0.9rem; }
  h1 { color: var(--color-text); margin: 0; }
  h2 { font-size: 1.02rem; }
  header .badge { background: #f1f5f9; font-weight: 600; }
  .figures { min-width: 0; }
  .plot { overflow: hidden; }
  .plot .card-header { justify-content: flex-start; }
  .mode { display: flex; background: #f1f5f9; border: 1px solid var(--color-border); border-radius: 6px; padding: 3px; }
  .mode button { font-size: 0.86rem; font-weight: 500; background: none; color: #475569; padding: 6px 16px; border-radius: 4px; }
  .mode button[aria-pressed=true] { background: var(--color-primary); color: white; font-weight: 600; }
  .match { margin-left: auto; }
  .offset, .offset label { display: flex; align-items: center; flex-wrap: wrap; gap: 12px; font-size: 0.87rem; color: #475569; }
  .offset { padding: 16px 18px; border-bottom: 1px solid var(--color-border); }
  .offset input { width: 82px; padding: 6px; font-size: 0.87rem; }
  .offset label { margin: 0; }
  output { color: var(--color-text); font-family: var(--font-mono); }
  p[role] { padding: 8px 18px; color: #92400e; font-size: 0.9rem; }
  .file { background: transparent; margin-left: auto; color: #1d4ed8; font-size: 0.88rem; padding-inline: 4px; }
  .undo { background: transparent; color: #475569; padding-inline: 4px; }
  .export { min-width: 105px; }
  .workspace { display: grid; grid-template-columns: minmax(300px, 26%) minmax(0, 1fr); gap: 16px; align-items: start; }
  .sidebar, .identity { display: grid; min-width: 0; gap: 16px; }
  .card-header { min-height: 56px; justify-content: space-between; }
  .rows { max-height: min(61vh, 740px); overflow-y: auto; }
  .rows.dense { max-height: min(75vh, 900px); }
  .dense .meta { line-height: 1.3; }
  .dense .identity strong { font-size: 0.86rem; }
  .dense .item .choose { padding: 8px 10px; }
  .dense .item .identity { gap: 3px; }
  .item { display: grid; position: relative; border-left: 3px solid transparent; }
  .item + .item { border-top: 1px solid var(--color-border); }
  .item:hover { background: var(--color-background); }
  .item.active { background: #f1f7ff; border-left-color: var(--color-primary); }
  .choose { min-width: 0; background: transparent; width: 100%; display: flex; gap: 8px; align-items: baseline; text-align: left; padding: 12px; }
  .choose:focus-visible { outline-offset: -3px; }
  .actions { display: flex; position: absolute; top: 8px; right: 7px; }
  .actions button { padding: 1px; width: 24px; height: 24px; background: transparent; color: #475569; font-size: 1.08rem; }
  .actions button:hover:not(:disabled) { background: var(--color-primary-light); color: #1d4ed8; }
  .index, .identity, dl { font-size: 0.85rem; color: #475569; font-weight: 400; overflow-wrap: anywhere; }
  .identity { gap: 8px; flex: 1; }
  .identity strong { padding-right: 74px; font-weight: 600; font-size: 0.9rem; color: var(--color-text); }
  .identity svg { vertical-align: middle; margin-right: 4px; }
  .meta { display: grid; gap: 8px; }
  .dense .meta { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 4px; font-size: 0.8rem; }
  .level { font-family: var(--font-mono); }
  .level span { float: right; margin-left: 6px; font-family: var(--font-sans); }
  .members { grid-column: 1 / -1; }
  .protect { display: flex; align-items: center; gap: 6px; font-size: 0.84rem; margin: 0; }
  .protect input { width: 15px; height: 15px; accent-color: var(--color-primary); }
  .warning { color: #92400e; }
  dl { display: grid; grid-template-columns: 80px 1fr; gap: 12px; }
  dd { color: var(--color-text); }
  .empty-state { display: grid; min-height: 45vh; place-items: center; }
  @media (max-width: 1024px) {
    .workspace { grid-template-columns: minmax(0,1fr); }
    .figures { grid-row: 1; }
    header, .plot .card-header { gap: 9px; }
    .sidebar { max-width: 100%; }
    .plot .card-header { padding: 10px; }
    .mode button { padding: 6px 9px; }
    .plot h2 { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
    .plot .card-header > button { padding: 6px 8px; font-size: 0.82rem; }
    .export { min-width: 0; }
  }
  @media (max-width: 540px) {
    .page-container { min-width: 0; padding: 14px 12px; }
    header { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; gap: 8px; margin-bottom: 14px; }
    header > span:first-of-type { grid-row: 2; grid-column: 1; font-size: 0.8rem; }
    header .badge { grid-row: 1; grid-column: 2; justify-self: start; white-space: normal; line-height: 1.3; }
    .export { grid-row: 1; grid-column: 3; }
    .file { grid-row: 3; grid-column: 1/-1; padding: 4px 0; margin-right: auto; margin-left: 0; }
    .undo { grid-row: 2; grid-column: 2; }
    .format-link { grid-row: 2; grid-column: 3; }
    header button { padding: 7px 10px; }
    h1 { font-size: 1.3rem; }
    .plot .card-header { gap: 6px; }
    .mode button { padding: 6px 8px; }
  }
</style>
