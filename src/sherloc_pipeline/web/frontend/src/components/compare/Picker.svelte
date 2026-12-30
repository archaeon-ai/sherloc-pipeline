<script lang="ts">
  import { createEventDispatcher, onMount, tick } from 'svelte';
  import { ApiError, getComparisonScan, getScans, resolveComparisonRow } from '../../lib/api';
  import { addSelections, clearComparison, takeInitialFilters } from '../../lib/compareStore';
  import {
    pageSize, parsePoints, pointSelection, searchParams, selectionKey, selections, updateGroup,
    type Pending, type Selection,
  } from '../../lib/compareSelection';
  import type { ComparisonScan, RowResult } from '../../lib/compareTypes';
  import { processingNotice, sessionGeneration } from '../../lib/stores';
  import type { ScanListItem } from '../../lib/types';
  import Dialog from './Dialog.svelte';
  import Preview from './Preview.svelte';

  const dispatch = createEventDispatcher<{ close: void }>();
  const generation = sessionGeneration;
  let filters = takeInitialFilters();
  let targetField: HTMLInputElement;
  let scans: ScanListItem[] = [];
  let expanded: ComparisonScan | null = null;
  let groups: Pending[] = [];
  let pointField = '';
  let pointError = '';
  let total = 0;
  let offset = 0;
  let loading = false;
  let adding = false;
  let error = '';
  let retry: (() => void) | null = null;
  let browsing: AbortController | undefined;
  let addingRows: AbortController | undefined;
  let previewing: AbortController | undefined;
  let filterTimer: ReturnType<typeof setTimeout>;
  let previewTimer: ReturnType<typeof setTimeout>;
  let previewItem: Selection | null = null;
  let preview: RowResult | null = null;
  let previewError = '';
  let previewRevision = 0;

  $: points = groups.find(g => g.scan.id === expanded?.scan.id)?.indices ?? [];
  $: items = selections(groups);

  onMount(() => {
    void list(0);
    void tick().then(() => targetField?.focus());
    return () => {
      clearTimeout(filterTimer);
      clearTimeout(previewTimer);
      browsing?.abort();
      previewing?.abort();
      addingRows?.abort();
    };
  });

  function current(signal: AbortSignal) {
    return !signal.aborted && generation === sessionGeneration;
  }

  function failure(cause: unknown, action?: () => void) {
    if (cause instanceof ApiError && [401, 403].includes(cause.status)) {
      clearComparison();
      groups = [];
      expanded = null;
      inspect(null);
    }
    error = cause instanceof ApiError ? cause.detail || 'Spectrum unavailable'
      : cause instanceof Error && cause.message ? cause.message : 'Spectrum unavailable';
    retry = action ?? null;
  }

  function resetError() {
    retry = null;
    error = '';
  }

  // Leaving a scan whose point input is malformed drops all of that scan's staged points.
  function leaveScan() {
    if (pointError && expanded) remove(expanded.scan.id);
    pointError = '';
  }

  function scheduleSearch() {
    clearTimeout(filterTimer);
    browsing?.abort();
    leaveScan();
    expanded = null;
    scans = [];
    loading = true;
    resetError();
    filterTimer = setTimeout(() => list(0), 250);
  }

  async function list(next: number) {
    clearTimeout(filterTimer);
    browsing?.abort();
    browsing = new AbortController();
    const { signal } = browsing;
    resetError();
    loading = true;
    leaveScan();
    expanded = null;
    scans = [];
    try {
      const params = searchParams(filters, next);
      const page = await getScans(params, signal);
      if (!current(signal)) return;
      scans = page.scans;
      offset = next;
      total = page.total;
    } catch (e) {
      if (current(signal)) {
        total = offset = 0;
        failure(e, e instanceof ApiError ? () => list(next) : undefined);
      }
    } finally {
      if (current(signal)) loading = false;
    }
  }

  async function expand(id: string) {
    browsing?.abort();
    browsing = new AbortController();
    const { signal } = browsing;
    const close = expanded?.scan.id === id;
    leaveScan();
    expanded = null;
    resetError();
    if (close) return;
    loading = true;
    try {
      const detail = await getComparisonScan(id, signal);
      if (!current(signal) || detail.scan.id !== id) return;
      expanded = detail;
      pointField = groups.find(group => group.scan.id === id)?.indices.join(', ') ?? '';
    } catch (e) {
      if (current(signal)) failure(e, () => expand(id));
    } finally {
      if (current(signal)) loading = false;
    }
  }

  function inspect(item: Selection | null, immediate = false) {
    clearTimeout(previewTimer);
    previewing?.abort();
    previewItem = item;
    preview = null;
    previewError = '';
    if (!item) return;
    const controller = new AbortController();
    previewing = controller;
    const revision = ++previewRevision;
    const row_id = 'preview';
    previewTimer = setTimeout(async () => {
      try {
        const result = await resolveComparisonRow({
          row_id, revision, source: item.source, recipe: item.recipe,
        }, controller.signal);
        if (!current(controller.signal) || revision !== previewRevision) return;
        if (result.revision !== revision || result.row_id !== row_id) throw new Error();
        preview = result;
      } catch (e) {
        if (!current(controller.signal)) return;
        if (e instanceof ApiError && [401,403].includes(e.status)) failure(e);
        else previewError = e instanceof ApiError && e.detail ? e.detail : 'Spectrum unavailable';
      }
    }, immediate ? 0 : 250);
  }

  function setPoints(indices: number[], keepText = false) {
    if (!expanded) return;
    resetError();
    pointError = '';
    if (!keepText) pointField = indices.join(', ');
    groups = updateGroup(groups, { scan: expanded.scan, indices });
    const last = indices.at(-1);
    inspect(last !== undefined ? pointSelection(expanded.scan, last) : null);
  }

  function editPoints(value: string) {
    if (!expanded) return;
    pointField = value;
    try {
      setPoints(parsePoints(value, new Set(expanded.points.map(p => p.point_index))), true);
    } catch (e) {
      pointError = (e as Error).message;
      inspect(null);
    }
  }

  function toggle(index: number) {
    setPoints(points.includes(index) ? points.filter(p => p !== index) : [...points, index]);
  }

  function remove(id: string) {
    groups = groups.filter(group => group.scan.id !== id);
    if (previewItem?.scan.id === id) inspect(null);
    if (expanded?.scan.id === id) pointField = pointError = '';
    resetError();
  }

  async function add() {
    if (!items.length || adding || pointError) return;
    resetError();
    addingRows?.abort();
    addingRows = new AbortController();
    const { signal } = addingRows;
    adding = true;
    // A preview is evidence of the inspected input. Resolve again on Add,
    // requiring the same source, without posting or copying any preview array.
    const inputs = items.map(item => previewItem && preview && selectionKey(previewItem) === selectionKey(item)
      ? { ...item, expectedSourceDigest: preview.source_digest } : item);
    clearTimeout(previewTimer);
    previewing?.abort();
    browsing?.abort();
    clearTimeout(filterTimer);
    loading = false;
    try {
      await addSelections(inputs, signal, resolveComparisonRow);
      if (current(signal)) dispatch('close');
    } catch (e) {
      if (current(signal)) {
        failure(e, add);
        if (previewItem && (!preview || (e instanceof ApiError && e.status === 409))) inspect(previewItem);
      }
    } finally {
      if (current(signal)) adding = false;
    }
  }
</script>

<Dialog title="Add spectra" on:cancel={() => dispatch('close')}>
  <svelte:fragment slot="heading">
    <span class="tab">Scans</span>
    <span class="quantity">Raman</span>
  </svelte:fragment>
  <div class="picker">
    <section aria-label="Scans">
      <form class="filters" on:submit|preventDefault={() => list(0)} on:input={scheduleSearch}>
        <label>Target<input placeholder="All targets" type="search" bind:this={targetField}
            bind:value={filters.target} disabled={adding} /></label>
        <label>Scan name<input placeholder="Exact name" type="search" bind:value={filters.name} disabled={adding} /></label>
        <label>Sol from<input placeholder="Any" inputmode="numeric" bind:value={filters.from} disabled={adding} /></label>
        <label>Sol to<input placeholder="Any" inputmode="numeric" bind:value={filters.to} disabled={adding} /></label>
        <label>Type
          <select bind:value={filters.type} disabled={adding} on:change={scheduleSearch}>
            <option value="">All</option>
            <option value="detail">Detail</option>
            <option value="survey">Survey</option>
            <option value="line">Line</option>
            <option value="hdr">HDR</option>
          </select>
        </label>
        <button type="submit" hidden disabled={adding}>Search</button>
      </form>
      <div class="summary" aria-live="polite">{loading ? 'Pending' : total + (total === 1 ? ' result' : ' results')}</div>
      <div class="columns headings">
        <span></span><span>Sol</span><span>Target</span><span>Scan</span><span>Type</span><span>Points</span>
      </div>
      {#each scans as item (item.id)}
        {@const open = expanded?.scan.id === item.id}
        {@const count = groups.find(g => g.scan.id === item.id)?.indices.length ?? 0}
        <button class="columns scan" class:open aria-expanded={open}
          disabled={adding} on:click={() => expand(item.id)}>
          <span aria-hidden="true">{open ? '⌄' : '›'}</span>
          <span>{item.sol_number}</span><span>{item.target || 'Unnamed target'}</span>
          <span>{item.scan_name}</span><span>{item.scan_type || '—'}</span>
          <span>{#if count}<span class="badge">{count} selected</span>{/if}{item.n_points}</span>
        </button>
        {#if open && expanded}
          <div class="expanded">
            <div class="mode">
              <span class="tab">Each point</span>
              <label>Points
                <input value={pointField} aria-invalid={!!pointError} aria-describedby="indices" disabled={adding}
                  on:input={e => editPoints(e.currentTarget.value)} />
              </label>
            </div>
            <div class="points">
              {#each expanded.points as point}
                <button class="btn-secondary" aria-pressed={points.includes(point.point_index)}
                  aria-label={'Point ' + point.point_index} disabled={adding}
                  on:click={() => toggle(point.point_index)}>{point.point_index}</button>
              {/each}
            </div>
            <div class="details">
              <span id="indices">Enter point indices or ranges, for example 0, 4–6, 9.</span>
              <span>Class {item.scan_class} &nbsp; / &nbsp; Product role {expanded.scan.product_role || '—'}</span>
              <span>{expanded.scan.data_source || '—'} &nbsp; / &nbsp; ID {item.id}</span>
            </div>
            {#if pointError}<p role="alert">{pointError}</p>{/if}
          </div>
        {/if}
      {/each}
      <div class="paging">
        <span>Page {Math.floor(offset / pageSize) + 1} of {Math.max(1, Math.ceil(total / pageSize))}</span>
        <button class="btn-secondary btn-sm" disabled={loading || adding || !offset}
          on:click={() => list(offset - pageSize)}>Previous</button>
        <button class="btn-secondary btn-sm" disabled={loading || adding || offset + pageSize >= total}
          on:click={() => list(offset + pageSize)}>Next</button>
      </div>
    </section>
    <aside aria-label="Selected">
      <h3>Selected <span class="badge" aria-live="polite">{items.length} {items.length === 1 ? 'spectrum' : 'spectra'}</span></h3>
      {#each groups as group (group.scan.id)}
        <div class="card card-body">
          <button class="remove" disabled={adding} aria-label={'Remove selection for sol ' + group.scan.sol_number}
            on:click={() => remove(group.scan.id)}>×</button>
          <strong>{group.scan.target || 'Unnamed target'}</strong>
          <p>Sol {group.scan.sol_number} &nbsp; / &nbsp; {group.scan.scan_name}</p>
          <div class="chosen">Points
            {#each group.indices as index}
              <button disabled={adding} aria-label={'Preview point ' + index + ' on sol ' + group.scan.sol_number}
                on:click={() => inspect(pointSelection(group.scan, index))}>{index}</button>
            {/each}
          </div>
        </div>
      {/each}
      {#if items.length}<p>Each point will be a separate curve.</p>{/if}
      {#if previewItem}
        <section class="card preview" aria-label="Point preview" aria-live="polite">
          <div class="card-header">
            <strong>Point preview</strong>
            <span>Sol {previewItem.scan.sol_number} &nbsp; / &nbsp; Point {previewItem.source.point_index}
              {#if preview} &nbsp; / &nbsp; {preview.path.join(' → ')}{/if}</span>
          </div>
          {#if previewError}
            <div class="card-body">
              <span role="alert">{previewError}</span>
              <button class="btn-secondary btn-sm" disabled={adding} on:click={() => inspect(previewItem, true)}>Retry</button>
            </div>
          {:else if preview}
            {#key preview}<Preview result={preview} />{/key}
          {:else}
            <div class="card-body">Pending</div>
          {/if}
        </section>
      {/if}
    </aside>
  </div>
  <svelte:fragment slot="footer">
    <div class="status" aria-live="polite">
      {#if error}
        <span role="alert">{error}</span>
        {#if retry}<button class="btn-secondary btn-sm" on:click={retry}>Retry</button>{/if}
      {:else if adding}
        {$processingNotice?.message ?? 'Pending'}
      {:else if items.length}
        {#if groups.some(g => g.scan.synthetic)}Synthetic samples &nbsp; · &nbsp; {/if}
        {items.length} {items.length === 1 ? 'point' : 'points'} from {groups.length} {groups.length === 1 ? 'scan' : 'scans'}
      {/if}
    </div>
    <button class="btn-secondary" on:click={() => dispatch('close')}>Cancel</button>
    <button class="btn-primary" on:click={add} disabled={adding || !items.length || !!pointError}>
      Add {items.length}
    </button>
  </svelte:fragment>
</Dialog>

<style>
  .picker { display: grid; grid-template-columns: minmax(0, 2.04fr) minmax(300px, 1fr); min-height: min(72vh, 660px); }
  .tab { background: var(--color-primary); color: white; padding: 5px 19px; border-radius: 5px; font-weight: 600; font-size: 0.85rem; }
  .quantity { margin-left: auto; margin-right: 10px; color: #475569; font-size: 0.9rem; }
  section[aria-label=Scans], aside { padding: 22px; min-width: 0; }
  aside { background: var(--color-background); border-left: 1px solid var(--color-border); }
  h3 { font-size: 1rem; margin-bottom: 16px; }
  h3 span { margin-left: 10px; color: #1d4ed8; background: var(--color-primary-light); }
  .columns { display: grid; grid-template-columns: 14px 9% 1fr 1.1fr 11% 16%; gap: 8px; padding: 11px 10px; font-size: 0.85rem; text-align: left; align-items: center; }
  .columns span { overflow-wrap: anywhere; min-width: 0; }
  .columns span:last-child { text-align: right; }
  .summary, .headings, .paging, p, .mode, .chosen, .status { color: #475569; font-size: 0.85rem; }
  .headings { font-weight: 600; background: var(--color-background); }
  .summary { margin-bottom: 12px; text-align: right; }
  .scan { color: var(--color-text); background: white; border-radius: 0; width: 100%; border-bottom: 1px solid var(--color-border); min-height: 40px; font-weight: 400; }
  .scan > span:first-child, .scan > span:nth-child(4) { color: #1d4ed8; }
  .scan > span:first-child { font-size: 1.1rem; }
  .scan span:nth-child(5) { text-transform: capitalize; }
  .scan:hover:not(:disabled), .scan.open { background: #eff6ff; }
  .scan > span:last-child { display: flex; gap: 6px; align-items: center; justify-content: flex-end; }
  .scan .badge { color: #1d4ed8; background: var(--color-primary-light); padding: 2px 6px; font-size: 0.74rem; }
  .filters { display: grid; grid-template-columns: 1.6fr 1.5fr 0.8fr 0.8fr 1.2fr; gap: 10px; margin-bottom: 12px; }
  label { min-width: 0; margin: 0; color: #475569; font-size: 0.82rem; }
  label input, label select { width: 100%; margin-top: 4px; min-width: 0; height: 33px; background: white; border: 1px solid var(--color-border-strong); border-radius: 5px; padding: 6px 8px; font: inherit; color: var(--color-text); }
  .mode label { display: flex; gap: 10px; align-items: center; }
  .mode input { width: 160px; margin-top: 0; font-family: var(--font-mono); }
  .details { display: flex; flex-wrap: wrap; gap: 4px 12px; justify-content: space-between; color: #52637a; font-size: 0.79rem; margin-top: 10px; overflow-wrap: anywhere; }
  .card + .card { margin-top: 10px; }
  .preview { margin-top: 16px; overflow: hidden; }
  .preview .card-header { padding: 10px 13px; display: flex; gap: 6px; justify-content: space-between; align-items: baseline; flex-wrap: wrap; font-size: 0.85rem; }
  .preview .card-header span { font-size: 0.79rem; color: #475569; font-weight: 400; }
  @media (min-width: 1025px) {
    aside { position: sticky; align-self: start; top: 0; max-height: calc(92vh - 130px); min-height: min(72vh, 660px); overflow: auto; }
  }
  @media (max-width: 715px) {
    .filters { grid-template-columns: repeat(2, minmax(0,1fr)); }
    .columns { font-size: 0.78rem; grid-template-columns: 10px 13% 1fr 1fr 14% 10%; padding-inline: 2px; gap: 4px; }
    .scan .badge { display: none; }
  }
  .expanded { border-left: 3px solid var(--color-primary); padding: 12px 16px 16px; background: #f8faff; }
  .points, .mode, .paging, .chosen { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .mode { justify-content: space-between; margin-bottom: 12px; }
  .points button, .chosen button { font-family: var(--font-mono); font-size: 0.85rem; min-width: 33px; padding: 7px 8px; }
  .points button[aria-pressed=true] { background: var(--color-primary); color: white; border-color: var(--color-primary); }
  .chosen button { background: #eff6ff; color: #1d4ed8; min-width: 24px; padding: 3px 7px; border-radius: 4px; }
  .paging, p, .chosen { margin-top: 12px; }
  .paging span, .status { margin-right: auto; }
  .remove { background: transparent; color: #475569; float: right; padding: 0 2px; font-size: 1.1rem; }
  aside, .status { overflow-wrap: anywhere; }
  [role=alert] { color: var(--color-error); }
  @media (max-width: 1024px) {
    .picker { display: block; }
    aside { border-left: 0; border-top: 1px solid var(--color-border); }
    section[aria-label=Scans], aside { padding: 14px; }
  }
</style>
