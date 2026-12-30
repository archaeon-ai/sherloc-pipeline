<script lang="ts">
  import { createEventDispatcher, onMount } from 'svelte';
  import { ApiError, getComparisonScan, getScans, resolveComparisonRow } from '../../lib/api';
  import { clearComparison, comparison } from '../../lib/compareStore';
  import type { ComparisonRow, ComparisonScan, RowRequest } from '../../lib/compareTypes';
  import { processingNotice, sessionGeneration } from '../../lib/stores';
  import type { ScanListItem } from '../../lib/types';
  import Dialog from './Dialog.svelte';

  const dispatch = createEventDispatcher<{ close: void }>();
  const generation = sessionGeneration;
  const pageSize = 50;
  let scans: ScanListItem[] = [];
  let expanded: ComparisonScan | null = null;
  let points: number[] = [];
  let total = 0;
  let offset = 0;
  let loading = false;
  let adding = false;
  let error = '';
  let retry: (() => void) | null = null;
  let pending: AbortController | null = null;
  $: locked = $comparison.rows[0]?.scan.id ?? (points.length ? expanded?.scan.id : undefined);

  onMount(() => {
    void list(0);
    return () => pending?.abort();
  });

  function begin() {
    pending?.abort();
    pending = new AbortController();
    retry = null;
    error = '';
    return pending.signal;
  }

  function current(signal: AbortSignal) {
    return !signal.aborted && generation === sessionGeneration;
  }

  function problem(cause: unknown, action: () => void) {
    if (cause instanceof ApiError && [401, 403].includes(cause.status)) clearComparison();
    error = cause instanceof ApiError && cause.detail ? cause.detail : 'Spectrum unavailable';
    retry = action;
  }

  async function list(next: number) {
    const signal = begin();
    loading = true;
    expanded = null;
    scans = [];
    try {
      const page = await getScans({ sort_by: 'sol', sort_order: 'asc', offset: next, limit: pageSize });
      if (!current(signal)) return;
      scans = page.scans;
      offset = next;
      total = page.total;
    } catch (e) {
      if (current(signal)) problem(e, () => list(next));
    } finally {
      if (current(signal)) loading = false;
    }
  }

  async function expand(id: string) {
    const signal = begin();
    const close = expanded?.scan.id === id && !points.length;
    expanded = null;
    if (close) return;
    loading = true;
    try {
      const detail = await getComparisonScan(id, signal);
      if (!current(signal) || detail.scan.id !== id) return;
      expanded = detail;
    } catch (e) {
      if (current(signal)) problem(e, () => expand(id));
    } finally {
      if (current(signal)) loading = false;
    }
  }

  function toggle(index: number) {
    error = '';
    retry = null;
    points = points.includes(index) ? points.filter(p => p !== index) : [...points, index];
  }

  async function add() {
    if (!expanded || !points.length || adding) return;
    const { scan } = expanded;
    const signal = begin();
    const existing = $comparison.rows;
    const revision = $comparison.revision + 1;
    const additions = points.filter(index => !existing.some(r => r.request.source.point_index === index));
    const requests: RowRequest[] = additions.map((index, i) => ({
      row_id: 'r' + (existing.length + i + 1), revision,
      source: { kind: 'point', id: scan.id, point_index: index },
      recipe: { region: 'R1', level: 'norm', despike_method: scan.ml_mask_count ? 'ml' : 'none' },
    }));
    const resolved: ComparisonRow[] = [];
    adding = true;
    try {
      for (let i = 0; i < requests.length; i += 2) {
        const batch = await Promise.all(requests.slice(i, i + 2).map(async request => {
          const result = await resolveComparisonRow(request, signal);
          if (result.revision !== revision || result.row_id !== request.row_id) throw new Error();
          return { scan, request, result };
        }));
        if (!current(signal)) return;
        resolved.push(...batch);
      }
      const active = resolved[0] ?? existing.find(r => r.request.source.point_index === points[0]);
      if (!active || !current(signal)) return;
      comparison.set({ revision, rows: [...existing, ...resolved], activeId: active.request.row_id });
      dispatch('close');
    } catch (e) {
      if (current(signal)) problem(e, add);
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
      <div class="summary" aria-live="polite">{loading ? 'Pending' : total + ' results'}</div>
      <div class="columns headings">
        <span></span><span>Sol</span><span>Target</span><span>Scan</span><span>Type</span><span>Points</span>
      </div>
      {#each scans as item (item.id)}
        {@const open = expanded?.scan.id === item.id}
        <button class="columns scan" class:open aria-expanded={open}
          disabled={adding || (!!locked && (locked !== item.id || points.length > 0))}
          on:click={() => expand(item.id)}>
          <span aria-hidden="true">{open ? '⌄' : '›'}</span>
          <span>{item.sol_number}</span><span>{item.target || 'Unnamed target'}</span>
          <span>{item.scan_name}</span><span>{item.scan_type || '—'}</span><span>{item.n_points}</span>
        </button>
        {#if open && expanded}
          <div class="expanded">
            <div class="mode">
              <span class="tab">Each point</span>
              <span>Class {item.scan_class} &nbsp; / &nbsp; Product role {expanded.scan.product_role || '—'}</span>
            </div>
            <div class="points">
              {#each expanded.points as point}
                <button class="btn-secondary" aria-pressed={points.includes(point.point_index)}
                  aria-label={'Point ' + point.point_index} disabled={adding}
                  on:click={() => toggle(point.point_index)}>{point.point_index}</button>
              {/each}
            </div>
          </div>
        {/if}
      {/each}
      <div class="paging">
        <span>Page {Math.floor(offset / pageSize) + 1} of {Math.max(1, Math.ceil(total / pageSize))}</span>
        <button class="btn-secondary btn-sm" disabled={loading || adding || !!points.length || !offset}
          on:click={() => list(offset - pageSize)}>Previous</button>
        <button class="btn-secondary btn-sm" disabled={loading || adding || !!points.length || offset + pageSize >= total}
          on:click={() => list(offset + pageSize)}>Next</button>
      </div>
    </section>
    <aside aria-label="Selected">
      <h3>Selected <span class="badge">{points.length} {points.length === 1 ? 'spectrum' : 'spectra'}</span></h3>
      {#if expanded && points.length}
        <div class="card card-body">
          <button class="remove" disabled={adding} aria-label="Remove selection" on:click={() => points = []}>×</button>
          <strong>{expanded.scan.target || 'Unnamed target'}</strong>
          <p>Sol {expanded.scan.sol_number} &nbsp; / &nbsp; {expanded.scan.scan_name}</p>
          <div class="chosen">Points {#each points as p}<span>{p}</span>{/each}</div>
        </div>
        <p>Each point will be a separate curve.</p>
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
      {:else if expanded?.scan.synthetic}
        Synthetic sample
      {/if}
    </div>
    <button class="btn-secondary" on:click={() => dispatch('close')}>Cancel</button>
    <button class="btn-primary" on:click={add} disabled={adding || loading || !points.length || !expanded}>
      Add {points.length}
    </button>
  </svelte:fragment>
</Dialog>

<style>
  .picker { display: grid; grid-template-columns: minmax(0, 2.04fr) minmax(300px, 1fr); min-height: min(56vh, 620px); }
  .tab { background: var(--color-primary); color: white; padding: 5px 19px; border-radius: 5px; font-weight: 600; font-size: 0.85rem; }
  .quantity { margin-left: auto; color: #475569; font-size: 0.9rem; }
  section, aside { padding: 22px; min-width: 0; }
  aside { background: var(--color-background); border-left: 1px solid var(--color-border); }
  h3 { font-size: 1rem; margin-bottom: 16px; }
  h3 span { margin-left: 10px; color: #1d4ed8; background: var(--color-primary-light); }
  .columns { display: grid; grid-template-columns: 14px 10% 1fr 1.25fr 13% 9%; gap: 8px; padding: 11px 10px; font-size: 0.85rem; text-align: left; align-items: center; }
  .columns span { overflow-wrap: anywhere; min-width: 0; }
  .columns span:last-child { text-align: right; }
  .summary, .headings, .paging, p, .mode, .chosen, .status { color: #475569; font-size: 0.85rem; }
  .headings { font-weight: 600; background: var(--color-background); }
  .summary { margin-bottom: 12px; text-align: right; }
  .scan { color: var(--color-text); background: white; border-radius: 0; width: 100%; border-bottom: 1px solid var(--color-border); min-height: 40px; font-weight: 400; }
  .scan span:first-child, .scan span:nth-child(4) { color: #1d4ed8; }
  .scan span:first-child { font-size: 1.1rem; }
  .scan span:nth-child(5) { text-transform: capitalize; }
  .scan:hover:not(:disabled), .scan.open { background: #eff6ff; }
  .scan.open { opacity: 1; }
  .expanded { border-left: 3px solid var(--color-primary); padding: 12px 16px 16px; background: #f8faff; }
  .points, .mode, .paging, .chosen { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .mode { justify-content: space-between; margin-bottom: 12px; }
  .points button, .chosen span { font-family: var(--font-mono); font-size: 0.85rem; min-width: 33px; padding: 7px 8px; }
  .points button[aria-pressed=true] { background: var(--color-primary); color: white; border-color: var(--color-primary); }
  .chosen span { background: #eff6ff; color: #1d4ed8; min-width: 24px; padding: 3px 7px; border-radius: 4px; }
  .paging, p, .chosen { margin-top: 12px; }
  .paging span, .status { margin-right: auto; }
  .remove { background: transparent; color: #475569; float: right; padding: 0 2px; font-size: 1.1rem; }
  aside, .status { overflow-wrap: anywhere; }
  [role=alert] { color: var(--color-error); }
  @media (max-width: 1024px) {
    .picker { display: block; }
    aside { border-left: 0; border-top: 1px solid var(--color-border); }
    section, aside { padding: 14px; }
  }
</style>
