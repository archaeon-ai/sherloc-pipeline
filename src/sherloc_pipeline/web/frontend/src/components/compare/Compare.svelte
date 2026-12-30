<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { comparison, clearComparison } from '../../lib/compareStore';
  import { palette } from '../../lib/compareDisplay';
  import Picker from './Picker.svelte';
  import Export from './Export.svelte';
  import StackPlot from './StackPlot.svelte';

  let panel: 'picker' | 'export' | null = $comparison.rows.length ? null : 'picker';
  let add: HTMLButtonElement;
  let exportButton: HTMLButtonElement;
  $: rows = $comparison.rows;
  $: selected = rows.find(row => row.request.row_id === $comparison.activeId);

  function select(id: string) {
    $comparison = { ...$comparison, activeId: id };
  }

  async function close() {
    const opener = panel === 'picker' ? add : exportButton;
    panel = null;
    await tick();
    opener?.focus();
  }

  onMount(() => {
    const hide = () => {
      panel = null;
      clearComparison();
    };
    const restore = (event: PageTransitionEvent) => {
      if (event.persisted) window.location.reload();
    };
    window.addEventListener('pagehide', hide);
    window.addEventListener('pageshow', restore);
    return () => {
      window.removeEventListener('pagehide', hide);
      window.removeEventListener('pageshow', restore);
    };
  });
</script>

<div class="page-container">
  <header>
    <h1 class="page-title">Compare</h1>
    <span aria-live="polite">Raman &nbsp; / &nbsp; {rows.length} {rows.length === 1 ? 'spectrum' : 'spectra'}</span>
    {#if rows.some(r => r.result.synthetic)}<span class="badge">Synthetic sample</span>{/if}
    <button class="btn-primary export" bind:this={exportButton} disabled={!rows.length}
      on:click={() => panel = 'export'}>Export</button>
  </header>
  <div class="workspace">
    <div class="sidebar">
      <section class="card">
        <div class="card-header">
          <h2>Spectra</h2>
          <button class="btn-primary" bind:this={add} aria-label="Add spectra"
            on:click={() => panel = 'picker'}>+ Add spectra</button>
        </div>
        <div class="rows">
          {#each rows as row, i (row.request.row_id)}
            <button class="item" aria-pressed={row === selected} on:click={() => select(row.request.row_id)}>
              <span class="index">{i+1}</span>
              <span class="identity">
                <strong><span class="line" style:background={palette[i%5]}></span>
                  {row.scan.target || 'Unnamed target'} &nbsp; · &nbsp; Point {row.request.source.point_index}</strong>
                <span>Sol {row.scan.sol_number} &nbsp; / &nbsp; {row.scan.scan_name}</span>
                <span class="level">{row.result.path.join(' → ')} <span>{row.result.y_unit}</span></span>
                {#each row.result.warnings as warning}<span class="warning">{warning}</span>{/each}
              </span>
            </button>
          {/each}
        </div>
      </section>
      {#if selected}
        <section class="card">
          <h2 class="card-header">Selected spectrum</h2>
          <dl class="card-body">
            <dt>Source</dt><dd>{selected.scan.target || 'Unnamed target'}</dd>
            <dt>Scan</dt><dd>{selected.scan.scan_name}</dd>
            <dt>Point</dt><dd>{selected.request.source.point_index}</dd>
            <dt>Level</dt><dd>{selected.result.path.join(' → ')}</dd>
          </dl>
        </section>
      {/if}
    </div>
    <section class="card plot">
      <div class="card-header"><h2>Spectrum</h2><span>Stack</span></div>
      {#if rows.length}
        <StackPlot {rows} on:select={e => select(e.detail)} />
      {:else}
        <div class="empty-state"><button class="btn-secondary" on:click={() => panel = 'picker'}>Add spectra</button></div>
      {/if}
    </section>
  </div>
</div>

{#if panel === 'picker'}<Picker on:close={close} />
{:else if panel === 'export'}<Export on:close={close} />{/if}

<style>
  header, .card-header { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
  header { margin-bottom: 20px; color: #475569; font-size: 0.9rem; }
  h1 { color: var(--color-text); margin: 0; }
  h2 { font-size: 1.02rem; }
  header .badge { background: #f1f5f9; font-weight: 600; }
  .plot { overflow: hidden; }
  .export { margin-left: auto; min-width: 105px; }
  .workspace { display: grid; grid-template-columns: minmax(300px, 26%) minmax(0, 1fr); gap: 16px; align-items: start; }
  .sidebar, .identity { display: grid; min-width: 0; gap: 16px; }
  .card-header { min-height: 56px; justify-content: space-between; }
  .card-header span { font-size: 0.85rem; color: #475569; font-weight: 400; }
  .rows { max-height: min(54vh, 700px); overflow-y: auto; }
  .item { background: transparent; display: flex; align-items: baseline; gap: 11px; padding: 14px 16px; width: 100%; text-align: left; border-radius: 0; border-left: 3px solid transparent; }
  .item + .item { border-top: 1px solid var(--color-border); }
  .item:hover { background: var(--color-background); }
  .item[aria-pressed=true] { background: #f1f7ff; border-left-color: var(--color-primary); }
  .index, .identity, dl { font-size: 0.85rem; color: #475569; font-weight: 400; overflow-wrap: anywhere; }
  .identity { gap: 9px; flex: 1; }
  .identity strong { font-weight: 600; font-size: 0.93rem; color: var(--color-text); }
  .line { display: inline-block; width: 25px; height: 2px; margin-right: 7px; vertical-align: middle; }
  .level { font-family: var(--font-mono); }
  .level span { float: right; font-family: var(--font-sans); }
  .warning { color: #92400e; }
  dl { display: grid; grid-template-columns: 80px 1fr; gap: 12px; }
  dd { color: var(--color-text); }
  .empty-state { display: grid; min-height: 45vh; place-items: center; }
  @media (max-width: 1024px) {
    .workspace { grid-template-columns: minmax(0,1fr); }
    .plot { grid-row: 1; }
  }
</style>
