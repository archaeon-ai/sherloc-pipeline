<script lang="ts">
  import { createEventDispatcher } from 'svelte';
  import type { FigureKind, FigureOutput, PrintedFile } from '../../lib/compareTypes';

  export let outputs: FigureOutput[];
  export let disabled = false;
  export let files: PrintedFile[] = [];
  const dispatch = createEventDispatcher<{ change: FigureOutput[] }>();
  const formats: FigureKind[] = ['png','svg','pdf','eps','tiff'];
  let density = outputs.find(o => o.dpi != null)?.dpi ?? 600;
  $: selected = outputs.map(o => o.format);
  $: raster = selected.some(k => k === 'png' || k === 'tiff');
  $: pixels = files.find(o => o.pixels)?.pixels;

  function update(enabled: FigureKind[], dpi: number) {
    const updated = formats.filter(k => enabled.includes(k)).map((format): FigureOutput =>
      format === 'png' || format === 'tiff' ? { format,dpi } : { format });
    dispatch('change',updated);
  }
</script>

<fieldset {disabled}>
  <legend>Formats</legend>
  <div class="kinds">
    {#each formats as kind}
      <label>
        <input type="checkbox" checked={selected.includes(kind)}
          on:change={e => update(e.currentTarget.checked ? [...selected,kind] : selected.filter(k => k !== kind),density)} />
        {kind.toUpperCase()}
      </label>
    {/each}
  </div>
  {#if raster}
    <div class="density">
      <label>Raster dpi
        <input type="number" required min="72" max="1200" step="1" value={density}
          on:input={e => { density = e.currentTarget.valueAsNumber; update(selected,density); }} />
      </label>
      {#if pixels}<span>{pixels[0]} × {pixels[1]} pixels</span>{/if}
    </div>
  {/if}
</fieldset>

<style>
  fieldset { border: 0; min-width: 0; margin: 18px 0 0; padding: 0; }
  legend { font-size: 0.98rem; font-weight: 600; }
  .kinds, label, .density { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }
  .kinds, .density { margin-top: 11px; gap: 8px 16px; }
  label, .density { color: #475569; font-weight: 500; font-size: 0.84rem; margin-bottom: 0; }
  input[type=checkbox] { width: 16px; height: 16px; accent-color: var(--color-primary); }
  input[type=number] { font-size: 0.87rem; padding: 6px; width: 78px; }
</style>
