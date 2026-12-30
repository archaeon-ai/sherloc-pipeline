<script lang="ts">
  import { createEventDispatcher } from 'svelte';
  import type { ArtworkDefaults, PageOptions } from '../../lib/compareTypes';

  export let defaults: ArtworkDefaults;
  export let page: PageOptions;
  export let disabled = false;
  const widths = { ...defaults.science_mm, ...defaults.alternate_mm };
  const names: Record<PageOptions['preset'],string> = {
    one_column:'Science, one column', two_columns:'Science, two columns',
    alternate_one:'Science, '+widths.alternate_one+' mm',
    alternate_two:'Science, '+widths.alternate_two+' mm',
    alternate_three:'Science, '+widths.alternate_three+' mm',
  };
  const presets = Object.keys(widths) as PageOptions['preset'][];
  const dispatch = createEventDispatcher<{ change: PageOptions }>();

  function choose(name: string) {
    if (Object.prototype.hasOwnProperty.call(widths,name)) {
      dispatch('change',{ ...page, preset:name as PageOptions['preset'], width_mm:undefined });
    }
  }

  function edit(field: 'width_mm'|'height_mm'|'text_pt', input: HTMLInputElement) {
    dispatch('change',{ ...page, [field]: input.value === '' ? undefined : input.valueAsNumber });
  }
</script>

<fieldset {disabled}>
  <label>Figure
    <select value={page.width_mm == null ? page.preset : ''} on:change={e => choose(e.currentTarget.value)}>
      {#if page.width_mm != null}<option value="" disabled>—</option>{/if}
      {#each presets.slice(0,2) as preset}
        <option value={preset}>{names[preset]} · {widths[preset]} mm</option>
      {/each}
      <optgroup label="Science, alternate">
        {#each presets.slice(2) as preset}
          <option value={preset}>{names[preset]}</option>
        {/each}
      </optgroup>
    </select>
  </label>
  <div class="dimensions">
    <label>Width (mm)<input type="number" min="25" max="360" step="any"
      value={page.width_mm ?? widths[page.preset]} on:input={e => edit('width_mm',e.currentTarget)} /></label>
    <label>Height (mm)<input type="number" min="25" max="360" step="any" placeholder="Auto"
      value={page.height_mm} on:input={e => edit('height_mm',e.currentTarget)} /></label>
    <label>Text (pt)<input type="number" min="5" max="18" step="any"
      value={page.text_pt ?? defaults.text_pt} on:input={e => edit('text_pt',e.currentTarget)} /></label>
  </div>
</fieldset>

<style>
  fieldset { padding: 0; border: 0; min-width: 0; margin-bottom: 14px; }
  label { font-size: 0.82rem; font-weight: 600; color: #475569; margin: 0; }
  fieldset > label { color: var(--color-text); font-size: 0.99rem; }
  .dimensions { display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); gap: 10px; margin-top: 12px; }
  input, select { width: 100%; min-width: 0; padding: 7px; margin-top: 6px; font-size: 0.87rem; }
</style>
