<script lang="ts">
  import type { AxisOptions } from '../../lib/compareTypes';

  export let dimension: 'X' | 'Y';
  export let axis: AxisOptions;
  export let showNumbers: boolean;
  export let title: string;
  export let suffix: string;
  export let raman = false;
  export let reverse = false;
</script>

<fieldset>
  <div class="header">
    <label class="toggle">
      <input type="checkbox" checked={axis.visible !== false} on:change={e => axis.visible = e.currentTarget.checked} />
      {dimension} axis
    </label>
    <div class="title">
      <input aria-label={dimension + ' label'} type="text" maxlength="160" value={axis.title ?? ''}
        placeholder={title} disabled={axis.visible === false}
        on:input={e => axis.title = e.currentTarget.value || undefined} />
      <span>{suffix}</span>
    </div>
  </div>
  <div class="bounds">
    <label>Min <input type="number" step="any" placeholder="Auto" aria-label={dimension + ' Min'} bind:value={axis.minimum} /></label>
    <label>Max <input type="number" step="any" placeholder="Auto" aria-label={dimension + ' Max'} bind:value={axis.maximum} /></label>
    <label>Interval <input type="number" min="0" step="any" placeholder="Auto" aria-label={dimension + ' Interval'} bind:value={axis.interval} /></label>
  </div>
  <div class="choices">
    <label class="toggle"><input type="checkbox" checked={axis.numbers ?? showNumbers} aria-label={dimension + ' Numbers'}
      on:change={e => axis.numbers = e.currentTarget.checked} />Numbers</label>
    <label class="toggle"><input type="checkbox" checked={axis.ticks ?? showNumbers} aria-label={dimension + ' Tick marks'}
      on:change={e => axis.ticks = e.currentTarget.checked} />Tick marks</label>
    {#if raman && dimension === 'X'}
      <label class="toggle"><input type="checkbox" bind:checked={reverse} />Reverse X</label>
    {/if}
  </div>
</fieldset>

<style>
  fieldset { min-width: 0; border: 0; border-top: 1px solid var(--color-border); padding: 12px 16px; display: grid; gap: 9px; }
  .header, .choices, .toggle, .title { display: flex; align-items: center; gap: 8px; }
  .choices { justify-content: space-between; flex-wrap: wrap; }
  .toggle { gap: 5px; white-space: nowrap; font-weight: 500; }
  .header .toggle { color: var(--color-text); font-weight: 600; font-size: 0.88rem; }
  .title { flex: 1; min-width: 0; gap: 0; padding-right: 6px; border-radius: 5px; border: 1px solid #cbd5e1; }
  .title span { color: #475569; font-size: 0.79rem; white-space: nowrap; }
  label { color: #475569; font-weight: 600; margin: 0; font-size: 0.8rem; }
  input { padding: 6px 7px; font-size: 0.84rem; width: 100%; min-width: 0; }
  input[type=text] { border: 0; }
  input::placeholder { color: #475569; opacity: 1; }
  input[type=checkbox] { width: 15px; height: 15px; padding: 0; accent-color: var(--color-primary); }
  input[type=number] { margin-top: 4px; }
  .bounds { display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); gap: 10px; }
</style>
