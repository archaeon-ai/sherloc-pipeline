<script lang="ts">
  import { styleOf, unitLabel } from '../../lib/compareFormat';
  import type { Geometry } from '../../lib/compareDisplay';
  import type { ComparisonRow } from '../../lib/compareTypes';

  export let rows: ComparisonRow[];
  export let geometry: Geometry;
  $: content = geometry.options.legend_content ?? 'auto';
  $: numbers = content === 'numbers' || (rows.length > 6 && content === 'auto');
  $: fitCount = rows.filter(r => r.result.fit_y).length;
</script>

<div class="key" class:right={geometry.options.legend_position === 'right'}>
  {#each rows as row,i (row.request.row_id)}
    {@const style = styleOf(row,geometry.mode)}
    {@const domain = row.result.fit?.request.fitting.domain ?? ''}
    <div class="group">
      <div class="entry">
        <svg width="30" height="10" aria-hidden="true">
          <line y1="5" x2="30" y2="5" stroke={style.color} stroke-width={style.width} stroke-dasharray={style.dash} />
        </svg>
        <span>
          {#if numbers || rows.length >= 3}{i+1} {/if}
          {#if !numbers}
            {geometry.labels[i]}
            {#if !geometry.comparable} ({unitLabel(row.result)}){/if}
          {/if}
          {#if content === 'names_and_path'}<small>{row.result.path.join(' → ')}</small>{/if}
        </span>
      </div>
      {#if row.result.fit_y}
        <div class="entry">
          <svg width="30" height="10" aria-hidden="true"><line y1="5" x2="30" y2="5" stroke="#1E293B" stroke-width="1.5" stroke-dasharray="4.5,2.7" /></svg>
          <span>{fitCount>1 ? (i+1)+'  ' : ''}{domain.charAt(0).toUpperCase()+domain.slice(1)} fit</span>
        </div>
      {/if}
    </div>
  {/each}
</div>

<style>
  .key, .group, .entry { display: flex; align-items: flex-start; }
  .key, .group { justify-content: center; flex-wrap: wrap; gap: 8px 18px; }
  .group { min-width: 0; }
  .key { padding: 12px 18px 18px; font-size: 0.81rem; line-height: 1.45; }
  .entry { gap: 6px; overflow-wrap: anywhere; max-width: 100%; }
  .entry svg { flex: none; margin-top: 4px; }
  small { display: block; font-size: 0.78rem; color: #475569; }
  .right { flex-direction: column; align-items: flex-start; padding: 14px 14px 14px 0; }
  .right .group { display: grid; grid-template-columns: minmax(0,1fr); width: 100%; justify-content: start; }
</style>
