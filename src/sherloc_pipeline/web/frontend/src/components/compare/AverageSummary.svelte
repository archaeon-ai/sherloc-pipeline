<script lang="ts">
  import type { RowResult } from '../../lib/compareTypes';

  export let result: Pick<RowResult, 'selection' | 'warnings'>;
  export let preview = false;
  $: selection = result.selection;
  $: average = selection?.average;
  $: count = selection?.n_used;
  $: cut = average?.cut_per_tail ?? 0;
  $: auto = average?.resolved_trim_pct == null ? 'Auto' : 'Auto (' + Number((average.resolved_trim_pct * 100).toFixed(4)) + '%)';
  $: zero = average?.requested_trim_pct === 0 && cut > 0;
</script>

{#if average && count}
  <div class="summary" class:notice={zero || count !== selection.n_requested || average.plain_mean_fallback}>
    <strong>{count} of {selection.n_requested} points</strong>
    <span> · LN {selection.stored_normalization ? 'stored' : selection.laser_normalized + '/' + count}</span>
    {#if selection.ml_covered != null}<span> · ML {selection.ml_covered}/{count}</span>{/if}
    {#if selection.omitted_indices?.length}
      <div>Omitted points {selection.omitted_indices.join(', ')}</div>
    {/if}
    {#if average.method === 'trim_mean'}
      <div>Trim per tail {average.requested_trim_pct == null ? auto : Number((average.requested_trim_pct * 100).toFixed(8)) + '%'}
        · {Number((average.effective_trim_pct_per_tail * 100).toFixed(4))}% effective</div>
      <div>{cut} {cut === 1 ? 'value' : 'values'} removed per tail · {count - 2 * cut} retained per channel</div>
      {#if zero && count === 3}
        <div>Even at 0%, only the median of 3 values remains at each channel.</div>
        <strong>Choose Mean to use all 3.</strong>
      {/if}
    {/if}
    {#if preview}
      {#each result.warnings as message}
        {#if !(zero && count === 3 && message.startsWith('Zero percent'))}
          <div class="warning">{message}</div>
        {/if}
      {/each}
    {/if}
  </div>
{/if}

<style>
  .summary { color: #475569; line-height: 1.6; font-size: 0.82rem; overflow-wrap: anywhere; }
  .notice { background: #fffbeb; border: 1px solid #fde68a; padding: 8px 10px; border-radius: 6px; }
  .warning, .notice strong { color: #92400e; }
</style>
