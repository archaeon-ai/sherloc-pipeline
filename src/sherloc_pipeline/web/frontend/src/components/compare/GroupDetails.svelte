<script lang="ts">
  import type { RowResult } from '../../lib/compareTypes';
  import { groupMethod, methodLabels } from '../../lib/compareGroups';

  export let info: RowResult['selection'];
  export let compact = false;
  $: exposure = info.exposure;
</script>

{#if info.members && exposure}
  <div class="details">
    <strong>{groupMethod(info)}</strong>
    {#if !compact}
      <table>
        <thead><tr><th>Sol</th><th>Scan</th><th>Points</th><th>Shots/point</th></tr></thead>
        <tbody>
          {#each info.members as member, index}
            <tr>
              <td>{member.sol}</td><td>{member.scan_name}</td>
              <td>{member.n_used}{member.n_used !== member.n_requested ? '/' + member.n_requested : ''}</td>
              <td>{member.shots_per_point ?? '—'}</td>
            </tr>
            {#if member.average || member.omitted_indices.length}
              <tr class="method">
                <td colspan="4">
                  {#if member.average}
                    {methodLabels[member.average.method]}
                    {#if member.average.method === 'trim_mean'}
                      · {member.average.requested_trim_pct == null ? 'Auto' : +(100*member.average.requested_trim_pct).toFixed(6) + '%'}
                      · {member.average.cut_per_tail} per tail
                      {#if member.average.plain_mean_fallback} · Mean used{/if}
                    {/if}
                    · Weight {exposure.weights[index]}/{exposure.weights.reduce((sum, n) => sum + n, 0)}
                  {/if}
                  {#if member.omitted_indices.length} Omitted points {member.omitted_indices.join(', ')}{/if}
                </td>
              </tr>
            {/if}
          {/each}
        </tbody>
      </table>
    {/if}
    <div>
      {info.n_used} of {info.n_requested} points ·
      {#if exposure.weight_basis === 'shots'}Weighted by shots
      {:else if exposure.unit === 'point'}Each point counts once
      {:else}Each scan counts once{/if}
    </div>
    {#if exposure.mixed}
      <div>Per shot · Reference count {exposure.reference_count} shots per point</div>
    {/if}
    {#if info.average?.method === 'trim_mean'}
      <div>Trim per tail · {info.average.cut_per_tail} removed · {(info.n_used ?? 0) - 2 * info.average.cut_per_tail} retained</div>
    {/if}
    {#if info.noise_check && info.noise_check.exceeds_noise !== null}
      {@const check = info.noise_check}
      <div class:warning={check.exceeds_noise}>
        RMS difference {check.rms_difference?.toPrecision(3)} · Noise {check.noise_std?.toPrecision(3)}
      </div>
    {/if}
  </div>
{/if}

<style>
  .details { color: #475569; display: grid; gap: 5px; font-size: 0.82rem; overflow-wrap: anywhere; }
  strong { color: var(--color-text); }
  table { font-size: 0.8rem; }
  th, td { padding: 5px 3px; overflow-wrap: anywhere; border-bottom: 1px solid var(--color-border); }
  th { text-transform: none; letter-spacing: normal; }
  th:nth-last-child(-n+2), td:nth-last-child(-n+2) { text-align: right; }
  .method td { text-align: left; padding-left: 12px; background: #f8fafc; }
  .warning { color: #92400e; }
</style>
