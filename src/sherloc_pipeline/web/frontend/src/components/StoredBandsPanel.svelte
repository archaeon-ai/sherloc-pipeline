<script lang="ts">
  import { getStoredBands, ApiError } from '../lib/api';
  import type { StoredBand, StoredBandsResponse } from '../lib/types';
  import { STORED_BAND_RANGE, storedBandLine, storedBandsCurve } from '../lib/batchCheck';
  import { LINK_DOMAINS, isLinkDomain } from '../lib/scanLink';

  export let scanId: string;
  // The committed single point (null on an average or subset view).
  export let pointIdx: number | null = null;
  export let wavenumber: number[] = [];
  export let intensity: number[] = [];
  // Domain named by a viewer link: drawn first.
  export let linkDomain: string | null = null;
  // Out: the curve to draw on the spectrum and its legend label.
  export let curve: (number | null)[] | null = null;
  export let curveLabel = 'stored bands';

  let response: StoredBandsResponse | null = null;
  let error = '';
  let loading = false;
  let requestGen = 0;
  let drawDomain: string = isLinkDomain(linkDomain ?? undefined) ? (linkDomain as string) : 'none';

  $: load(scanId, pointIdx);

  async function load(id: string, idx: number | null) {
    const gen = ++requestGen;
    response = null;
    error = '';
    if (idx === null) return;
    loading = true;
    try {
      const res = await getStoredBands(id, idx);
      if (gen !== requestGen) return;
      response = res;
    } catch (e) {
      if (gen !== requestGen) return;
      error = e instanceof ApiError ? e.message : 'Could not load the stored bands';
    } finally {
      if (gen === requestGen) loading = false;
    }
  }

  function bandsOf(domain: string, res: StoredBandsResponse | null): StoredBand[] {
    return res ? res.bands.filter((b) => b.fit_modality === domain) : [];
  }

  $: curve = response && drawDomain !== 'none'
    ? storedBandsCurve(wavenumber, intensity, bandsOf(drawDomain, response), STORED_BAND_RANGE[drawDomain])
    : null;
  $: curveLabel = `stored ${drawDomain} bands`;
</script>

{#if pointIdx !== null}
  <div class="card stored-bands" data-testid="stored-bands-panel">
    <div class="card-header">Stored bands at point {pointIdx}</div>
    <div class="card-body">
      {#if loading}
        <div class="muted">Loading the stored bands...</div>
      {:else if error}
        <div class="step-error">{error}</div>
      {:else if response}
        <div class="draw-row">
          <label for="sb-draw">Draw on the spectrum</label>
          <select id="sb-draw" bind:value={drawDomain}>
            <option value="none">none</option>
            {#each LINK_DOMAINS as d}
              <option value={d}>{d}</option>
            {/each}
          </select>
        </div>
        {#each LINK_DOMAINS as d}
          {@const rows = bandsOf(d, response)}
          <div class="domain">
            <div class="domain-title">{d}: {rows.length} stored band{rows.length === 1 ? '' : 's'}</div>
            {#if rows.length}
              <ul>
                {#each rows as b}
                  <li class="mono">{storedBandLine(b)}</li>
                {/each}
              </ul>
            {/if}
          </div>
        {/each}
        <div class="muted note">{response.note}</div>
        {#if response.unavailable_fields?.length}
          <div class="muted note" data-testid="stored-bands-unavailable">
            This database does not record {response.unavailable_fields.join(', ')}; they are not shown.
          </div>
        {/if}
        <div class="muted note">
          Stored bands are drawn as the stored Gaussians plus a straight line fitted to the spectrum
          minus those bands over the domain's fit range. For hydration that is the batch's own model;
          the batch fitted minerals and organics above an asPLS baseline, so their drawn level is
          approximate while their centers and widths are as stored. The drawing matches the batch's
          row only on the ML-despiked spectrum with no other processing step.
        </div>
      {/if}
    </div>
  </div>
{/if}

<style>
  .stored-bands {
    margin-top: 16px;
    font-size: 0.8rem;
  }

  .draw-row {
    display: flex;
    gap: 8px;
    align-items: center;
    margin-bottom: 8px;
  }

  .domain {
    margin-top: 6px;
  }

  .domain-title {
    font-weight: 600;
  }

  .domain ul {
    margin: 2px 0;
    padding-left: 16px;
  }

  .muted {
    color: var(--color-text-secondary);
  }

  .note {
    margin-top: 6px;
  }

  .step-error {
    background: var(--color-error-light);
    color: var(--color-error);
    padding: 6px 10px;
    border-radius: var(--radius-sm);
  }
</style>
