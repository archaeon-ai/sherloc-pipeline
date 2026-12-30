<script lang="ts">
  import { formatValue } from '../../lib/compareDisplay';
  import type { RowResult } from '../../lib/compareTypes';
  import type { ComparisonReference } from '../../lib/types';

  export let item: ComparisonReference;
  export let axis: RowResult['axis'] | undefined = undefined;
  $: evidence = item.evidence;
  $: raman = item.modality === 'raman';
  $: role = item.column_role === 'source_mean' ? 'Mean' : 'Individual';
  $: resolution = evidence.resolution;
</script>

<div class="details">
  <dl>
    <dt>Sample</dt><dd>{item.sample_name}{#if evidence.formula} · {evidence.formula}{/if}{#if item.sample_form} · {item.sample_form}{/if}</dd>
    <dt>Instrument</dt><dd>{item.instrument || 'Unstated'}{#if evidence.institution} · {evidence.institution}{/if}</dd>
    <dt>Source</dt>
    <dd>{raman ? 'Raman' : 'Fluorescence'} · {evidence.processing_field || role}
      {#if evidence.acquisition}<span>{evidence.acquisition}</span>{/if}
    </dd>
    <dt>Record</dt><dd class="mono">{item.record_id} · {item.file_id}:{item.trace_index}</dd>
    <dt>Axes</dt>
    <dd>{raman ? 'Raman shift (cm⁻¹)' : 'Wavelength (nm)'} · Intensity ({item.y_unit || 'unit unstated'})
      <span>{item.x_evidence}{#if evidence.y_evidence} · {evidence.y_evidence}{/if}</span>
    </dd>
    <dt>Sampling</dt>
    <dd>{item.point_count} values
      {#if !axis || axis.repeated_adjacent} · Repeated positions retained{/if}
      {#if axis?.median_spacing != null}<span>Median step · {formatValue(axis.median_spacing)} {raman ? 'cm⁻¹' : 'nm'}</span>{/if}
    </dd>
    <dt>Resolution</dt><dd>{resolution ? resolution.value+' '+resolution.unit : 'Unstated'}</dd>
    <dt>Excitation</dt>
    <dd>
      {#if item.excitation_value == null}Unstated
      {:else}{item.excitation_value}{item.excitation_unit ? ' '+item.excitation_unit : ' · Unit unstated'}{/if}
    </dd>
    <dt>Quality</dt><dd>{evidence.saturated === false ? 'Passed saturation screen' : 'Unstated'}</dd>
    <dt>Processing</dt>
    <dd>As supplied · {item.source_processing_state === 'baseline_corrected' || evidence.baseline_removed === true
        ? 'Baseline corrected' : evidence.baseline_removed === false && evidence.baseline_evidence
          ? evidence.baseline_evidence : item.source_processing_state === 'unprocessed' ? 'Unprocessed' : 'Baseline correction unknown'}
      {#if item.source_processing_evidence && item.source_processing_evidence !== evidence.baseline_evidence}
        <span>{item.source_processing_evidence}</span>
      {/if}
      {#if evidence.normalization_basis}<span>{evidence.normalization_basis}</span>{/if}
    </dd>
  </dl>
  <div class="credit">
    {#if item.citation_text}<p>{item.citation_text}</p>{/if}
    {#if item.citation_doi && !item.citation_text?.includes(item.citation_doi)}<p class="mono">{item.citation_doi}</p>{/if}
    <p>License · {item.license_identifier || item.license_text} · {item.license_source}</p>
  </div>
</div>

<style>
  .details { padding: 16px; color: #475569; font-size: 0.86rem; overflow-wrap: anywhere; }
  dl { display: grid; grid-template-columns: 112px minmax(0,1fr); gap: 9px 16px; }
  dd { color: var(--color-text); }
  span { display: block; color: #475569; font-size: 0.81rem; margin-top: 4px; }
  .mono { font-family: var(--font-mono); }
  .credit { border-top: 1px solid var(--color-border); margin-top: 14px; padding-top: 10px; font-size: 0.82rem; line-height: 1.5; }
  p + p { margin-top: 5px; }
  @media(max-width: 600px) {
    .details { padding: 12px; }
    dl { grid-template-columns: 85px minmax(0,1fr); gap: 8px; }
  }
</style>
