import type { ComparisonReference, ReferenceLevel } from './types';
import type { Baseline, Recipe, ReferenceSource, RowRequest, RowResult } from './compareTypes';
import type { Selection } from './compareSelection';

export interface ReferenceChoice {
  item: ComparisonReference;
  level: ReferenceLevel;
  baseline?: Baseline;
}

export const referenceLevels = {
  supplied:'As supplied', norm:'norm', base:'norm → base',
};

export function referenceRecipe({ item, level, baseline }:ReferenceChoice): Recipe {
  if (!item.available_levels.includes(level)) throw new Error('This level is unavailable for the selected reference.');
  const value: Recipe = {
    region:item.modality === 'raman' ? 'R1' : 'R123',
    level, despike_method:'none',
  };
  if (level === 'base') {
    const params = baseline ?? item.baseline_defaults;
    if (!params || item.modality !== 'raman') throw new Error('Baseline unavailable.');
    value.baseline = {
      method:params.method,lam:params.lam,max_iter:params.max_iter,
      ...(params.wavenumber_range ? { wavenumber_range:[...params.wavenumber_range] } : {}),
    };
  }
  return value;
}

export function referenceSelection(choice: ReferenceChoice): Selection {
  const { release_id,trace_revision_id,source_digest } = choice.item;
  return {
    source:{kind:'reference',release_id,trace_revision_id},
    recipe:referenceRecipe(choice),
    expectedSourceDigest:source_digest,
  };
}

export function verifyReference(source: ReferenceSource, result: RowResult) {
  const meta=result.reference;
  if (!meta || source.release_id !== meta.release_id || source.trace_revision_id !== meta.trace_revision_id
    || meta.source_digest !== result.source_digest || !meta.evidence.numeric_export || !meta.evidence.citation_export
    || result.fit || meta.point_count !== result.x.length || meta.point_count !== result.y.length) {
    throw new Error('Reference changed. Refresh the selection.');
  }
}

// Default library admission is one native read. A sample can run beside it.
export function batchSize(rows: Pick<RowRequest,'source'>[],index:number) {
  return rows[index].source.kind === 'reference' && rows[index+1]?.source.kind === 'reference' ? 1 : 2;
}

export function referenceKey(item: ComparisonReference) {
  return item.file_id+':'+item.trace_index;
}

export function referenceWarnings(results: RowResult[]) {
  if (!results.some(r => r.reference)) return [];
  const warnings = [];
  if (results.some(r => !r.reference)) warnings.push("Instrument settings and processing may differ from the sample's.");
  // A custom unit is compared as its source states it.
  const units = new Set(results.map(r => r.y_unit === 'other' ? 'other:'+r.reference?.y_unit : r.y_unit));
  if (units.size>1 || units.has('unknown')) warnings.push('Intensity units differ or are unstated.');
  const excitation = new Set(results.map(r => r.provenance.excitation_nm ?? null));
  if (excitation.has(null) || excitation.size>1) warnings.push('Excitation differs or is unstated.');
  const resolution = new Set(results.map(r => {
    const spec = r.axis.reported_resolution;
    return spec ? JSON.stringify([spec.value,spec.unit]) : null;
  }));
  if (resolution.has(null) || resolution.size>1) warnings.push('Resolution differs or is unstated.');
  return conciseWarnings([...warnings,...results.flatMap(r => r.reference ? r.warnings : [])]);
}

export function sourceCredits(items: ComparisonReference[]) {
  const credits = new Map<string, { source:ComparisonReference; labels:string[] }>();
  for (const item of items) {
    const key = JSON.stringify([item.citation_text, item.citation_doi, item.license_identifier,
      item.license_text, item.license_source]);
    const credit = credits.get(key) ?? { source:item, labels:[] as string[] };
    const label = [item.sample_name, item.instrument || 'Unstated', referenceKey(item)].join(' · ');
    if (!credit.labels.includes(label)) credit.labels.push(label);
    credits.set(key, credit);
  }
  return [...credits.values()];
}

// Keep the precise row disclosure where a general basis warning would repeat it.
export function conciseWarnings(warnings: string[]) {
  const details = new Set(warnings);
  if (details.has('Resolution unstated.')) details.delete('Resolution differs or is unstated.');
  if (details.has('Excitation unit unstated.') || details.has('Excitation unstated.')) {
    details.delete('Excitation differs or is unstated.');
  }
  if (details.has('Intensity unit unstated.')) details.delete('Intensity units differ or are unstated.');
  return [...details];
}
