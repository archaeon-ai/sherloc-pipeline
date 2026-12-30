import type { FitParams, FitRequest, FitResponse, ProcessingStage } from './types';

// Step order and input routing of the Workbench processing chain
// (despike -> background -> baseline -> fit), kept free of component state.

export interface ChainState {
  rawIntensity: number[];
  // Client-side modz result (only ever set when despikeMethod === 'modz').
  afterDespikeIntensity: number[] | null;
  afterBgIntensity: number[] | null;
  afterBaselineIntensity: number[] | null;
  modzActive: boolean;
  bgEnabled: boolean;
  baselineEnabled: boolean;
}

// Compute what each step receives as input. The despike step only diverts
// the stream when modz is the active method AND it has produced a result.
// Each takes only the fields it reads, so a Svelte reactive call names exactly
// its own dependencies.
export function backgroundInput(s: Pick<ChainState, 'rawIntensity' | 'afterDespikeIntensity' | 'modzActive'>): number[] {
  return s.modzActive && s.afterDespikeIntensity ? s.afterDespikeIntensity : s.rawIntensity;
}

export function baselineInput(
  s: Pick<ChainState, 'rawIntensity' | 'afterDespikeIntensity' | 'afterBgIntensity' | 'modzActive' | 'bgEnabled'>,
): number[] {
  return s.bgEnabled && s.afterBgIntensity
    ? s.afterBgIntensity
    : s.modzActive && s.afterDespikeIntensity
      ? s.afterDespikeIntensity
      : s.rawIntensity;
}

export function fitInput(s: ChainState): number[] {
  return s.baselineEnabled && s.afterBaselineIntensity
    ? s.afterBaselineIntensity
    : s.bgEnabled && s.afterBgIntensity
      ? s.afterBgIntensity
      : s.modzActive && s.afterDespikeIntensity
        ? s.afterDespikeIntensity
        : s.rawIntensity;
}

// The fit input before the baseline step, which the hydration rising-baseline rule
// reads. null when no baseline step is applied: the fit input is then that row.
export function unbaselinedFitInput(s: ChainState): number[] | null {
  return s.baselineEnabled && s.afterBaselineIntensity ? baselineInput(s) : null;
}

export function currentStage(s: ChainState): ProcessingStage {
  // The "latest completed" stage
  if (s.afterBaselineIntensity && s.baselineEnabled) return 'baseline_corrected';
  if (s.afterBgIntensity && s.bgEnabled) return 'bg_subtracted';
  if (s.afterDespikeIntensity && s.modzActive) return 'despiked';
  return 'raw';
}

export function chainRecords(
  s: ChainState,
  despikeRecord: Record<string, unknown> | null,
  backgroundRecord: Record<string, unknown> | null,
  baselineRecord: Record<string, unknown> | null,
  fitRecord: Record<string, unknown> | null,
): Record<string, unknown>[] {
  return [
    s.modzActive && s.afterDespikeIntensity ? despikeRecord : null,
    s.bgEnabled && s.afterBgIntensity ? backgroundRecord : null,
    s.baselineEnabled && s.afterBaselineIntensity ? baselineRecord : null,
    fitRecord,
  ].filter((record): record is Record<string, unknown> => record != null);
}

export function despikeStepRecord(nSpikes: number, params: Record<string, unknown>): Record<string, unknown> {
  return {
    step: 'despike',
    method: 'modz',
    n_spikes: nSpikes,
    ...params,
  };
}

// Record the scale mode used for this request so undo restores it.
export function backgroundStepRecord(bgType: string, scaleUsed: number, scaleMode: 'auto' | 'manual'): Record<string, unknown> {
  return {
    step: 'bg_subtract',
    bg_type: bgType,
    scale_mode: scaleMode,
    scale_used: scaleUsed,
  };
}

export function baselineStepRecord(params: Record<string, unknown>): Record<string, unknown> {
  return {
    step: 'baseline',
    ...params,
  };
}

export type FitDomain = NonNullable<FitParams['domain']>;

export const domainDefaults: Record<FitDomain, { range: [number, number]; fwhm: [number, number]; snr: number; peaks: number; unit: string }> = {
  minerals:      { range: [700, 1200],   fwhm: [22, 90],   snr: 3.0,  peaks: 5, unit: 'cm⁻¹' },
  organics:      { range: [1250, 1850],  fwhm: [40, 200],  snr: 2.0,  peaks: 2, unit: 'cm⁻¹' },
  hydration:     { range: [2800, 3900],  fwhm: [50, 300],  snr: 2.0,  peaks: 2, unit: 'cm⁻¹' },
  fluorescence:  { range: [276, 357],    fwhm: [7, 35],    snr: 10.0, peaks: 4, unit: 'nm' },
};

export function buildFitParams(
  domain: FitDomain, settings: Omit<FitParams, 'domain'> = {},
): Required<FitParams> {
  const defaults = domainDefaults[domain];
  return {
    domain,
    wavenumber_range: [...(settings.wavenumber_range ?? defaults.range)],
    max_peaks: settings.max_peaks ?? defaults.peaks,
    min_snr: settings.min_snr ?? defaults.snr,
    fwhm_bounds: [...(settings.fwhm_bounds ?? defaults.fwhm)],
    model_selection: domain === 'fluorescence' || domain === 'hydration'
      ? 'aicc' : settings.model_selection ?? 'aicc',
  };
}

export function interactiveFitRequest(
  fitting: Required<FitParams>, wavenumber: number[], wavelength: number[] | null,
  intensity: number[], unbaselined: number[] | null, masked: number[] | null = null,
): FitRequest {
  // The baseline step has already supplied intensity. Only hydration
  // needs its earlier input to assess the rising-baseline rule.
  return {
    wavenumber: fitting.domain === 'fluorescence' && wavelength ? wavelength : wavenumber,
    intensity,
    ...(fitting.domain === 'hydration' && unbaselined ? { unbaselined_intensity: unbaselined } : {}),
    ...(fitting.domain === 'hydration' && masked != null ? { hydration_masked_positions: masked } : {}),
    params: { baseline: undefined, fitting },
  };
}

export function hydrationRefused(domain: FitDomain, result: FitResponse) {
  return domain === 'hydration' && result.hydration_batch_check?.rising_baseline.status === 'flagged';
}

export function fitCurve(result: Pick<FitResponse, 'corrected' | 'residual'>) {
  return result.corrected.map((value, i) => value - result.residual[i]);
}

export function fitDisplay(
  params: FitParams, posted: number[], corrected: number[], model: number[], line: number[],
) {
  const fitRange = params.wavenumber_range as [number, number];
  const hydration = params.domain === 'hydration';
  return {
    intensity: hydration ? posted : corrected,
    artifacts: {
      ...(hydration ? { baseline: line, baselineRange: fitRange } : {}),
      fitCurve: hydration ? model.map((v, i) => v + line[i]) : model,
      fitRange,
      fitRangeUnit: params.domain === 'fluorescence' ? 'nm' : 'cm-1',
    },
  };
}
