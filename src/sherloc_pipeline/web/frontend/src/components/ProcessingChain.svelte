<script lang="ts">
  import { createEventDispatcher } from 'svelte';
  import type {
    ProcessingSnapshot,
    ProcessingStage,
    Peak,
    BaselineParams,
    DespikeParams,
    DespikeMethod,
    FitParams,
    FitProvenance,
  } from '../lib/types';
  import {
    backgroundInput,
    backgroundStepRecord,
    baselineInput,
    unbaselinedFitInput,
    baselineStepRecord,
    chainRecords,
    currentStage,
    despikeStepRecord,
    fitInput,
  } from '../lib/processingChainRun';
  import type { ChainState } from '../lib/processingChainRun';
  import DespikeStep from './DespikeStep.svelte';
  import BackgroundStep from './BackgroundStep.svelte';
  import BaselineStep from './BaselineStep.svelte';
  import RamanFitStep from './RamanFitStep.svelte';

  export let wavenumber: number[] = [];
  export let wavelength: number[] | null = null;
  export let intensity: number[] = [];
  export let inputToken: number = 0;
  export let scanPpp: number = 1;
  export let isAverageMode: boolean = true;
  export let isSinglePoint: boolean = false;
  export let onRegionSwitch: ((region: string) => void) | null = null;
  export let visibleRange: [number, number] | null = null;
  // Fit domain to start in (from a viewer link).
  export let initialDomain: string | null = null;

  // --- Despike method selector (issue #6) ---
  // The method is owned by the workbench (it owns the fetch); the chain only
  // threads it down to DespikeStep and routes the chain input accordingly.
  //   - 'none' / 'ml' : the `intensity` prop IS the chain input as-fetched.
  //                     For 'ml' that fetched array is already server-despiked,
  //                     so the chain's despike step is a pass-through and
  //                     downstream steps operate on the (despiked) fetch.
  //   - 'modz'        : `intensity` is raw; the client-side modz compute runs
  //                     in DespikeStep and its result feeds downstream.
  export let despikeMethod: DespikeMethod = 'none';
  export let mlMaskCount: number = 0;
  export let region: string = 'R1';
  // ML provenance from the latest fetch (only meaningful when method==='ml').
  export let mlApplied: boolean = false;
  export let mlMethodLabel: string | null = null;
  export let mlNMaskedChannels: number = 0;
  export let mlMissingRegions: string[] = [];
  // True when ML is active on an aggregate (average/subset) view (issue #12).
  // The union mask spans many contributing points, so on-trace markers are
  // misleading and suppressed; DespikeStep shows the aggregate-count copy
  // instead of per-position provenance. Owned by the Workbench (it owns the
  // selection mode) and threaded down purely for the provenance display.
  export let mlAggregateView: boolean = false;

  const dispatch = createEventDispatcher<{
    stateUpdate: ProcessingSnapshot;
    // Bubbles a user despike-method change up to the workbench, which decides
    // whether a refetch is required (crossing the ML boundary) and resets.
    despikeMethodChange: { method: DespikeMethod };
  }>();

  // Step enable states. baselineEnabled defaults to false so the checkbox
  // accurately reflects "no baseline applied yet" on initial mount; checking
  // the box triggers applyBaseline() via BaselineStep's toggle handler.
  let bgEnabled = false;
  let baselineEnabled = false;
  // bgType is owned here (not in BackgroundStep) so the reactive reset block
  // below can clear it back to 'none' when raw spectrum input changes.
  let bgType: 'none' | 'as' | 'fs' = 'none';

  // Generation counter bumped on every raw-input change. Child steps
  // (DespikeStep, BaselineStep, BackgroundStep) capture the current
  // generation when they kick off an async POST and check it before
  // dispatching the apply event — guards against stale responses from a
  // request that started before a point/modality switch landing after the
  // reset and clobbering the now-raw spectrum state. For despike, the
  // generation also rides in the apply payload and onDespikeApply enforces
  // the match chain-side (PR #7 review F4).
  let inputGeneration = 0;
  // Keep the token with the raw arrays until their reset runs; props can lead it.
  let rawInputToken = 0;

  // Track output at each stage so downstream steps get correct input
  let rawWavenumber: number[] = [];
  let rawIntensity: number[] = [];
  // Client-side modz result (only ever set when despikeMethod === 'modz').
  let afterDespikeIntensity: number[] | null = null;
  let afterBgIntensity: number[] | null = null;
  let afterBaselineIntensity: number[] | null = null;

  // Artifacts accumulated through the chain
  let spikeMask: boolean[] | undefined;
  let background: number[] | undefined;
  let backgroundScaled: number[] | undefined;
  let baseline: number[] | undefined;
  let appliedBaselineRange: [number, number] | undefined;

  let despikeRecord: Record<string, unknown> | null = null;
  let backgroundRecord: Record<string, unknown> | null = null;
  let baselineRecord: Record<string, unknown> | null = null;

  let despikeStep: DespikeStep;

  // Whether the client-side modz compute is the active despike. ML and none
  // both leave the chain's despike step a pass-through — for ML the fetched
  // `intensity` is already despiked, for none it is raw. This is the routing
  // half of the no-double-despike invariant: `afterDespikeIntensity` is only
  // consulted (and only populated) when method === 'modz'.
  $: modzActive = despikeMethod === 'modz';

  // All resets are funnelled through this function so Svelte 4's reactive
  // dependency tracker does NOT see the writes as reads (FRONTEND_HAZARDS H1).
  function applyRawInputReset(w: number[], i: number[], token: number): void {
    rawInputToken = token;
    despikeRecord = null;
    backgroundRecord = null;
    baselineRecord = null;
    rawWavenumber = w;
    rawIntensity = i;
    afterDespikeIntensity = null;
    afterBgIntensity = null;
    afterBaselineIntensity = null;
    spikeMask = undefined;
    background = undefined;
    backgroundScaled = undefined;
    baseline = undefined;
    appliedBaselineRange = undefined;
    baselineEnabled = false;
    bgEnabled = false;
    bgType = 'none';
    // Clear the modz step's local indicator (named call, not a reactive write).
    if (despikeStep) despikeStep.resetModzIndicator();
    // Bump generation last so any in-flight apply request started under
    // the prior generation will be ignored when it returns.
    inputGeneration += 1;
    // If modz is the active method, kick off the client compute against the
    // freshly-arrived raw input. (ML/none need no compute — the fetch is the
    // chain input.) Defer to a microtask so DespikeStep has the new props.
    if (despikeMethod === 'modz') {
      queueMicrotask(() => {
        if (despikeStep) despikeStep.runModz();
      });
    }
  }

  // Update raw input when props change (point switch, modality change that
  // forces region reload, ML/none/modz refetch, etc.). Only wavenumber +
  // intensity and their snapshot token are tracked — writes hide in the helper.
  $: applyRawInputReset(wavenumber, intensity, inputToken);

  // Event handlers read the current chain state after their own assignments.
  function chainNow(): ChainState {
    return {
      rawIntensity, afterDespikeIntensity, afterBgIntensity, afterBaselineIntensity,
      modzActive, bgEnabled, baselineEnabled,
    };
  }

  // Compute what each step receives as input (lib/processingChainRun.ts). Each
  // reactive call lists exactly the fields its input depends on.
  $: despikeInput = rawIntensity;
  $: bgInput = backgroundInput({ rawIntensity, afterDespikeIntensity, modzActive });
  $: baselineStepInput = baselineInput({ rawIntensity, afterDespikeIntensity, afterBgIntensity, modzActive, bgEnabled });
  $: fitStepUnbaselined = unbaselinedFitInput({
    rawIntensity, afterDespikeIntensity, afterBgIntensity, afterBaselineIntensity,
    modzActive, bgEnabled, baselineEnabled,
  });
  $: fitStepInput = fitInput({
    rawIntensity, afterDespikeIntensity, afterBgIntensity, afterBaselineIntensity,
    modzActive, bgEnabled, baselineEnabled,
  });

  function computeCurrentStage(): ProcessingStage {
    return currentStage(chainNow());
  }

  function emitState(
    stage: ProcessingStage,
    outputIntensity: number[],
    extraArtifacts?: Record<string, unknown>,
    stepParams?: Record<string, unknown>,
  ) {
    if (stepParams) {
      if (stage === 'despiked') despikeRecord = stepParams;
      if (stage === 'bg_subtracted') backgroundRecord = stepParams;
      if (stage === 'baseline_corrected') baselineRecord = stepParams;
    }
    const processingChain = chainRecords(chainNow(), despikeRecord, backgroundRecord, baselineRecord,
      stage === 'raman_fitted' ? stepParams ?? null : null);
    const snapshot: ProcessingSnapshot = {
      inputToken: rawInputToken,
      stage,
      processingChain,
      raman: { wavenumber: rawWavenumber, intensity: outputIntensity },
      params: stepParams ?? {},
      artifacts: {
        spikeMask,
        baseline,
        baselineRange: appliedBaselineRange,
        background,
        backgroundScaled,
        ...(extraArtifacts as Record<string, unknown> | undefined),
      },
    };
    dispatch('stateUpdate', snapshot);
  }

  // --- Step handlers ---

  // Client-side modz result. Only ever fires when method === 'modz' (the step
  // hard-gates its compute), so this can never double-apply over an ML fetch.
  // The generation echo is the authoritative staleness check (PR #7 review
  // F4): a result computed from a previous input generation — e.g. a slow
  // POST from before a point switch — is rejected even though modz is still
  // the active method.
  function onDespikeApply(e: CustomEvent<{ despiked: number[]; spikeMask: boolean[]; nSpikes: number; params: DespikeParams; generation: number }>) {
    if (!modzActive) return; // defensive: ignore a late result after a switch
    if (e.detail.generation !== inputGeneration) return; // stale input (F4)
    afterDespikeIntensity = e.detail.despiked;
    spikeMask = e.detail.spikeMask;
    // Downstream steps need to re-run; reset their results since input changed.
    afterBgIntensity = null;
    afterBaselineIntensity = null;
    emitState('despiked', e.detail.despiked, undefined,
      despikeStepRecord(e.detail.nSpikes, e.detail.params as Record<string, unknown>));
  }

  // User picked a despike method in the step. Bubble to the workbench, which
  // owns the fetch + decides on a refetch. Locally, clear any modz-only chain
  // state so leaving modz can't strand an old client-despiked array, and emit
  // a fresh raw stage so the view returns to the fetched array immediately.
  function onDespikeMethodChange(e: CustomEvent<{ method: DespikeMethod; prev: DespikeMethod }>) {
    afterDespikeIntensity = null;
    spikeMask = undefined;
    afterBgIntensity = null;
    afterBaselineIntensity = null;
    bgEnabled = false;
    baselineEnabled = false;
    bgType = 'none';
    emitState('raw', rawIntensity);
    dispatch('despikeMethodChange', { method: e.detail.method });
    // none→modz causes no refetch (both fetch raw), so applyRawInputReset
    // never fires and nothing else would kick the client compute — kick it
    // here (PR #7 review F1). ml→modz is deliberately EXCLUDED: that crossing
    // refetches (the current array is the stale ML-despiked one), and
    // applyRawInputReset kicks runModz once the raw fetch lands. Deferred to
    // a microtask (same pattern as applyRawInputReset) so the workbench's
    // synchronous method update has flushed before the compute dispatches.
    if (e.detail.method === 'modz' && e.detail.prev !== 'ml') {
      queueMicrotask(() => {
        if (despikeStep) despikeStep.runModz();
      });
    }
  }

  function onBgApply(e: CustomEvent<{ subtracted: number[]; backgroundScaled: number[]; scaleUsed: number; scaleMode: 'auto' | 'manual'; bgType: string; inputIntensity: number[] }>) {
    const input = backgroundInput(chainNow());
    if (!bgEnabled || e.detail.inputIntensity !== input) return;
    afterBgIntensity = e.detail.subtracted;
    backgroundScaled = e.detail.backgroundScaled;
    // Reset downstream
    afterBaselineIntensity = null;
    emitState('bg_subtracted', e.detail.subtracted, undefined,
      backgroundStepRecord(e.detail.bgType, e.detail.scaleUsed, e.detail.scaleMode));
  }

  function onBgToggle(e: CustomEvent<{ enabled: boolean }>) {
    bgEnabled = e.detail.enabled;
    if (!bgEnabled) {
      afterBgIntensity = null;
      backgroundScaled = undefined;
      background = undefined;
      afterBaselineIntensity = null;
      const stage = computeCurrentStage();
      const output = backgroundInput(chainNow());
      emitState(stage, output);
    }
  }

  function onBaselineApply(e: CustomEvent<{ corrected: number[]; baseline: number[]; params: BaselineParams; inputIntensity: number[] }>) {
    const input = baselineInput(chainNow());
    if (!baselineEnabled || e.detail.inputIntensity !== input) return;
    afterBaselineIntensity = e.detail.corrected;
    baseline = e.detail.baseline;
    appliedBaselineRange = e.detail.params.wavenumber_range;
    emitState('baseline_corrected', e.detail.corrected, undefined,
      baselineStepRecord(e.detail.params as Record<string, unknown>));
  }

  function onBaselineToggle(e: CustomEvent<{ enabled: boolean }>) {
    baselineEnabled = e.detail.enabled;
    if (!baselineEnabled) {
      afterBaselineIntensity = null;
      baseline = undefined;
      appliedBaselineRange = undefined;
      const stage = computeCurrentStage();
      const output = baselineInput(chainNow());
      emitState(stage, output);
    }
  }

  function onFitApply(e: CustomEvent<{
    peaks: Peak[];
    fitCurve: number[];
    residual: number[];
    corrected: number[];
    baseline: number[];
    rSquared: number | null;
    modelSelectionMethod: string;
    fitWavenumber: number[];
    params: FitParams;
    provenance: FitProvenance;
    generation: number;
    inputIntensity: number[];
  }>) {
    const d = e.detail;
    if (d.generation !== inputGeneration) return;
    const input = fitInput(chainNow());
    if (d.inputIntensity !== input) return;
    // The hydration fit models Gaussians plus a straight line over the fit range,
    // as the batch does, and subtracts nothing. Draw it that way: the spectrum as
    // posted, the fitted line as the baseline over the fit range, and line plus
    // Gaussians as the fit. The server returns the line as `baseline` and the
    // posted row minus the line as `corrected`, so neither is drawn subtracted.
    const hydration = d.params.domain === 'hydration';
    const fitRange = d.params.wavenumber_range as [number, number];
    const fitBaseline = hydration ? { baseline: d.baseline, baselineRange: fitRange } : {};
    emitState(
      'raman_fitted',
      hydration ? d.inputIntensity : d.corrected,
      {
        ...fitBaseline,
        fitCurve: hydration ? d.fitCurve.map((v, i) => v + d.baseline[i]) : d.fitCurve,
        peaks: d.peaks,
        residual: d.residual,
        rSquared: d.rSquared,
        modelSelectionMethod: d.modelSelectionMethod,
        fitRange: d.params.wavenumber_range as [number, number],
        fitRangeUnit: d.params.domain === 'fluorescence' ? 'nm' : 'cm-1',
      },
      {
        step: 'raman_fit',
        r_squared: d.rSquared,
        model_selection_method: d.modelSelectionMethod,
        n_peaks: d.peaks.length,
        provenance: d.provenance,
        ...(d.params as Record<string, unknown>),
      },
    );
  }
</script>

<div class="chain-container">
  <DespikeStep
    bind:this={despikeStep}
    wavenumber={rawWavenumber}
    intensity={despikeInput}
    method={despikeMethod}
    {mlMaskCount}
    {region}
    {mlApplied}
    {mlMethodLabel}
    {mlNMaskedChannels}
    {mlMissingRegions}
    {mlAggregateView}
    {inputGeneration}
    on:apply={onDespikeApply}
    on:methodChange={onDespikeMethodChange}
  />

  <BackgroundStep
    wavenumber={rawWavenumber}
    intensity={bgInput}
    {scanPpp}
    {isSinglePoint}
    bind:bgType
    {inputGeneration}
    on:apply={onBgApply}
    on:toggle={onBgToggle}
  />

  <BaselineStep
    wavenumber={rawWavenumber}
    intensity={baselineStepInput}
    enabled={baselineEnabled}
    {inputGeneration}
    {visibleRange}
    on:apply={onBaselineApply}
    on:toggle={onBaselineToggle}
  />

  <RamanFitStep
    wavenumber={rawWavenumber}
    {wavelength}
    intensity={fitStepInput}
    unbaselinedIntensity={fitStepUnbaselined}
    {initialDomain}
    {onRegionSwitch}
    {inputGeneration}
    on:apply={onFitApply}
  />
</div>

<style>
  .chain-container {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
</style>
