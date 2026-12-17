// Regression coverage for issue #34 — Workbench Baseline checkbox and
// Background selector must follow applied spectrum state, not last user
// intent. These tests cover that behavior; a stale-async generation
// guard (exercised by the fourth test below) prevents an out-of-order
// async result from stomping applied state.
//
// Scope: integration over ProcessingChain + its BaselineStep and
// BackgroundStep children. The bug is parent/child reactive-flow, so a
// pure unit test on either child alone wouldn't catch the regression.

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, fireEvent, waitFor } from '@testing-library/svelte';
import { tick } from 'svelte';
import ProcessingChain from './ProcessingChain.svelte';
import FittingWorkspace from './FittingWorkspace.svelte';
import * as api from '../lib/api';
import type { BackgroundResponse, DespikeResponse, FitResponse } from '../lib/types';

const WAVENUMBER_A = [800, 900, 1000, 1100, 1200];
const INTENSITY_A = [10, 12, 15, 13, 11];
const WAVENUMBER_B = [810, 910, 1010, 1110, 1210];
const INTENSITY_B = [9, 11, 14, 12, 10];

// Find the BaselineStep header checkbox. As of issue #6 the DespikeStep no
// longer renders a `.step-toggle` checkbox (it is a None|ML|modz method
// selector built from radios), and BackgroundStep uses radios for bgType, so
// BaselineStep is the only step contributing a `.step-toggle` checkbox.
// Locate it by its step card to stay robust against future step changes.
function getBaselineCheckbox(container: HTMLElement): HTMLInputElement {
  const card = getStepCard(container, '3. Baseline');
  const cb = card.querySelector<HTMLInputElement>(
    '.step-toggle input[type="checkbox"]',
  );
  expect(cb, 'no baseline checkbox in the "3. Baseline" step card').not.toBeNull();
  return cb as HTMLInputElement;
}

// Locate a step card by its title text ("1. Despike", "2. Background", etc.).
function getStepCard(container: HTMLElement, title: string): HTMLElement {
  const titles = Array.from(container.querySelectorAll<HTMLElement>('.step-title'));
  const match = titles.find((t) => t.textContent?.trim() === title);
  expect(match, `no step card titled "${title}"`).toBeDefined();
  return match!.closest('.step-card') as HTMLElement;
}

// BackgroundStep's body (including the radios) only renders when
// `!collapsed`. Click the header to expand before reaching for radios.
async function expandBackgroundPanel(container: HTMLElement): Promise<void> {
  const card = getStepCard(container, '2. Background');
  const header = card.querySelector<HTMLButtonElement>('.step-header')!;
  await fireEvent.click(header);
  await tick();
}

function getBgRadio(container: HTMLElement, value: 'none' | 'as' | 'fs'): HTMLInputElement {
  const card = getStepCard(container, '2. Background');
  const radio = card.querySelector<HTMLInputElement>(
    `input[type="radio"][value="${value}"]`,
  );
  expect(radio, `no bg radio for value=${value}`).not.toBeNull();
  return radio as HTMLInputElement;
}

// The header's blue indicator dot is visible regardless of collapsed
// state; useful for asserting "bg is armed / disarmed" without expanding.
function bgIndicatorActive(container: HTMLElement): boolean {
  const card = getStepCard(container, '2. Background');
  const dot = card.querySelector('.step-indicator');
  return dot?.classList.contains('active') ?? false;
}

beforeEach(() => {
  vi.restoreAllMocks();
});

describe('ProcessingChain — UI state tracks applied spectrum state (issue #34)', () => {
  it.each(['baseline', 'background'])('drops a pending %s response after that stage is disabled', async step => {
    let resolveProcessing = () => {};
    if (step === 'baseline') {
      vi.spyOn(api, 'postBaseline').mockReturnValue(new Promise(resolve => {
        resolveProcessing = () => resolve({ schema_version: '1', raw: INTENSITY_A, wavenumber: WAVENUMBER_A,
          corrected: [1, 2, 3, 4, 5], baseline: [9, 10, 12, 9, 6],
          params_used: { method: 'aspls', lam: 123, max_iter: 2 } });
      }));
    } else {
      vi.spyOn(api, 'postBackground').mockReturnValue(new Promise(resolve => {
        resolveProcessing = () => resolve({ schema_version: '1', subtracted: [1, 2, 3, 4, 5],
          background_scaled: [9, 10, 12, 9, 6], scale_used: 1, bg_type: 'as' });
      }));
    }
    const stateUpdate = vi.fn();
    const { container, component } = render(ProcessingChain, {
      props: { wavenumber: WAVENUMBER_A, intensity: INTENSITY_A },
    });
    component.$on('stateUpdate', e => stateUpdate(e.detail));
    if (step === 'baseline') {
      await fireEvent.click(getBaselineCheckbox(container));
      await fireEvent.click(getBaselineCheckbox(container));
    } else {
      await expandBackgroundPanel(container);
      await fireEvent.click(getBgRadio(container, 'as'));
      await fireEvent.click(getBgRadio(container, 'none'));
    }
    resolveProcessing();
    await new Promise(resolve => setTimeout(resolve, 0));
    await tick();
    expect(stateUpdate.mock.calls.at(-1)![0].stage).toBe('raw');
    expect(stateUpdate.mock.calls.at(-1)![0].raman.intensity).toEqual(INTENSITY_A);
    expect(stateUpdate.mock.calls.at(-1)![0].processingChain).toEqual([]);
  });

  it.each(['disabled', 'recomputed'])('drops a pending fit when its baseline is %s on the same raw snapshot', async change => {
    vi.spyOn(api, 'postBaseline').mockResolvedValueOnce({
      schema_version: '1', raw: INTENSITY_A, wavenumber: WAVENUMBER_A,
      corrected: [1, 2, 3, 4, 5], baseline: [9, 10, 12, 9, 6],
      params_used: { method: 'aspls', lam: 123, max_iter: 2 },
    });
    let resolveFit: (value: FitResponse) => void = () => {};
    vi.spyOn(api, 'postFit').mockReturnValue(new Promise(resolve => { resolveFit = resolve; }));
    const stateUpdate = vi.fn();
    const { container, component } = render(ProcessingChain, {
      props: { wavenumber: WAVENUMBER_A, intensity: INTENSITY_A },
    });
    component.$on('stateUpdate', e => stateUpdate(e.detail));
    await fireEvent.click(getBaselineCheckbox(container));
    await new Promise(resolve => setTimeout(resolve, 0));
    const card = getStepCard(container, '4. Peak Fit');
    await fireEvent.click(card.querySelector('.step-header')!);
    await fireEvent.click(card.querySelector('.btn-primary')!);
    expect(api.postFit).toHaveBeenCalledWith(expect.objectContaining({ intensity: [1, 2, 3, 4, 5] }));
    let resolveBaseline = () => {};
    if (change === 'disabled') {
      await fireEvent.click(getBaselineCheckbox(container));
    } else {
      vi.mocked(api.postBaseline).mockReturnValueOnce(new Promise(resolve => {
        resolveBaseline = () => resolve({ schema_version: '1', raw: INTENSITY_A, wavenumber: WAVENUMBER_A,
          corrected: [6, 7, 8, 9, 10], baseline: [4, 5, 7, 4, 1],
          params_used: { method: 'aspls', lam: 321, max_iter: 2 } });
      }));
      const baselineCard = getStepCard(container, '3. Baseline');
      await fireEvent.click(baselineCard.querySelector('.step-header')!);
      await fireEvent.input(baselineCard.querySelector('#bl-lam')!, { target: { value: '3' } });
      await new Promise(resolve => setTimeout(resolve, 350));
    }
    // Baseline B commits before fit A resolves, with no Svelte flush between them.
    resolveBaseline();
    resolveFit({ schema_version: '1', peaks: [], n_peaks: 0, r_squared: 0.8,
      model_selection_method: 'aicc', wavenumber: WAVENUMBER_A,
      corrected: [1, 2, 3, 4, 5], residual: [0, 0, 0, 0, 0], baseline: [0, 0, 0, 0, 0],
      provenance: { params_used: {}, config_hash: 'synthetic-fit',
        calibration_version: null, intensity_unit: null, wavenumber_unit: 'cm-1' } });
    await new Promise(resolve => setTimeout(resolve, 0));
    await tick();
    expect(stateUpdate.mock.calls.some(call => call[0].stage === 'raman_fitted')).toBe(false);
    expect(stateUpdate.mock.calls.at(-1)![0].raman.intensity)
      .toEqual(change === 'disabled' ? INTENSITY_A : [6, 7, 8, 9, 10]);
    expect(stateUpdate.mock.calls.at(-1)![0].processingChain)
      .toEqual(change === 'disabled' ? [] : [expect.objectContaining({ step: 'baseline', lam: 321 })]);
  });

  it('renders with Baseline unchecked and Background indicator inactive on initial mount', async () => {
    const { container } = render(ProcessingChain, {
      props: { wavenumber: WAVENUMBER_A, intensity: INTENSITY_A },
    });
    expect(getBaselineCheckbox(container).checked).toBe(false);
    expect(bgIndicatorActive(container)).toBe(false);
    // Expand the panel to confirm the "None" radio is the selected option.
    await expandBackgroundPanel(container);
    expect(getBgRadio(container, 'none').checked).toBe(true);
    expect(getBgRadio(container, 'as').checked).toBe(false);
  });

  it('emits stateUpdate(baseline_corrected) after the Baseline checkbox is checked', async () => {
    const postBaselineSpy = vi
      .spyOn(api, 'postBaseline')
      .mockResolvedValue({
        schema_version: '1',
        raw: INTENSITY_A,
        wavenumber: WAVENUMBER_A,
        corrected: [1, 2, 3, 4, 5],
        baseline: [9, 10, 12, 9, 6],
        params_used: { method: 'aspls', lam: 1e6, max_iter: 10 },
      });
    const stateUpdate = vi.fn();
    const { container, component } = render(ProcessingChain, {
      props: { wavenumber: WAVENUMBER_A, intensity: INTENSITY_A },
    });
    component.$on('stateUpdate', (e) => stateUpdate(e.detail));

    await fireEvent.click(getBaselineCheckbox(container));
    // Let postBaseline resolve + the apply handler run.
    await new Promise((r) => setTimeout(r, 0));
    await tick();

    expect(postBaselineSpy).toHaveBeenCalledTimes(1);
    expect(postBaselineSpy.mock.calls[0][0].params?.wavenumber_range).toBeUndefined();
    expect(stateUpdate).toHaveBeenCalledTimes(1);
    expect(stateUpdate.mock.calls[0][0].stage).toBe('baseline_corrected');
    expect(stateUpdate.mock.calls[0][0].processingChain).toEqual([
      expect.objectContaining({ step: 'baseline', method: 'aspls' }),
    ]);
    await fireEvent.click(getBaselineCheckbox(container));
    await tick();
    expect(stateUpdate.mock.calls.at(-1)![0].processingChain).toEqual([]);
  });

  it('fits the current zoom only when selected and resets to full when it is cleared', async () => {
    const zoomRange: [number, number] = [850, 1150];
    const postBaselineSpy = vi.spyOn(api, 'postBaseline').mockResolvedValue({
      schema_version: '1',
      raw: INTENSITY_A,
      wavenumber: WAVENUMBER_A,
      corrected: [10, 2, 3, 4, 11],
      baseline: [0, 10, 12, 9, 0],
      params_used: {
        method: 'aspls',
        lam: 1e6,
        max_iter: 10,
        wavenumber_range: zoomRange,
      },
    });
    const stateUpdate = vi.fn();
    const { container, component } = render(ProcessingChain, {
      props: {
        wavenumber: WAVENUMBER_A,
        intensity: INTENSITY_A,
        visibleRange: zoomRange,
      },
    });
    component.$on('stateUpdate', (e) => stateUpdate(e.detail));

    const card = getStepCard(container, '3. Baseline');
    await fireEvent.click(card.querySelector<HTMLButtonElement>('.step-header')!);
    await tick();
    const visibleRadio = card.querySelector<HTMLInputElement>(
      'input[name="baseline-range"][value="visible"]',
    );
    expect(visibleRadio).not.toBeNull();
    await fireEvent.change(visibleRadio!);
    await fireEvent.click(getBaselineCheckbox(container));
    await new Promise((r) => setTimeout(r, 0));
    await tick();

    expect(postBaselineSpy).toHaveBeenCalledTimes(1);
    expect(postBaselineSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        params: expect.objectContaining({ wavenumber_range: zoomRange }),
      }),
    );
    const snapshot = stateUpdate.mock.calls[0][0];
    expect(snapshot.artifacts.baselineRange).toEqual(zoomRange);
    expect(snapshot.params.wavenumber_range).toEqual(zoomRange);

    component.$set({ visibleRange: null });
    await tick();

    const fullRadio = card.querySelector<HTMLInputElement>(
      'input[name="baseline-range"][value="full"]',
    );
    expect(fullRadio?.checked).toBe(true);
    expect(visibleRadio?.checked).toBe(false);
    expect(visibleRadio?.disabled).toBe(true);

    postBaselineSpy.mockClear();
    const lamInput = card.querySelector<HTMLInputElement>('#bl-lam');
    await fireEvent.input(lamInput!, { target: { value: '6.1' } });
    await new Promise((r) => setTimeout(r, 350));
    await tick();

    expect(postBaselineSpy).toHaveBeenCalledTimes(1);
    expect(postBaselineSpy.mock.calls[0][0].params?.wavenumber_range).toBeUndefined();
    expect(card.querySelector('.step-error')).toBeNull();
  });

  it('records the background scale mode the request was made with', async () => {
    // The same scale value in both modes: only the recorded mode tells them apart.
    const postBackgroundSpy = vi.spyOn(api, 'postBackground').mockResolvedValue({
      schema_version: '1',
      subtracted: [4, 5, 6, 5, 4],
      background_scaled: [6, 7, 9, 8, 7],
      scale_used: 1.0,
      bg_type: 'as',
    });
    const stateUpdate = vi.fn();
    const { container, component } = render(ProcessingChain, {
      props: { wavenumber: WAVENUMBER_A, intensity: INTENSITY_A },
    });
    component.$on('stateUpdate', (e) => stateUpdate(e.detail));
    await expandBackgroundPanel(container);
    await fireEvent.click(getBgRadio(container, 'as'));
    await new Promise((r) => setTimeout(r, 0));
    await tick();
    expect(postBackgroundSpy.mock.calls.at(-1)![0].scale).toBe('auto');
    expect(stateUpdate.mock.calls.at(-1)![0].processingChain).toEqual([
      { step: 'bg_subtract', bg_type: 'as', scale_mode: 'auto', scale_used: 1.0 },
    ]);

    const card = getStepCard(container, '2. Background');
    await fireEvent.click(card.querySelector<HTMLInputElement>('.checkbox-label input[type="checkbox"]')!);
    await new Promise((r) => setTimeout(r, 350));
    await tick();
    expect(postBackgroundSpy.mock.calls.at(-1)![0].scale).toBe(1.0);
    expect(stateUpdate.mock.calls.at(-1)![0].processingChain).toEqual([
      { step: 'bg_subtract', bg_type: 'as', scale_mode: 'manual', scale_used: 1.0 },
    ]);
  });

  it('resets Baseline checkbox and Background radio when raw input props change', async () => {
    vi.spyOn(api, 'postBaseline').mockResolvedValue({
      schema_version: '1',
      raw: INTENSITY_A,
      wavenumber: WAVENUMBER_A,
      corrected: [1, 2, 3, 4, 5],
      baseline: [9, 10, 12, 9, 6],
      params_used: { method: 'aspls', lam: 1e6, max_iter: 10 },
    });
    vi.spyOn(api, 'postBackground').mockResolvedValue({
      schema_version: '1',
      subtracted: [4, 5, 6, 5, 4],
      background_scaled: [6, 7, 9, 8, 7],
      scale_used: 1.0,
      bg_type: 'as',
    });

    const { container, component } = render(ProcessingChain, {
      props: { wavenumber: WAVENUMBER_A, intensity: INTENSITY_A },
    });

    // Arm both controls (simulates user checking baseline + selecting Arm-Stowed).
    await fireEvent.click(getBaselineCheckbox(container));
    await expandBackgroundPanel(container);
    await fireEvent.click(getBgRadio(container, 'as'));
    await new Promise((r) => setTimeout(r, 0));
    await tick();
    expect(getBaselineCheckbox(container).checked).toBe(true);
    expect(bgIndicatorActive(container)).toBe(true);
    expect(getBgRadio(container, 'as').checked).toBe(true);
    expect(getBgRadio(container, 'none').checked).toBe(false);

    // Raw input changes (point switch / modality-triggered region reload).
    component.$set({ wavenumber: WAVENUMBER_B, intensity: INTENSITY_B });
    await tick();

    expect(getBaselineCheckbox(container).checked).toBe(false);
    expect(bgIndicatorActive(container)).toBe(false);
    expect(getBgRadio(container, 'none').checked).toBe(true);
    expect(getBgRadio(container, 'as').checked).toBe(false);
  });

  it('drops a stale Background apply response that resolves after a raw-input change (F2 generation guard)', async () => {
    // Hand-controlled promise so we can land the response AFTER $set.
    let resolveBackground: (v: BackgroundResponse) => void = () => {};
    const pending = new Promise<BackgroundResponse>((resolve) => {
      resolveBackground = resolve;
    });
    vi.spyOn(api, 'postBackground').mockReturnValue(pending);

    const stateUpdate = vi.fn();
    const { container, component } = render(ProcessingChain, {
      props: { wavenumber: WAVENUMBER_A, intensity: INTENSITY_A },
    });
    component.$on('stateUpdate', (e) => stateUpdate(e.detail));

    // Start an in-flight background request.
    await expandBackgroundPanel(container);
    await fireEvent.click(getBgRadio(container, 'as'));
    await tick();

    // Raw input changes before the response lands — bumps the input
    // generation counter, so the in-flight response should be dropped.
    component.$set({ wavenumber: WAVENUMBER_B, intensity: INTENSITY_B });
    await tick();

    // Land the stale response.
    resolveBackground({
      schema_version: '1',
      subtracted: [4, 5, 6, 5, 4],
      background_scaled: [6, 7, 9, 8, 7],
      scale_used: 1.0,
      bg_type: 'as',
    });
    await new Promise((r) => setTimeout(r, 0));
    await tick();

    // Parent should have received only the toggle-driven raw emission
    // from the bg radio click (or none at all) — and crucially no
    // `bg_subtracted` stage from the stale response.
    const subtractedEmits = stateUpdate.mock.calls.filter(
      (call) => call[0].stage === 'bg_subtracted',
    );
    expect(subtractedEmits.length).toBe(0);
  });

  it('cleanly re-applies Baseline after a reset (no leftover-state regression)', async () => {
    const postBaselineSpy = vi
      .spyOn(api, 'postBaseline')
      .mockResolvedValue({
        schema_version: '1',
        raw: INTENSITY_A,
        wavenumber: WAVENUMBER_A,
        corrected: [1, 2, 3, 4, 5],
        baseline: [9, 10, 12, 9, 6],
        params_used: { method: 'aspls', lam: 1e6, max_iter: 10 },
      });
    const { container, component } = render(ProcessingChain, {
      props: { wavenumber: WAVENUMBER_A, intensity: INTENSITY_A },
    });

    // First apply.
    await fireEvent.click(getBaselineCheckbox(container));
    await new Promise((r) => setTimeout(r, 0));
    await tick();
    expect(postBaselineSpy).toHaveBeenCalledTimes(1);

    // Reset via input change.
    component.$set({ wavenumber: WAVENUMBER_B, intensity: INTENSITY_B });
    await tick();
    expect(getBaselineCheckbox(container).checked).toBe(false);

    // Re-arm: second apply should fire cleanly.
    await fireEvent.click(getBaselineCheckbox(container));
    await new Promise((r) => setTimeout(r, 0));
    await tick();
    expect(postBaselineSpy).toHaveBeenCalledTimes(2);
    expect(getBaselineCheckbox(container).checked).toBe(true);
  });
});

describe('ProcessingChain — despike method selector kick', () => {
  // none→modz causes NO refetch (both methods fetch raw), so nothing upstream
  // replaces the chain's input props — the chain itself must kick the client
  // compute on that transition or the selector shows modz active while the
  // plot stays raw.
  it('selecting modz from none runs the client compute and emits a despiked state', async () => {
    const DESPIKED = [9, 11, 14, 12, 10];
    const postDespikeSpy = vi.spyOn(api, 'postDespike').mockResolvedValue({
      schema_version: '1',
      despiked: DESPIKED,
      spike_mask: [false, false, true, false, false],
      n_spikes: 1,
      params_used: { window_size: 7, zscore_threshold: 6, max_iterations: 1, sulfate_guard: true },
    });
    const stateUpdate = vi.fn();
    const { container, component } = render(ProcessingChain, {
      props: {
        wavenumber: WAVENUMBER_A,
        intensity: INTENSITY_A,
        despikeMethod: 'none',
        region: 'R1',
      },
    });
    component.$on('stateUpdate', (e) => stateUpdate(e.detail));
    // Simulate the workbench round-trip: it owns despikeMethod and updates it
    // synchronously in its despikeMethodChange handler (no refetch for
    // none→modz, so no new wavenumber/intensity props arrive).
    component.$on('despikeMethodChange', (e) =>
      component.$set({ despikeMethod: e.detail.method }),
    );

    // Expand the despike panel and select modz.
    const card = getStepCard(container, '1. Despike');
    await fireEvent.click(card.querySelector<HTMLButtonElement>('.step-header')!);
    await tick();
    const modzRadio = card.querySelector<HTMLInputElement>(
      'input[name="despike-method"][value="modz"]',
    );
    expect(modzRadio, 'no modz radio in the despike step').not.toBeNull();
    await fireEvent.change(modzRadio!);
    await new Promise((r) => setTimeout(r, 0));
    await tick();

    // The compute ran without any prop change from above...
    expect(postDespikeSpy).toHaveBeenCalledTimes(1);
    // ...and the chain emitted the despiked stage carrying the modz output
    // (the methodChange first emits a 'raw' reset, then the apply lands).
    const lastEmit = stateUpdate.mock.calls[stateUpdate.mock.calls.length - 1][0];
    expect(lastEmit.stage).toBe('despiked');
    expect(lastEmit.raman.intensity).toEqual(DESPIKED);
  });

  it('selecting ml does NOT kick the client compute (refetch path owns ML)', async () => {
    const postDespikeSpy = vi.spyOn(api, 'postDespike');
    const { container, component } = render(ProcessingChain, {
      props: {
        wavenumber: WAVENUMBER_A,
        intensity: INTENSITY_A,
        despikeMethod: 'none',
        region: 'R1',
        mlMaskCount: 5,
      },
    });
    component.$on('despikeMethodChange', (e) =>
      component.$set({ despikeMethod: e.detail.method }),
    );
    const card = getStepCard(container, '1. Despike');
    await fireEvent.click(card.querySelector<HTMLButtonElement>('.step-header')!);
    await tick();
    const mlRadio = card.querySelector<HTMLInputElement>(
      'input[name="despike-method"][value="ml"]',
    );
    await fireEvent.change(mlRadio!);
    await new Promise((r) => setTimeout(r, 0));
    await tick();
    expect(postDespikeSpy).not.toHaveBeenCalled();
  });

  // A modz POST in flight across an input switch must be dropped.
  // Without the generation guard, the older response (computed from
  // the PREVIOUS point's array) resolving last would be accepted — method is
  // still 'modz' — and render the previous spectrum's despiked intensity for
  // the current selection.
  it('drops a stale modz response that resolves after an input switch (generation guard)', async () => {
    const DESPIKED_STALE = [1, 2, 3, 4, 5];
    const DESPIKED_NEW = [6, 7, 8, 9, 10];
    let resolveStale: (v: DespikeResponse) => void = () => {};
    const pendingStale = new Promise<DespikeResponse>((r) => {
      resolveStale = r;
    });
    let resolveNew: (v: DespikeResponse) => void = () => {};
    const pendingNew = new Promise<DespikeResponse>((r) => {
      resolveNew = r;
    });
    const postDespikeSpy = vi
      .spyOn(api, 'postDespike')
      .mockReturnValueOnce(pendingStale)
      .mockReturnValueOnce(pendingNew);

    const stateUpdate = vi.fn();
    const { container, component } = render(ProcessingChain, {
      props: {
        wavenumber: WAVENUMBER_A,
        intensity: INTENSITY_A,
        despikeMethod: 'none',
        region: 'R1',
      },
    });
    component.$on('stateUpdate', (e) => stateUpdate(e.detail));
    component.$on('despikeMethodChange', (e) =>
      component.$set({ despikeMethod: e.detail.method }),
    );

    // Activate modz → compute 1 starts against input A (suspends on
    // pendingStale).
    const card = getStepCard(container, '1. Despike');
    await fireEvent.click(card.querySelector<HTMLButtonElement>('.step-header')!);
    await tick();
    await fireEvent.change(
      card.querySelector<HTMLInputElement>('input[name="despike-method"][value="modz"]')!,
    );
    await new Promise((r) => setTimeout(r, 0));
    await tick();
    expect(postDespikeSpy).toHaveBeenCalledTimes(1);

    // Input switch while compute 1 is in flight (point switch refetch):
    // resets the chain, bumps the generation, kicks compute 2 on input B.
    component.$set({ wavenumber: WAVENUMBER_B, intensity: INTENSITY_B });
    await new Promise((r) => setTimeout(r, 0));
    await tick();
    expect(postDespikeSpy).toHaveBeenCalledTimes(2);
    // Compute 2 ran against the NEW input array.
    expect(postDespikeSpy.mock.calls[1][0].intensity).toEqual(INTENSITY_B);

    // Newer compute resolves first → accepted.
    resolveNew({
      schema_version: '1',
      despiked: DESPIKED_NEW,
      spike_mask: [false, true, false, false, false],
      n_spikes: 1,
      params_used: { window_size: 7, zscore_threshold: 6, max_iterations: 1, sulfate_guard: true },
    });
    await new Promise((r) => setTimeout(r, 0));
    await tick();
    let despikedEmits = stateUpdate.mock.calls.filter((c) => c[0].stage === 'despiked');
    expect(despikedEmits.length).toBe(1);
    expect(despikedEmits[0][0].raman.intensity).toEqual(DESPIKED_NEW);

    // Stale compute (input A's array) resolves LAST — must be dropped: no new
    // emission, and the chain state still reflects the new input's compute.
    resolveStale({
      schema_version: '1',
      despiked: DESPIKED_STALE,
      spike_mask: [true, false, false, false, false],
      n_spikes: 1,
      params_used: { window_size: 7, zscore_threshold: 6, max_iterations: 1, sulfate_guard: true },
    });
    await new Promise((r) => setTimeout(r, 0));
    await tick();
    despikedEmits = stateUpdate.mock.calls.filter((c) => c[0].stage === 'despiked');
    expect(despikedEmits.length).toBe(1);
    const lastEmit = stateUpdate.mock.calls[stateUpdate.mock.calls.length - 1][0];
    expect(lastEmit.raman.intensity).toEqual(DESPIKED_NEW);
  });
});

it.each(['processing chain', 'fitting workspace'])('renders hydration controls in the %s', async view => {
  if (view === 'fitting workspace') {
    vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(new Response(JSON.stringify({ scan: { target: 'Sample', sol_number: 1 } })))
      .mockResolvedValueOnce(new Response(JSON.stringify({ wavenumber: WAVENUMBER_A, intensity: INTENSITY_A })));
  }
  const ui = view === 'fitting workspace'
    ? render(FittingWorkspace, { props: { scanId: 'sample' } })
    : render(ProcessingChain, { props: { wavenumber: WAVENUMBER_A, intensity: INTENSITY_A } });
  if (view === 'processing chain') {
    await fireEvent.click(getStepCard(ui.container, '4. Peak Fit').querySelector('.step-header')!);
  }
  const domain = await ui.findByRole('combobox', { name: 'Domain' });
  expect(ui.getByRole('combobox', { name: /Model Selection/i })).toBeInTheDocument();
  await fireEvent.change(domain, { target: { value: 'hydration' } });
  expect.soft(ui.getByRole('slider', { name: /Max Peaks/i })).toHaveValue('2');
  expect.soft(ui.queryByRole('combobox', { name: /Model Selection/i })).not.toBeInTheDocument();
});

it('draws a hydration fit on the posted spectrum: line as baseline, line plus Gaussians as fit', async () => {
  const wavenumber = [2800, 3075, 3350, 3625, 3900];
  vi.spyOn(api, 'postBaseline').mockResolvedValue({
    schema_version: '1', raw: INTENSITY_A, wavenumber,
    corrected: [1, 2, 3, 4, 5], baseline: [9, 10, 12, 9, 6],
    params_used: { method: 'aspls', lam: 123, max_iter: 2 },
  });
  vi.spyOn(api, 'postFit').mockResolvedValue({
    schema_version: '1', peaks: [], n_peaks: 0, r_squared: 0.8, wavenumber,
    model_selection_method: 'aicc', corrected: [0, 0, 0, 0, 0],
    residual: [0, 0, 0, 0, 0], baseline: [1, 2, 3, 4, 5],
    provenance: { params_used: {}, config_hash: 'synthetic-fit', calibration_version: null,
      intensity_unit: null, wavenumber_unit: 'cm-1' },
  });
  const stateUpdate = vi.fn();
  const { container, component } = render(ProcessingChain, { props: { wavenumber, intensity: INTENSITY_A } });
  component.$on('stateUpdate', e => stateUpdate(e.detail));
  await fireEvent.click(getBaselineCheckbox(container));
  const card = getStepCard(container, '4. Peak Fit');
  await fireEvent.click(card.querySelector('.step-header')!);
  await fireEvent.change(card.querySelector('#rf-domain')!, { target: { value: 'hydration' } });
  await fireEvent.click(card.querySelector('.btn-primary')!);
  expect.soft(api.postFit).toHaveBeenCalledWith(expect.objectContaining({
    intensity: [1, 2, 3, 4, 5],
    params: expect.objectContaining({ fitting: expect.objectContaining({ model_selection: 'aicc', max_peaks: 2 }) }),
  }));
  await waitFor(() => expect(stateUpdate.mock.calls.at(-1)![0].stage).toBe('raman_fitted'));
  const fitted = stateUpdate.mock.calls.at(-1)![0];
  // Nothing is subtracted: the processed trace is the row the fit was given.
  expect(fitted.raman.intensity).toEqual([1, 2, 3, 4, 5]);
  // The fitted line is the baseline, over the fit range only.
  expect(fitted.artifacts.baseline).toEqual([1, 2, 3, 4, 5]);
  expect(fitted.artifacts.baselineRange).toEqual([2800, 3900]);
  // The fit is line plus Gaussians (no Gaussians here, so the line).
  expect(fitted.artifacts.fitCurve).toEqual([1, 2, 3, 4, 5]);
  expect(fitted.artifacts.fitRangeUnit).toBe('cm-1');
});

it('records a fluorescence fit range in nm', async () => {
  const wavelength = [270, 285, 305, 330, 360];
  vi.spyOn(api, 'postFit').mockResolvedValue({
    schema_version: '1', peaks: [], n_peaks: 0, r_squared: 0.8, wavenumber: wavelength,
    model_selection_method: 'aicc', corrected: INTENSITY_A, residual: [0, 0, 0, 0, 0], baseline: [0, 0, 0, 0, 0],
    provenance: { params_used: {}, config_hash: 'synthetic-fit', calibration_version: null,
      intensity_unit: null, wavenumber_unit: 'nm' },
  });
  const stateUpdate = vi.fn();
  const { container, component } = render(ProcessingChain, {
    props: { wavenumber: WAVENUMBER_A, wavelength, intensity: INTENSITY_A },
  });
  component.$on('stateUpdate', e => stateUpdate(e.detail));
  const card = getStepCard(container, '4. Peak Fit');
  await fireEvent.click(card.querySelector('.step-header')!);
  await fireEvent.change(card.querySelector('#rf-domain')!, { target: { value: 'fluorescence' } });
  await fireEvent.click(card.querySelector('.btn-primary')!);
  expect(vi.mocked(api.postFit).mock.calls[0][0].wavenumber).toEqual(wavelength);
  await waitFor(() => expect(stateUpdate.mock.calls.at(-1)![0].stage).toBe('raman_fitted'));
  expect(stateUpdate.mock.calls.at(-1)![0].artifacts.fitRangeUnit).toBe('nm');
});

describe('Workbench peak fit model selection', () => {
  async function openPeakFit() {
    const ui = render(ProcessingChain, { props: { wavenumber: WAVENUMBER_A, intensity: INTENSITY_A } });
    await fireEvent.click(ui.getByRole('button', { name: /4\. Peak Fit/ }));
    return ui;
  }

  it('starts on AICc and offers both methods', async () => {
    const ui = await openPeakFit();
    const select = ui.getByRole('combobox', { name: /Model Selection/i }) as HTMLSelectElement;
    expect(Array.from(select.options, option => [option.value, option.label])).toEqual([
      ['f-test', 'F-test'],
      ['aicc', 'AICc'],
    ]);
    expect(select).toHaveValue('aicc');
  });

  it.each(['aicc', 'f-test'])('sends %s in the mineral fit request', async method => {
    const postFit = vi.spyOn(api, 'postFit').mockReturnValue(new Promise(() => {}));
    const ui = await openPeakFit();
    if (method === 'f-test') {
      await fireEvent.change(ui.getByRole('combobox', { name: /Model Selection/i }), { target: { value: method } });
    }
    await fireEvent.click(ui.getByRole('button', { name: 'Fit Spectrum' }));
    expect(postFit).toHaveBeenCalledWith(expect.objectContaining({
      params: expect.objectContaining({ fitting: expect.objectContaining({ domain: 'minerals', model_selection: method }) }),
    }));
  });
});
