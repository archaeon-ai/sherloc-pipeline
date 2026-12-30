"""What the batch's hydration rules would do with a Workbench hydration fit.

The Workbench fits whatever row the client posts with the settings the user
chose. The batch (``services.fitting._fit_point_hydration`` followed by
``persist_raman_peaks``) applies further rules before a hydration band reaches
``fitted_peaks``. This module applies those rules to one Workbench fit and
reports, for each, the value, the threshold and whether it passes. It never
changes the fit: the Workbench still shows every band it found.

The rules, in the batch's order:

1. the rising-baseline rule (``core.rising_baseline``), read from the row
   before any baseline subtraction; a flagged point is not assessed;
2. the pre-fit gate: at least 10 channels in the hydration fit range, then a
   signal-to-noise ratio of at least ``hydration_prefit_min_snr``; a point
   that fails either is not fitted, and one where the optimizer fails is not
   assessed;
3. the point R2 gate (R2 at least ``hydration_r2_min``) and the store's R2 floor
   (R2 must exceed ``posthoc_filters.r2_min``);
4. per band: the center range and the sharpness test of the batch worker,
   the fitted channel count and conditional height for screened spectra,
   then the store's gates (``_PersistGate``: SNR at least ``store_min_snr``,
   FWHM at least ``reviewable_fwhm_min_cm1``, sharpness, center range).

The pre-fit gate and the band rules read the same row and fit the Workbench
shows. When the user's settings or row differ from the batch's, the outcome
can differ from the stored one; ``setting_differences`` lists the settings.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List, Optional, Sequence

import numpy as np

from sherloc_pipeline.core.fitting import hydration_noise, hydration_seed_signal
from sherloc_pipeline.core.hydration import hydration_fit_failed
from sherloc_pipeline.core.hydration_mask import BandCheck, HydrationMaskConfig, check_bands
from sherloc_pipeline.core.mineral_id import classify_hydration_band
from sherloc_pipeline.core.rising_baseline import RisingBaselineConfig, rising_baseline_stats
from sherloc_pipeline.services.fitting import _PersistGate, store_snr_floor
from sherloc_pipeline.web.schemas import (
    BandBatchCheckDTO,
    BatchGateDTO,
    HydrationBatchCheckDTO,
    RisingBaselineCheckDTO,
)

#: The batch worker's endpoint-averaging width for the hydration seed signal.
_N_EDGE = 5

#: The batch worker does not fit a point with fewer channels than this in the hydration
#: fit range (``services.fitting._fit_point_hydration``).
_MIN_HYDRATION_CHANNELS = 10

STORE_NOTE = (
    "The store does not record whether the batch assessed hydration at a point. "
    "A point the batch did not assess (rising baseline, or below the pre-fit "
    "signal-to-noise gate) and a point where it found no band both have no "
    "stored hydration bands."
)


def _fitting_dict(config: Any) -> dict:
    fitting = getattr(config, "fitting", None)
    return dict(fitting) if isinstance(fitting, dict) else {}


def _pair(value, default) -> tuple[float, float]:
    try:
        lo, hi = value
        return float(lo), float(hi)
    except (TypeError, ValueError):
        return default


def _fmt(v: float) -> str:
    return f"{v:g}"


def _rising_baseline(config: Any, x: np.ndarray, y_unbaselined: Optional[np.ndarray]) -> RisingBaselineCheckDTO:
    shim = SimpleNamespace(
        fitting=_fitting_dict(config),
        preprocessing=getattr(config, "preprocessing", None) or {},
    )
    rb_cfg = RisingBaselineConfig.from_config(shim)
    common = {"rr_cut": rb_cfg.rr_cut, "rise_noise_min": rb_cfg.rise_noise_min}
    if not rb_cfg.enabled:
        return RisingBaselineCheckDTO(status="off", note="The rising-baseline rule is turned off in the configuration.", **common)
    if y_unbaselined is None:
        return RisingBaselineCheckDTO(
            status="not_computed",
            note="The fit input was baseline-subtracted and the row before the baseline was not sent, "
                 "so the rule, which reads the row before any baseline subtraction, was not computed.",
            **common,
        )
    rb = rising_baseline_stats(x, y_unbaselined, rb_cfg)
    values = {"rise_rel": rb.rise_rel, "rise_noise": rb.rise_noise, "b_lowA": rb.b_lowA}
    if rb.note and not rb.flagged:
        reasons = {
            "range_too_few_channels": f"The spectrum does not cover {_fmt(rb_cfg.range_cm1[0])}-{_fmt(rb_cfg.range_cm1[1])} cm-1, which the rule reads.",
            "noise_not_positive": "The channel noise of the spectrum is not positive.",
            "non_finite_spectrum": "The spectrum has non-finite values.",
            "baseline_level_not_positive": "The fitted baseline's median level is not positive.",
        }
        return RisingBaselineCheckDTO(status="not_computed", note=reasons.get(rb.note, rb.note), **values, **common)
    if rb.flagged:
        note = (f"Flagged: relative rise {rb.rise_rel:.3f} > {_fmt(rb_cfg.rr_cut)} and rise "
                f"{rb.rise_noise:.1f} > {_fmt(rb_cfg.rise_noise_min)} noise units.")
        return RisingBaselineCheckDTO(status="flagged", note=note, **values, **common)
    return RisingBaselineCheckDTO(status="not_flagged", note="Not flagged: both parts of the rule must hold.", **values, **common)


def _band_gates(check: BandCheck, cfg: HydrationMaskConfig) -> dict:
    ratio = check.height_over_error
    return {
        "fitted_channels": BatchGateDTO(
            name="fitted channels inside half width", value=check.channels_left,
            threshold=cfg.band_channels_min, passes=check.measured,
        ),
        "height_over_error": BatchGateDTO(
            name="height / standard error", value=ratio if np.isfinite(ratio) else None,
            threshold=cfg.band_height_min, passes=ratio >= cfg.band_height_min,
        ),
    }


def hydration_batch_check(
    config: Any,
    x: np.ndarray,
    y_fit_input: np.ndarray,
    y_unbaselined: Optional[np.ndarray],
    fit_result: Any,
    *,
    fit_range: Sequence[float],
    fwhm_bounds: Sequence[float],
    max_peaks: int,
    use: Optional[np.ndarray] = None,
) -> HydrationBatchCheckDTO:
    """Apply the batch's hydration rules to one Workbench fit (see the module docstring)."""
    fit_cfg = _fitting_dict(config)
    posthoc = fit_cfg.get("posthoc_filters") or {}

    roi = _pair(fit_cfg.get("hydration_fit_range"), (2800.0, 3900.0))
    center_lo, center_hi = _pair(fit_cfg.get("hydration_center_range"), (3000.0, 3900.0))
    min_snr = float(fit_cfg.get("hydration_min_snr", 3.0))
    prefit_min = float(fit_cfg.get("hydration_prefit_min_snr", min_snr))
    r2_min = float(fit_cfg.get("hydration_r2_min", 0.25))
    r2_floor = float(posthoc.get("r2_min", 0.0))
    batch_fwhm = (float(fit_cfg.get("hydration_fwhm_min_cm1", 50.0)), float(fit_cfg.get("hydration_fwhm_max_cm1", 300.0)))
    batch_peaks = int(fit_cfg.get("hydration_max_peaks", 2))

    # 1. Rising-baseline rule.
    rb = _rising_baseline(config, x, y_unbaselined)

    # 2. Pre-fit signal-to-noise gate, as the batch worker computes it on its fit input.
    # The worker first requires enough channels in the fit range; with fewer it does not fit.
    oh_mask = (x >= roi[0]) & (x <= roi[1])
    screening_note = "O-H bands are not screened for cosmic rays."
    checks = []
    if use is not None:
        mask_cfg = HydrationMaskConfig.from_config(config)
        inside = (x >= fit_range[0]) & (x <= fit_range[1])
        omitted = int((inside & ~use).sum())
        n_live = int((inside & use).sum())
        screening_note = f"O-H screened for cosmic rays. {omitted} {'channel' if omitted == 1 else 'channels'} excluded."
        oh_mask &= use
        if fit_result.peaks:
            checks = check_bands(x, y_fit_input, use, fit_result.peaks, tuple(fit_range), mask_cfg)
    n_oh = int(np.count_nonzero(oh_mask))
    prefit_value: Optional[float] = None
    prefit_note = ""
    if n_oh < _MIN_HYDRATION_CHANNELS:
        prefit_pass = False
        prefit_note = (f"only {n_oh} channel(s) in {_fmt(roi[0])}-{_fmt(roi[1])} cm-1; the batch needs "
                       f"{_MIN_HYDRATION_CHANNELS} to fit")
    else:
        prefit_pass = True
        y_bl = hydration_seed_signal(y_fit_input[oh_mask], _N_EDGE)
        window = fit_cfg.get("hydration_noise_window", (2000.0, 2100.0))
        xf, yf = (x, y_fit_input) if use is None else (x[use], y_fit_input[use])
        noise = hydration_noise(xf, yf, window, x[oh_mask], y_bl)
        if noise > 0:
            prefit_value = float(np.max(y_bl)) / noise
            prefit_pass = prefit_value >= prefit_min
        else:
            prefit_note = "noise is zero; the batch applies no pre-fit gate then"
    prefit = BatchGateDTO(name="pre-fit signal-to-noise", value=prefit_value, threshold=prefit_min,
                          passes=prefit_pass, note=prefit_note)

    # 3. Point R2: the worker's gate (at least hydration_r2_min), then the store's floor
    #    (R2 must exceed posthoc_filters.r2_min).
    r2 = float(fit_result.r2)
    r2_gate = BatchGateDTO(name="fit R²", value=r2, threshold=r2_min, passes=r2 >= r2_min)
    r2_floor_gate = BatchGateDTO(name="fit R² storage floor", value=r2, threshold=r2_floor, comparison=">",
                                 passes=r2 > r2_floor)

    # 4. Per band: the worker's center range and sharpness test, then the store's gates.
    gate = _PersistGate(
        domain="hydration", assigner=classify_hydration_band,
        min_snr=store_snr_floor(fit_cfg),
        fwhm_min=float(fit_cfg.get("reviewable_fwhm_min_cm1", 25.0)),
        r2_floor=r2_floor, organics_fwhm_mins=None,
        hydration_center_range=posthoc.get("hydration_center_range", [center_lo, center_hi]),
    )
    bands: List[BandBatchCheckDTO] = []
    # The batch tests coverage and height on every fit past its own R² minimum. The
    # storage floor comes later and cannot turn a gap into an absence.
    fit_passes = rb.status != "flagged" and prefit_pass and r2_gate.passes
    point_passes = fit_passes and r2_floor_gate.passes
    unmeasured = []
    for index, p in enumerate(fit_result.peaks):
        reasons: List[str] = []
        center = p.m_cm1
        if center is None or center < center_lo or center > center_hi:
            reasons.append(f"center outside {_fmt(center_lo)}-{_fmt(center_hi)} cm-1")
        if not bool(getattr(p, "pass_sharpness", True)):
            reasons.append("fails the sharpness test (narrow like a cosmic-ray spike)")
        gates = {}
        if checks:
            check = checks[index]
            gates = _band_gates(check, mask_cfg)
            if not reasons and fit_passes and not check.measured:
                reasons.append("O-H not measured (too few fitted channels)")
                unmeasured.append(f"{center:.1f}")
            elif not reasons and fit_passes and not check.kept:
                reasons.append(f"Height is less than {mask_cfg.band_height_min:g} times its standard error.")
        if p.snr is None or p.snr < gate.min_snr:
            reasons.append(f"SNR below the storage floor {_fmt(gate.min_snr)}")
        if p.fwhm is None or p.fwhm < gate.fwhm_min:
            reasons.append(f"FWHM below the storage floor {_fmt(gate.fwhm_min)} cm-1")
        if center is not None and not reasons:
            row = {"center_cm1": center, "fwhm_cm1": p.fwhm}
            if gate.assignment_if_kept(row) is None:
                reasons.append("outside the store's hydration center range")
        bands.append(BandBatchCheckDTO(
            center_cm1=center, kept=not reasons and point_passes,
            reasons=reasons, **gates,
        ))

    n_kept = sum(b.kept for b in bands)
    if rb.status == "flagged":
        outcome, summary = "not_assessed", (
            "The batch would not assess hydration at this point: its baseline rises steeply below "
            f"{_fmt(_rb_range_hi(config))} cm-1 (rising-baseline rule), so it stores no hydration band here.")
    elif use is not None and n_oh < _MIN_HYDRATION_CHANNELS:
        outcome, summary = "not_measured", (
            f"O-H not measured over {_fmt(roi[0])}–{_fmt(roi[1])} cm⁻¹. "
            f"The batch needs {_MIN_HYDRATION_CHANNELS} channels and has {n_oh}."
        )
    elif use is not None and n_live < _MIN_HYDRATION_CHANNELS:
        outcome, summary = "not_measured", (
            f"O-H not measured over {_fmt(fit_range[0])}–{_fmt(fit_range[1])} cm⁻¹. "
            f"The selected fit needs {_MIN_HYDRATION_CHANNELS} channels and has {n_live}."
        )
    elif not prefit_pass:
        reason = prefit_note if prefit_value is None else (
            f"the pre-fit signal-to-noise ratio {prefit_value:.2f} is below {_fmt(prefit_min)}")
        outcome, summary = "not_fitted", f"The batch would not fit hydration at this point: {reason}."
    elif hydration_fit_failed(fit_result):
        outcome, summary = "not_assessed", "O-H not assessed. O-H fit failed."
    elif not r2_gate.passes:
        outcome, summary = "no_band", (
            f"The batch would store no hydration band from this fit: R² {r2:.3f} is below the batch's "
            f"minimum {_fmt(r2_min)}.")
    elif unmeasured:
        outcome = "stored" if n_kept else "not_measured"
        summary = f"O-H not measured at {', '.join(unmeasured)} cm⁻¹. Too few fitted channels."
        if n_kept:
            summary += f" The batch would store {n_kept} of {len(bands)} bands."
    elif not r2_floor_gate.passes:
        outcome, summary = "no_band", (
            f"The batch would store no hydration band from this fit: R² {r2:.3f} does not exceed the "
            f"storage floor {_fmt(r2_floor)}.")
    elif n_kept == 0:
        outcome, summary = "no_band", (
            "The batch would store no hydration band from this fit: each band fails a rule listed below."
            if bands else "The batch would store no hydration band: the fit found none.")
    else:
        outcome, summary = "stored", f"The batch would store {n_kept} of {len(bands)} band(s) from this fit."

    differences: List[str] = []
    if _pair(fit_range, roi) != roi:
        differences.append(f"fit range {_fmt(fit_range[0])}-{_fmt(fit_range[1])} cm-1 (batch {_fmt(roi[0])}-{_fmt(roi[1])})")
    if _pair(fwhm_bounds, batch_fwhm) != batch_fwhm:
        differences.append(f"FWHM bounds {_fmt(fwhm_bounds[0])}-{_fmt(fwhm_bounds[1])} cm-1 (batch {_fmt(batch_fwhm[0])}-{_fmt(batch_fwhm[1])})")
    if int(max_peaks) != batch_peaks:
        differences.append(f"max peaks {int(max_peaks)} (batch {batch_peaks})")

    input_note = (
        "The rules read the row the Workbench fitted. The batch fits the photodiode-normalized, "
        "ML-despiked row with no other background or baseline step; a different row can give a "
        "different outcome. The rising-baseline rule reads the row before any baseline subtraction."
    )
    return HydrationBatchCheckDTO(
        outcome=outcome, summary=summary, rising_baseline=rb, prefit_snr=prefit, r2=r2_gate,
        r2_storage_floor=r2_floor_gate,
        bands=bands, setting_differences=differences, input_note=input_note, screening_note=screening_note,
        store_note=STORE_NOTE if use is None else (
            "The stored measurement covers the batch input. A band without enough fitted channels is unmeasured."
        ),
    )


def _rb_range_hi(config: Any) -> float:
    """Upper end of the rising-baseline rule's range (the start of the hydration window)."""
    rb = _fitting_dict(config).get("hydration_rising_baseline") or {}
    return _pair(rb.get("range_cm1"), (750.0, 2800.0))[1]
