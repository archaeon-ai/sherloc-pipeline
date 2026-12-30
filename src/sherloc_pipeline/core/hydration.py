"""Shared hydration settings and point decision. No result files are read, written or removed here."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sherloc_pipeline.core.hydration_mask import HydrationMaskConfig, check_bands
from sherloc_pipeline.core.rising_baseline import (
    RisingBaselineConfig, RisingBaselineResult, rising_baseline_stats,
)
from sherloc_pipeline.models.fitting import FitResult, PeakFit


def hydration_settings(x: np.ndarray, cfg) -> dict[str, Any]:
    """Arguments shared by the point worker and the live map for a given spectral axis."""
    fit_cfg = cfg.fitting or {}
    # Phua et al. (2024) give the O-H search window and FWHM bounds.
    # The pipeline sets the peak center range and pre-fit SNR gate.
    oh_roi = tuple(fit_cfg.get('hydration_fit_range', [2800.0, 3900.0]))
    max_peaks = int(fit_cfg.get('hydration_max_peaks', 2))
    # hydration_min_snr sets the pass_snr flag of hydration components; the pre-fit gate
    # has its own setting, which falls back to hydration_min_snr when absent.
    min_snr = float(fit_cfg.get('hydration_min_snr', 3.0))
    prefit_min_snr = float(fit_cfg.get('hydration_prefit_min_snr', min_snr))
    fwhm_min = float(fit_cfg.get('hydration_fwhm_min_cm1', 50.0))
    fwhm_max = float(fit_cfg.get('hydration_fwhm_max_cm1', 300.0))
    r2_min = float(fit_cfg.get('hydration_r2_min', 0.25))
    center_lo, center_hi = fit_cfg.get('hydration_center_range', [3000.0, 3900.0])

    # Build fit config for hydration (passed to fit_spectrum)
    fit_cfg_oh = dict(fit_cfg)
    fit_cfg_oh['max_peaks'] = max_peaks
    fit_cfg_oh['fit_fwhm_min_initial_cm1'] = fwhm_min
    fit_cfg_oh['filter_fwhm_min_cm1'] = fwhm_min
    fit_cfg_oh['fwhm_max_cm1'] = fwhm_max
    fit_cfg_oh['slit_pref_weight'] = 0.0  # No slit preference for hydration
    fit_cfg_oh['min_snr'] = min_snr
    fit_cfg_oh['r_squared_min'] = r2_min

    oh_mask = (x >= oh_roi[0]) & (x <= oh_roi[1])
    n_edge = 5  # points for endpoint averaging

    # Rising-baseline detector (default on): needs the input before baseline subtraction.
    rising_baseline = RisingBaselineConfig.from_config(cfg)

    return dict(
        x=x, fit_cfg_oh=fit_cfg_oh, oh_roi=oh_roi, oh_mask=oh_mask, n_edge=n_edge,
        prefit_min_snr=prefit_min_snr, r2_min=r2_min, center_lo=center_lo, center_hi=center_hi,
        rising_baseline=rising_baseline, hydration_mask=HydrationMaskConfig.from_config(cfg),
    )


def hydration_fit_failed(result) -> bool:
    """True when no model was obtained and an optimization raised.

    The fitter's ``fit_failed`` also covers sizes that were fitted and then set
    aside. That point was assessed: it has no acceptable band.
    """
    if "fit_failed" not in (getattr(result, "warnings", None) or ()):
        return False
    selection = getattr(result, "selection", None)
    return selection is None or any(size["failed"] for size in selection["sizes"])


@dataclass
class HydrationDecision:
    """The summary and accepted peaks, with the arrays needed for a batch plot.

    ``not_measured`` is None at a point that was not assessed, and ``reason`` says why.
    """

    summary_row: dict[str, Any]
    not_measured: list[int] | None = field(default_factory=list)
    peaks: list[PeakFit] = field(default_factory=list)
    result: FitResult | None = None
    model: np.ndarray | None = None
    line: np.ndarray | None = None
    use: np.ndarray | None = None
    screening: HydrationMaskConfig | None = None
    reason: str | None = None


def decide_hydration(
    point_data: dict[str, Any], *,
    x: np.ndarray, fit_cfg_oh: dict, oh_roi: tuple[float, float], oh_mask: np.ndarray,
    n_edge: int, prefit_min_snr: float, r2_min: float, center_lo: float, center_hi: float,
    rising_baseline: RisingBaselineConfig | None = None, rising_baseline_skip: str = "",
    hydration_mask: HydrationMaskConfig | None = None,
) -> HydrationDecision:
    """Assess one pre-baseline R1 spectrum and return the bands the batch would write."""
    from sherloc_pipeline.core.fitting import fit_hydration_spectrum, hydration_noise, hydration_seed_signal

    point_idx = point_data["point_idx"]
    y_full = point_data["y"]
    summary = dict(point=point_idx, oh_detected=False, oh_r2="", oh_n_accepted=0)
    # Rising-baseline detector: the value and flag go into every summary row. A
    # flagged point is not assessed, so its row leaves the O-H columns empty
    # rather than reporting that no band was found.
    if rising_baseline is not None and rising_baseline.enabled:
        rb = (
            RisingBaselineResult(None, None, None, False, rising_baseline_skip) if rising_baseline_skip
            else rising_baseline_stats(x, y_full, rising_baseline)
        )
        rb_flagged = rb.flagged
        summary.update({
            'oh_assessed': not rb_flagged,
            'b_lowA': '' if rb.b_lowA is None else rb.b_lowA,
            'rise_rel': '' if rb.rise_rel is None else rb.rise_rel,
            'rise_noise': '' if rb.rise_noise is None else rb.rise_noise,
            'rising_baseline_flagged': rb_flagged,
            'rising_baseline_note': 'skipped_rising_baseline' if rb_flagged else rb.note,
        })
        if rb_flagged:
            summary.update(oh_detected="", oh_r2="", oh_n_accepted="")
            return HydrationDecision(summary, not_measured=None, reason="Rising baseline")

    hydration_mask = hydration_mask or HydrationMaskConfig()
    masked = point_data.get("hydration_masked") if hydration_mask.enabled else None
    use = np.ones(x.size, bool) if masked is None else ~masked
    if masked is not None:
        summary.update(oh_channels_masked=int((masked & oh_mask).sum()), oh_not_measured="", oh_low_height="")

    fitted = oh_mask & use
    x_oh = x[fitted]
    y_oh = y_full[fitted]
    if len(x_oh) < 10:
        if masked is not None:
            summary["oh_not_measured"] = "window"
            return HydrationDecision(summary, np.flatnonzero(oh_mask).tolist())
        return HydrationDecision(summary)

    y_bl = hydration_seed_signal(y_oh, n_edge)
    window = fit_cfg_oh.get("hydration_noise_window", (2000.0, 2100.0))
    noise_std = hydration_noise(x[use], y_full[use], window, x_oh, y_bl)
    if noise_std > 0 and float(np.max(y_bl)) / noise_std < prefit_min_snr:
        return HydrationDecision(summary)

    result, model, line = fit_hydration_spectrum(x[use], y_full[use], fit_cfg_oh, oh_roi, noise_std)
    if hydration_fit_failed(result):
        summary.update(oh_assessed=False, oh_detected="", oh_r2="", oh_n_accepted="")
        return HydrationDecision(summary, not_measured=None, reason="O-H fit failed")
    summary["oh_r2"] = result.r2
    if result.r2 < r2_min:
        return HydrationDecision(summary)

    candidates = [i for i, p in enumerate(result.peaks) if center_lo <= p.m_cm1 <= center_hi and p.pass_sharpness]
    not_measured = []
    if masked is not None and candidates:
        # Test every height against the same joint model, including components
        # outside the accepted center range and those that failed sharpness.
        checks = check_bands(x, y_full, use, result.peaks, oh_roi, hydration_mask)
        lost = [result.peaks[i] for i in candidates if not checks[i].measured]
        low = [result.peaks[i] for i in candidates if checks[i].measured and not checks[i].kept]
        summary["oh_not_measured"] = ";".join(f"{p.m_cm1:.1f}" for p in lost)
        summary["oh_low_height"] = ";".join(f"{p.m_cm1:.1f}" for p in low)
        for p in lost:
            not_measured.extend(np.flatnonzero(np.abs(x - p.m_cm1) <= 0.5 * p.fwhm).tolist())
        candidates = [i for i in candidates if checks[i].kept]
    accepted = [result.peaks[i] for i in candidates]
    summary.update(oh_detected=bool(accepted), oh_n_accepted=len(accepted))
    return HydrationDecision(
        summary, sorted(set(not_measured)), accepted, result, model, line, use,
        screening=hydration_mask if masked is not None else None,
    )
