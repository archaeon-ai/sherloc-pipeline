"""Hydration on a live map, from the stored R1 parent to the batch's accepted bands."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from sherloc_pipeline.config import get_config
from sherloc_pipeline.core.hydration import decide_hydration, hydration_settings
from sherloc_pipeline.core.hydration_mask import MASK_METHOD
from sherloc_pipeline.core.mineral_id import classify_hydration_band
from sherloc_pipeline.core.preprocessing import apply_mask_replacement
from sherloc_pipeline.services.cr_masks import CRMaskService
from sherloc_pipeline.services.fitting import _PersistGate, store_snr_floor
from sherloc_pipeline.services.fluor_inputs import interpolation_method, select_stored_mask


def stored_masks(session, parents: dict[str, str]) -> dict:
    """Index both kinds of screening by the point that supplied the spectrum."""
    ml = CRMaskService.get_masks_for_spectra(session, parents.values())
    oh = CRMaskService.get_masks_for_spectra(session, parents.values(), method=MASK_METHOD)
    return {
        point: (select_stored_mask(ml.get(parent)), select_stored_mask(oh.get(parent)))
        for point, parent in parents.items()
    }


def _csv_values(values: np.ndarray) -> np.ndarray:
    """Precision of the batch's normalized and despiked CSV files (%.3f)."""
    return np.char.mod("%.3f", values).astype(float)


def map_hydration_input(raw, x, r1, factor, masks, config):
    """Normalize before ML replacement, as in preprocessing. A missing mask does no replacement."""
    channels = np.flatnonzero(r1)
    y = raw[r1] if len(raw) == len(r1) else raw
    if len(y) != len(channels):
        raise ValueError(f"R1 has {len(y)} samples for {len(channels)} selected channels")
    y = y.astype(float)
    if factor is None:  # upstream-normalized product, with its own axis
        return x, y, None

    x, y = _csv_values(x), _csv_values(y * factor)
    ml, hydration = masks
    if ml is not None and ml.channel_indices:
        from sherloc_pipeline.ml_despike.manifest import DEFAULT_MANIFEST

        lo, hi = DEFAULT_MANIFEST.region_windows["R1"]
        replace = np.isin(channels, ml.channel_indices) & (channels >= lo) & (channels < hi)
        y = _csv_values(apply_mask_replacement(pd.Series(y), replace, interpolation_method(config)).to_numpy())
    masked = None if hydration is None else np.isin(channels, hydration.channel_indices)
    return x, y, masked


def _stored_peaks(decision, fitting):
    """Apply the storage floors to bands the worker would write, including weak bands."""
    posthoc = fitting.get("posthoc_filters") or {}
    gate = _PersistGate(
        domain="hydration", assigner=classify_hydration_band, min_snr=store_snr_floor(fitting),
        fwhm_min=float(fitting.get("reviewable_fwhm_min_cm1", 25.0)), r2_floor=float(posthoc.get("r2_min", 0)),
        organics_fwhm_mins=None, hydration_center_range=posthoc.get("hydration_center_range"),
    )
    if not decision.peaks or decision.result.r2 <= gate.r2_floor:
        return []
    rows = pd.DataFrame([dict(center_cm1=p.m_cm1, snr=p.snr, fwhm_cm1=p.fwhm) for p in decision.peaks])
    peaks = []
    for i, row in gate.reviewable(rows).iterrows():
        assignment = gate.assignment_if_kept(row)
        if assignment is not None:
            p = decision.peaks[i]
            peaks.append(dict(center_cm1=round(p.m_cm1, 2), snr=p.snr, assignment=assignment,
                              fwhm_cm1=round(p.fwhm, 2), amplitude=round(p.a, 2), area=round(p.area, 2),
                              r2=round(decision.result.r2, 4)))
    return peaks


def fit_map_hydration(x, y, config, masked, threshold, point_index):
    """Keep the display threshold separate from the batch decision to store a band."""
    # Map callers can supply just their overrides. Start from the shipped
    # settings so a partial profile has the same gates as a normal run.
    defaults = get_config()
    overrides = config.get("fitting", {})
    fitting = {**defaults.fitting, **overrides}
    # Preserve the batch's fallbacks for profiles that predate separate
    # pre-fit and storage floors. A bundled floor would hide the older key.
    for floor, fallback in (("hydration_prefit_min_snr", "hydration_min_snr"), ("store_min_snr", "min_snr")):
        if fallback in overrides and floor not in overrides:
            fitting.pop(floor, None)
    cfg = SimpleNamespace(
        fitting=fitting,
        preprocessing={**defaults.preprocessing, **config.get("preprocessing", {})},
    )
    settings = hydration_settings(x, cfg)
    point = {"point_idx": point_index, "y": y, "hydration_masked": masked}
    decision = decide_hydration(point, **settings)
    peaks = _stored_peaks(decision, cfg.fitting)
    lost = decision.summary_row.get("oh_not_measured")
    reason = None
    if decision.not_measured is None:
        status, reason = "not_assessed", "Rising baseline"
    else:
        status = "measured" if any(p["snr"] >= threshold for p in peaks) else "below_threshold"
        if lost:
            if not peaks:
                status = "not_measured"
            if lost == "window":
                lo, hi = settings["oh_roi"]
                reason = f"Too few channels over {lo:g}–{hi:g} cm⁻¹"
            else:
                reason = f"Too few fitted channels at {lost.replace(';', ', ')} cm⁻¹"
    return dict(status=status, peaks=peaks, reason=reason,
                screened=masked is not None and settings["hydration_mask"].enabled)
