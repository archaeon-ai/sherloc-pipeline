"""Map Mode fitting service -- thin orchestration wrapper.

Runs per-point spectral fitting across selected domains with
per-point callback for WebSocket streaming. Does NOT rewrite
fitting logic -- wraps existing core functions.

E1 design: sequential per-point fitting (no ProcessPoolExecutor).
Sequential is fine for up to ~200 points at ~0.3s/point = ~60 seconds.
Parallel execution can be added in a later phase.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from sherloc_pipeline.core.baseline import BaselineParams, fit_baseline
from sherloc_pipeline.core.calibration import (
    calculate_loupe_wavelength_wavenumber,
    get_region_wavelength_mask,
)
from sherloc_pipeline.core.fitting import (
    FILTER_FWHM_MIN_CM1_DEFAULT,
    fit_spectrum,
)
from sherloc_pipeline.core.mineral_id import (
    MineralRule,
    assign_min_id,
    classify_organic_band,
    load_mineral_rules,
)
from sherloc_pipeline.core.preprocessing import (
    DespikeParams,
    despike_params_from_config,
    build_weight_vector_from_windows,
    despike_r1_spectrum,
)
from sherloc_pipeline.database.models import ScanORM, ScanPointORM, SpectrumORM
from sherloc_pipeline.models.spectra import resolve_spectrum_type
from sherloc_pipeline.services.cr_masks import CRMaskService
from sherloc_pipeline.services.fitting import _PersistGate
from sherloc_pipeline.services.map_hydration import fit_map_hydration, map_hydration_input, stored_masks
from sherloc_pipeline.services.spectrum_axes import resolve_spectrum_axes

logger = logging.getLogger(__name__)

# Minimum SNR to classify a peak as "measured" (matches map.py _SNR_THRESHOLD)
_SNR_THRESHOLD = 3.0

# How often to emit progress callbacks (every N points or this many seconds)
_PROGRESS_EVERY_N_POINTS = 5
_PROGRESS_EVERY_SECONDS = 2.0

# Point count above which a sequential run is expected to take minutes.
# Matches the E1 design note above (sequential is comfortable to ~200 points).
_LARGE_SCAN_POINTS = 200


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class DomainResult:
    """Per-domain fitting result for a single scan point."""

    status: str  # measured, below_threshold, missing, not_assessed or not_measured
    peaks: list[dict[str, Any]] = field(default_factory=list)
    reason: str | None = None
    screened: bool | None = None
    # Each peak dict contains:
    #   For Raman domains: center_cm1, snr, assignment, fwhm_cm1, amplitude, area
    #   For fluorescence: center_nm, snr, assignment, fwhm_nm, amplitude, area


@dataclass
class PointFitResult:
    """Fitting results for a single scan point across all requested domains."""

    point_index: int
    x: float  # ACI pixel coordinate
    y: float  # ACI pixel coordinate
    results: dict[str, DomainResult]  # domain name -> DomainResult
    # Processing steps not applied to this point, e.g. laser normalization
    # without photodiode data (only with the allow_missing_photodiode opt-out).
    notes: list[str] = field(default_factory=list)


@dataclass
class MapFitSummary:
    """Summary statistics for a completed map fitting run."""

    total_points: int
    detections: dict[str, int]  # domain -> count of points with detections
    elapsed_s: float
    # Points fitted without laser normalization (allow_missing_photodiode opt-out).
    laser_norm_not_applied: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Deduplication helper
# ---------------------------------------------------------------------------


def compute_fit_signature(
    scan_id: str,
    domains: list[str],
    point_indices: list[int] | None,
    profile_id: str | None,
) -> str:
    """Canonical hash for deduplication of map fitting jobs."""
    key = json.dumps(
        {
            "scan_id": scan_id,
            "domains": sorted(domains),
            "points": sorted(point_indices) if point_indices else "all",
            "profile": profile_id or "default",
        },
        sort_keys=True,
    )
    return hashlib.sha256(key.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Spectrum loading helper
# ---------------------------------------------------------------------------


def _load_point_spectra(
    session: Session,
    scan_point_ids: list[str],
    region: str = "R1",
    *,
    skip_unreadable: bool = False,
    mask_parents: dict[str, tuple[SpectrumORM, np.ndarray]] | None = None,
    spectrum_type: str = "dark_subtracted",
) -> dict[str, np.ndarray]:
    """Load spectra for scan points from DB.

    Args:
        session: SQLAlchemy session.
        scan_point_ids: Scan point UUIDs to load.
        region: Detector region ("R1", "R2", "R3").
        spectrum_type: Measured representation resolved from the scan's source.
        mask_parents: When supplied, record the row that carries each point's stored
            masks (``CRMaskService.mask_parent``) and its array. It can differ
            from the one returned here when a point has more than one row.
        skip_unreadable: How to treat a stored blob that will not decode.
            The default, False, lets the decode error out and fail the job
            that asked for it. A corrupt spectrum must not be downgraded to
            a silently absent one: "missing" is how this module reports a
            point that was never measured, so folding corruption into it
            would present damaged Raman data as an ordinary gap in the map,
            with only a server-side warning to say otherwise. Only a caller
            that already reports an unreadable spectrum as a per-point
            outcome passes True. (Fluorescence inputs are loaded by
            ``services.fluor_inputs.load_fluorescence_inputs``, which skips
            an unreadable point the same way.)

    Returns:
        {scan_point_id: intensity_array} for each point that has a spectrum.
    """
    spectra = (
        session.query(SpectrumORM)
        .filter(
            SpectrumORM.scan_point_id.in_(scan_point_ids),
            SpectrumORM.region == region,
            SpectrumORM.spectrum_type == spectrum_type,
        )
        .all()
    )
    result = {}
    carriers: dict[str, str] = {}
    if mask_parents is not None:
        counts = Counter(s.scan_point_id for s in spectra)
        carriers = {
            point: CRMaskService.mask_parent(session, point, region, spectrum_type).id
            for point, n in counts.items() if n > 1
        }
    for s in spectra:
        try:
            data = np.frombuffer(zlib.decompress(s.intensities), dtype=np.float32)
        except Exception as exc:
            if not skip_unreadable:
                # Logged before re-raising because the exception itself
                # ("Error -3 while decompressing data") does not say which
                # point is damaged, and that is the first thing an operator
                # needs when the fit reports a failure.
                logger.error(
                    "Unreadable %s spectrum for scan point %s: %s",
                    region,
                    s.scan_point_id,
                    exc,
                )
                raise
            logger.warning(
                "Skipping unreadable %s spectrum for scan point %s: %s",
                region,
                s.scan_point_id,
                exc,
            )
            continue
        result[s.scan_point_id] = data
        if mask_parents is not None and carriers.get(s.scan_point_id, s.id) == s.id:
            mask_parents[s.scan_point_id] = (s, data)
    return result


def _resolve_map_axes(session, scan, scan_point_ids, spectrum_type, regions):
    """Stored axes shared by these points' rows (services/spectrum_axes.py).

    Returns None when no point has every region, so those points report
    missing as before. Rows on differing axes raise, failing the job rather
    than fitting on a guessed axis.
    """
    rows = (
        session.query(SpectrumORM)
        .filter(
            SpectrumORM.scan_point_id.in_(scan_point_ids),
            SpectrumORM.region.in_(regions),
            SpectrumORM.spectrum_type == spectrum_type,
        )
        .all()
    )
    by_point: dict[str, list] = {}
    for row in rows:
        by_point.setdefault(row.scan_point_id, []).append(row)
    complete = [r for point_rows in by_point.values() if len(point_rows) == len(regions) for r in point_rows]
    if not complete:
        return None
    return resolve_spectrum_axes(scan, complete, "R123" if len(regions) == 3 else regions[0])


def _fallback_fluor_wavelength(session, scan_point_id, spectrum_type):
    """Full-readout wavelength axis for a fluorescence fit called on its own."""
    if spectrum_type == "laser_normalized":
        point = session.get(ScanPointORM, scan_point_id)
        scan = session.get(ScanORM, point.scan_id) if point is not None else None
        if scan is not None:
            axes = _resolve_map_axes(session, scan, [scan_point_id], spectrum_type, ("R1", "R2", "R3"))
            if axes is not None:
                return axes.wavelength
    wavelength, _ = calculate_loupe_wavelength_wavenumber(n_channels=2148)
    return wavelength


# Domains fitted on the non-despiked spectrum: sharp mineral peaks can be hit
# by despiking. Organics use the map's live despike. Hydration follows
# the batch path separately, using the stored ML and O-H masks.
_NON_DESPIKED_DOMAINS = frozenset({"minerals"})


def _preprocess_r1_intensity(
    wavenumber_r1: np.ndarray,
    intensity_r1: np.ndarray,
    baseline_params: BaselineParams | None = None,
    baseline_weights: np.ndarray | None = None,
    despike_params: DespikeParams | None = None,
    despike: bool = True,
) -> np.ndarray:
    """Despike (when ``despike``) + baseline-correct one point's R1 intensity.

    Both steps depend only on the point's spectrum and on whether the domain
    is despiked (see ``_NON_DESPIKED_DOMAINS``), so callers fitting several
    domains compute it once per variant instead of once per domain.

    ``despike_params`` must come from
    :func:`core.preprocessing.despike_params_from_config` so map mode despikes
    with the same parameters as the CLI pipeline; ``None`` falls back to the
    dataclass defaults for callers with no config in hand.
    """
    y = intensity_r1.astype(np.float64)
    if despike:
        try:
            despike_params = despike_params or DespikeParams()
            series = pd.Series(intensity_r1, index=wavenumber_r1)
            despiked, _ = despike_r1_spectrum(series, despike_params, raman_shift=wavenumber_r1)
            y = despiked.values.astype(np.float64)
        except Exception:
            # If despiking fails, use raw intensity
            pass

    if baseline_params is not None:
        try:
            bl_series = pd.Series(y, index=wavenumber_r1.astype(np.float64))
            corrected, _ = fit_baseline(bl_series, baseline_params, weights=baseline_weights)
            y = corrected.values.astype(np.float64)
        except Exception:
            logger.debug("Baseline correction failed, using despiked data")

    return y


# ---------------------------------------------------------------------------
# Domain fitting helpers
# ---------------------------------------------------------------------------


def _accepted_raman_peaks(result, gate: _PersistGate, rejections: list[str]):
    """Check the live mineral or organic fit before rounding any displayed values."""
    def reject(peak, rule):
        rejections.append(f"{gate.domain} {peak.m_cm1:.1f} cm⁻¹ rejected ({rule})")

    candidates = []
    for peak in result.peaks:
        if not peak.pass_snr:
            reject(peak, "fit SNR")
        elif not peak.pass_fwhm:
            reject(peak, "fit FWHM")
        elif not peak.pass_r2:
            reject(peak, "fit R²")
        elif not peak.pass_sharpness:
            reject(peak, "sharpness")
        elif gate.rejects_r2(result.r2):
            reject(peak, "storage R²")
        else:
            candidates.append(peak)

    if not candidates:
        return
    rows = pd.DataFrame([
        dict(center_cm1=p.m_cm1, snr=p.snr, fwhm_cm1=p.fwhm) for p in candidates
    ])
    reviewable = gate.reviewable(rows)
    for i, peak in enumerate(candidates):
        if i not in reviewable.index:
            reject(peak, "storage SNR" if peak.snr < gate.min_snr else "storage FWHM")
            continue
        assignment = gate.assignment_if_kept(reviewable.loc[i])
        if assignment is None:
            reject(peak, f"{gate.assigner(peak.m_cm1)} FWHM")
            continue
        yield peak, assignment


def _fit_raman_domain(
    wavenumber_r1: np.ndarray,
    intensity_r1: np.ndarray,
    config: dict,
    domain: str,
    *,
    baseline_params: BaselineParams | None = None,
    baseline_weights: np.ndarray | None = None,
    preprocessed: bool = False,
    hydration_masked: np.ndarray | None = None,
    point_index: int = 0,
    rejections: list[str] | None = None,
) -> DomainResult:
    """Fit a single Raman domain (minerals, organics, or hydration) for one point.

    Args:
        wavenumber_r1: Calibrated wavenumber array (R1 region only, 523 channels).
        intensity_r1: Dark-subtracted intensity array (R1 region only).
        config: Full pipeline config dict.
        domain: One of "minerals", "organics", "hydration".
        point_index: Index of this point in the scan.
        rejections: Collect the first failed rule per band for the map job log.
        hydration_masked: Excluded channels on the pre-baseline hydration input.
        baseline_params: asPLS baseline parameters (or None to skip).
        baseline_weights: Weight vector for asPLS (protect peak windows).
        preprocessed: When True, ``intensity_r1`` has already been
            prepared by ``_preprocess_r1_intensity`` with the variant this
            domain needs (despiked unless in ``_NON_DESPIKED_DOMAINS``) and
            both steps are skipped here. Callers fitting several
            domains for the same point should preprocess once.

    Returns:
        DomainResult with fitted peaks or "missing"/"below_threshold" status.
    """
    fitting_cfg = config.get("fitting", {})

    x = wavenumber_r1.astype(np.float64)
    if domain == "hydration":
        return DomainResult(**fit_map_hydration(x, intensity_r1, config, hydration_masked, _SNR_THRESHOLD, point_index))
    if preprocessed:
        y = intensity_r1.astype(np.float64)
    else:
        y = _preprocess_r1_intensity(
            wavenumber_r1, intensity_r1, baseline_params, baseline_weights,
            despike_params=despike_params_from_config(config),
            despike=domain not in _NON_DESPIKED_DOMAINS,
        )

    # Build domain-specific config
    if domain == "minerals":
        roi = tuple(fitting_cfg.get("r1_fit_range", [700, 1200]))
        cfg = {
            "r1_fit_range": list(roi),
            "fit_fwhm_min_initial_cm1": fitting_cfg.get("fit_fwhm_min_initial_cm1", 22),
            "filter_fwhm_min_cm1": fitting_cfg.get("filter_fwhm_min_cm1", FILTER_FWHM_MIN_CM1_DEFAULT),
            "fwhm_max_cm1": fitting_cfg.get("fwhm_max_cm1", 90),
            "slit_width_cm1_default": fitting_cfg.get("slit_width_cm1_default", 34.1),
            "slit_pref_weight": fitting_cfg.get("slit_pref_weight", 0.2),
            "low_fwhm_edge_penalty": fitting_cfg.get("low_fwhm_edge_penalty", 0.1),
            "max_peaks": fitting_cfg.get("max_peaks", 5),
            "peak_separation_cm1": fitting_cfg.get("peak_separation_cm1", 25),
            "r_squared_min": fitting_cfg.get("r_squared_min", 0.25),
            "min_snr": fitting_cfg.get("min_snr", 3.0),
            "min_seed_snr": fitting_cfg.get("min_seed_snr", 2.0),
            "min_display_snr": fitting_cfg.get("min_display_snr", 2.0),
            "min_amp_sigma_multiplier": fitting_cfg.get("min_amp_sigma_multiplier", 0.3),
            "noise_estimation": fitting_cfg.get("noise_estimation", {"window": [2000.0, 2100.0]}),
            "parsimony": fitting_cfg.get("parsimony", {}),
            "posthoc_filters": fitting_cfg.get("posthoc_filters", {}),
        }
        # Same rule source as the batch and spatial paths (issue #125).
        library_path = fitting_cfg.get("library_path")
        mineral_rules = load_mineral_rules(
            Path(library_path) if library_path else None,
            inline_rules=fitting_cfg.get("mineral_rules"),
        )
        assign_fn = lambda center: assign_min_id(center, mineral_rules)

    elif domain == "organics":
        roi = tuple(fitting_cfg.get("organics_fit_range", [1250, 1850]))
        fwhm_bounds = fitting_cfg.get("organics_fwhm_bounds", [40, 200])
        cfg = {
            "r1_fit_range": list(roi),
            "fit_fwhm_min_initial_cm1": fwhm_bounds[0],
            "filter_fwhm_min_cm1": fwhm_bounds[0],
            "fwhm_max_cm1": fwhm_bounds[1],
            "slit_width_cm1_default": fitting_cfg.get("slit_width_cm1_default", 34.1),
            "slit_pref_weight": 0.0,  # No slit preference for organics
            "low_fwhm_edge_penalty": 0.0,
            "max_peaks": fitting_cfg.get("organics_max_peaks", 2),
            "peak_separation_cm1": fitting_cfg.get("peak_separation_cm1", 25),
            "r_squared_min": fitting_cfg.get("organics_r2_min", 0.25),
            "min_snr": fitting_cfg.get("organics_min_snr", 2.0),
            "min_seed_snr": fitting_cfg.get("organics_min_snr", 2.0),
            "min_display_snr": fitting_cfg.get("min_display_snr", 2.0),
            "min_amp_sigma_multiplier": fitting_cfg.get("min_amp_sigma_multiplier", 0.3),
            "noise_estimation": fitting_cfg.get("noise_estimation", {"window": [2000.0, 2100.0]}),
            "parsimony": fitting_cfg.get("parsimony", {}),
            "posthoc_filters": fitting_cfg.get("posthoc_filters", {}),
        }
        assign_fn = classify_organic_band

    else:
        return DomainResult(status="missing")

    # Run fitting
    try:
        fit_result, _ = fit_spectrum(
            x, y, cfg, roi=roi,
            negative_spike_sigma=(
                fitting_cfg.get("minerals_negative_spike_sigma") if domain == "minerals" else None
            ),
        )
    except Exception as exc:
        logger.debug("Raman fit failed for domain=%s: %s", domain, exc)
        return DomainResult(status="missing")

    if not fit_result.peaks:
        return DomainResult(status="below_threshold")

    # Convert peaks to dicts with assignments
    peaks = []
    has_detection = False
    gate = _PersistGate.from_config(domain, assign_fn, fitting_cfg)
    for p, assignment in _accepted_raman_peaks(fit_result, gate, rejections if rejections is not None else []):
        peak_dict = {
            "center_cm1": round(p.m_cm1, 2),
            "snr": round(p.snr, 2),
            "assignment": assignment,
            "fwhm_cm1": round(p.fwhm, 2),
            "amplitude": round(p.a, 2),
            "area": round(p.area, 2),
            "r2": round(fit_result.r2, 4),
        }
        peaks.append(peak_dict)
        if p.snr >= _SNR_THRESHOLD:
            has_detection = True
        else:
            # The rounded SNR can read 3.00 and cannot show this by itself.
            peak_dict["below_threshold"] = True

    if not peaks:
        return DomainResult(status="below_threshold")

    status = "measured" if has_detection else "below_threshold"
    return DomainResult(status=status, peaks=peaks)


def _fit_fluorescence_domain(
    session: Session,
    scan_point_id: str,
    config: dict,
    preloaded_parts: dict[str, np.ndarray] | None = None,
    saturation_scale: float = 1.0,
    *, spectrum_type: str = "dark_subtracted",
    wavelength: np.ndarray | None = None,
) -> DomainResult:
    """Fit fluorescence for a single scan point using R2+R3 spectra.

    Args:
        session: DB session for loading R2/R3 spectra.
        scan_point_id: UUID of the scan point.
        config: Full pipeline config dict.
        preloaded_parts: ``{region: intensity}`` from a batched load; when
            supplied the per-point queries are skipped entirely.
        saturation_scale: The laser-normalization factor applied to
            ``preloaded_parts`` (1.0 when unscaled). The saturation threshold is
            in detector counts, so it is scaled by the same factor.
        spectrum_type: Measured representation for the per-point fallback.
        wavelength: Full-readout axis; None resolves it from the point's rows.

    Returns:
        DomainResult with fitted fluorescence peaks.
    """
    from sherloc_pipeline.core.fluor_fitting import fit_fluorescence_spectrum
    from sherloc_pipeline.core.fluor_id import assign_fluor_group
    from sherloc_pipeline.core.r123_stitching import stitch_r123_spectrum
    from sherloc_pipeline.services import fluor_inputs

    fluor_cfg = config.get("fluorescence_fitting", {})

    # Load R1, R2, R3 and stitch
    parts: dict[str, np.ndarray] = {}
    for region in ("R1", "R2", "R3"):
        if preloaded_parts is not None:
            arr = preloaded_parts.get(region)
            if arr is None:
                return DomainResult(status="missing")
            parts[region] = arr
            continue
        sp = (
            session.query(SpectrumORM)
            .filter(
                SpectrumORM.scan_point_id == scan_point_id,
                SpectrumORM.region == region,
                SpectrumORM.spectrum_type == spectrum_type,
            )
            .first()
        )
        if sp is None:
            return DomainResult(status="missing")
        parts[region] = np.frombuffer(zlib.decompress(sp.intensities), dtype=np.float32)

    try:
        stitched = stitch_r123_spectrum(parts["R1"], parts["R2"], parts["R3"])
    except ValueError:
        return DomainResult(status="missing")

    # Full 2148-channel axis: the caller's (PDS embedded), else Loupe calibration
    if wavelength is None:
        wavelength = _fallback_fluor_wavelength(session, scan_point_id, spectrum_type)

    # Extract fluorescence range (R2+R3 region)
    # fit_fluorescence_spectrum handles the range internally, but we need
    # the full wavelength and stitched intensity arrays
    try:
        result = fit_fluorescence_spectrum(
            wavelength=wavelength,
            intensity=stitched.astype(np.float64),
            fit_range=tuple(fluor_cfg.get("fit_range", [276.0, 357.0])),
            position_bounds=tuple(fluor_cfg.get("position_bounds", [270.0, 357.0])),
            fwhm_range=tuple(fluor_cfg.get("fwhm_range", [7.0, 35.0])),
            min_peak_separation=fluor_cfg.get("min_peak_separation", 15.0),
            max_peaks=fluor_cfg.get("max_peaks", 4),
            snr_threshold=fluor_cfg.get("snr_threshold", 10.0),
            min_fwhm_nm=fluor_cfg.get("min_fwhm_nm", 8.0),
            noise_window=tuple(fluor_cfg.get("noise_window", [261.5, 262.3])),
            saturation_threshold=fluor_inputs.scaled_saturation_threshold(
                float(fluor_cfg.get("saturation_threshold", 60000.0)), saturation_scale
            ),
            saturation_channel_limit=fluor_cfg.get("saturation_channel_limit", 5),
            overlap_exclusion=tuple(fluor_cfg.get("overlap_exclusion", [337.4, 338.4])),
        )
    except Exception as exc:
        logger.debug("Fluorescence fit failed: %s", exc)
        return DomainResult(status="missing")

    if not result.peaks or result.fit_skipped:
        return DomainResult(status="below_threshold")

    peaks = []
    has_detection = False
    for p in result.peaks:
        group = assign_fluor_group(p.center_nm)
        peak_dict = {
            "center_nm": round(p.center_nm, 2),
            "snr": round(p.snr, 2),
            "assignment": group,
            "fwhm_nm": round(p.fwhm_nm, 2),
            "amplitude": round(p.amplitude, 2),
            "area": round(p.area, 2),
        }
        peaks.append(peak_dict)
        has_detection = True  # fluorescence peaks already pass SNR threshold

    if not peaks:
        return DomainResult(status="below_threshold")

    status = "measured" if has_detection else "below_threshold"
    return DomainResult(status=status, peaks=peaks)


# ---------------------------------------------------------------------------
# Main service
# ---------------------------------------------------------------------------


LASER_NORM_NOT_APPLIED = "laser_norm: not applied (no photodiode)"
FLUOR_NOT_DESPIKED = "fluorescence: fitted non-despiked input (no current ML-despiked rows)"
FLUOR_LASER_NORM_NOT_APPLIED = "fluorescence laser_norm: not applied (no photodiode)"


def _load_fluorescence_inputs(
    session: Session, scan_points, config: dict, scan_id: str,
    *, spectrum_type: str = "dark_subtracted",
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, list[str]], dict[str, float]]:
    """Fluorescence inputs for map mode, chosen and normalized as the point path does.

    The laser-normalization factors use the whole scan's maximum photodiode
    reading, as the point fitter and the Raman map path do, so fitting a subset
    of points scales them the same as fitting the full scan.

    Returns ``({scan_point_id: {region: intensity}}, {scan_point_id: [notes]},
    {scan_point_id: scale})``, where scale is the laser-normalization factor
    applied to that point (1.0 when unscaled).
    A point absent from the first dict has no readable R1-R3 and reports a
    missing domain (services/fluor_inputs.py).
    """
    from sherloc_pipeline.services import fluor_inputs

    chosen = fluor_inputs.load_fluorescence_inputs(
        session, [sp.id for sp in scan_points], spectrum_type=spectrum_type
    )
    normalize = spectrum_type != "laser_normalized" and fluor_inputs.laser_normalize_enabled(config)
    factors = fluor_inputs.laser_normalization_factors(
        dict(
            session.query(ScanPointORM.id, ScanPointORM.photodiode_mean)
            .filter(ScanPointORM.scan_id == scan_id)
            .all()
        )
    ) if normalize else {}
    parts: dict[str, dict[str, np.ndarray]] = {}
    notes: dict[str, list[str]] = {}
    scales: dict[str, float] = {}
    for sp_id, entry in chosen.items():
        arrays = entry["arrays"]
        point_notes = [] if entry["despiked"] else [FLUOR_NOT_DESPIKED]
        if normalize:
            arrays, scaled = fluor_inputs.apply_fluorescence_laser_normalization(
                arrays, factors.get(sp_id)
            )
            if scaled:
                scales[sp_id] = float(factors[sp_id])
            else:
                point_notes.append(FLUOR_LASER_NORM_NOT_APPLIED)
        parts[sp_id] = arrays
        notes[sp_id] = point_notes
    return parts, notes, scales


def allow_missing_photodiode(config: dict) -> bool:
    """preprocessing.laser_normalization.allow_missing_photodiode (default False)."""
    pre = config.get("preprocessing", {}) or {}
    return bool((pre.get("laser_normalization", {}) or {}).get("allow_missing_photodiode", False))


class MapFitService:
    """Orchestrates per-point spectral fitting for Map Mode.

    Sequential E1 implementation: fits points one at a time with callbacks
    for real-time WebSocket streaming.
    """

    def __init__(self, config: dict):
        self.config = config

    def run_map_fit(
        self,
        session: Session,
        scan_id: str,
        domains: list[str],
        point_indices: list[int] | None,
        point_coords: dict[int, tuple[float, float]],
        on_point_fitted: Callable[[PointFitResult], None],
        on_progress: Callable[[int, int, float, float], None],
        on_log: Callable[[int, str], None],
        cancel_event: threading.Event,
    ) -> MapFitSummary:
        """Run per-point fitting across the requested domains.

        Args:
            session: SQLAlchemy session (owned by the caller / fitting thread).
            scan_id: UUID of the scan to fit.
            domains: List of domains to fit (minerals, organics, hydration, fluorescence).
            point_indices: Subset of points to fit, or None for all points.
            point_coords: {point_index: (aci_x, aci_y)} from resolve_display_coordinates.
            on_point_fitted: Called after each point with the per-point result.
            on_progress: Called periodically with (fitted, total, elapsed_s, eta_s).
            on_log: Called per-point with (point_index, summary_message).
            cancel_event: Set by the WebSocket handler to request cancellation.

        Returns:
            MapFitSummary with aggregate statistics.
        """
        # Direct service callers may bypass request validation. Fit each
        # domain once, retaining the caller's requested order.
        domains = list(dict.fromkeys(domains))
        t_start = time.monotonic()

        # Query scan points (all or subset)
        query = (
            session.query(ScanPointORM)
            .filter(ScanPointORM.scan_id == scan_id)
            .order_by(ScanPointORM.point_index)
        )
        if point_indices is not None:
            query = query.filter(ScanPointORM.point_index.in_(point_indices))
        scan_points = query.all()

        total = len(scan_points)
        if total == 0:
            return MapFitSummary(total_points=0, detections={}, elapsed_s=0.0)

        # Setup below eagerly loads every point's spectra for the whole
        # scan, which on a large scan is the single most expensive step
        # here. Check for cancellation before paying for it, not only in
        # the per-point loop underneath it.
        if cancel_event.is_set():
            logger.info("Map fit cancelled before spectra load for scan %s", scan_id)
            return MapFitSummary(
                total_points=0,
                detections={d: 0 for d in domains},
                elapsed_s=round(time.monotonic() - t_start, 2),
            )

        # Announce the scale of the run up front. Fitting is sequential, so
        # a large scan is minutes of work, not seconds — say so instead of
        # letting the client guess whether anything is happening.
        scale_msg = f"Fitting {total} points x {len(domains)} domain(s): {', '.join(domains)}"
        if total > _LARGE_SCAN_POINTS:
            scale_msg += (
                f" — large scan (>{_LARGE_SCAN_POINTS} points), expect several minutes"
            )
        logger.info("[map-fit] %s", scale_msg)
        try:
            on_log(-1, scale_msg)
        except Exception:
            pass

        # Pre-load R1 spectra in batch for efficiency
        raman_domains = [d for d in domains if d in ("minerals", "organics", "hydration")]
        sp_ids = [sp.id for sp in scan_points]
        spectrum_type = resolve_spectrum_type(session.get(ScanORM, scan_id))
        r1_spectra: dict[str, np.ndarray] = {}
        parents: dict[str, tuple[SpectrumORM, np.ndarray]] = {}
        if raman_domains:
            r1_spectra = _load_point_spectra(
                session, sp_ids, region="R1", spectrum_type=spectrum_type, mask_parents=parents,
            )
        hydration_masks = (
            stored_masks(session, {point: row.id for point, (row, _) in parents.items()})
            if "hydration" in domains and spectrum_type == "dark_subtracted" else {}
        )

        # Fluorescence inputs for every point in one batch: the ML-despiked
        # R1-R3 rows when current, else the measured rows, then the laser
        # normalization stage (same choice as the point fitter).
        fluor_spectra: dict[str, dict[str, np.ndarray]] = {}
        fluor_notes: dict[str, list[str]] = {}
        fluor_scales: dict[str, float] = {}
        if "fluorescence" in domains:
            fluor_spectra, fluor_notes, fluor_scales = _load_fluorescence_inputs(
                session, scan_points, self.config, scan_id, spectrum_type=spectrum_type
            )

        # Calibration: compute once. PDS rows carry their product's own
        # wavelength array, which the point view uses; fit on that axis too.
        wavelength, wavenumber = calculate_loupe_wavelength_wavenumber(n_channels=2148)
        r1_mask = get_region_wavelength_mask(wavelength, "R1")
        fluor_wavelength = wavelength
        if spectrum_type == "laser_normalized":
            scan = session.get(ScanORM, scan_id)
            if raman_domains:
                axes = _resolve_map_axes(session, scan, sp_ids, spectrum_type, ("R1",))
                if axes is not None:
                    wavelength, wavenumber, r1_mask = axes.wavelength, axes.wavenumber, axes.mask
            if "fluorescence" in domains:
                axes = _resolve_map_axes(session, scan, sp_ids, spectrum_type, ("R1", "R2", "R3"))
                if axes is not None:
                    fluor_wavelength = axes.wavelength
        wavenumber_r1 = wavenumber[r1_mask]

        # --- Preprocessing setup (laser norm, background, baseline) ---
        # PDS spectra are already normalized upstream; only Loupe needs
        # photodiode readings and the map-mode normalization stage.
        pd_map: dict[int, float] = {}
        max_pd = 0.0
        if raman_domains and spectrum_type != "laser_normalized":
            pd_rows = (
                session.query(ScanPointORM.point_index, ScanPointORM.photodiode_mean)
                .filter(ScanPointORM.scan_id == scan_id)
                .all()
            )
            pd_map = {
                p.point_index: p.photodiode_mean
                for p in pd_rows
                if p.photodiode_mean is not None and p.photodiode_mean > 0
            }
            if pd_map:
                max_pd = max(pd_map.values())
                print(f"[map-fit] Laser normalization: {len(pd_map)} points, max_pd={max_pd:.1f}", flush=True)
            no_photodiode = [sp.point_index for sp in scan_points if sp.point_index not in pd_map]
            if no_photodiode and not allow_missing_photodiode(self.config):
                shown = ", ".join(str(i) for i in no_photodiode[:10]) + (" ..." if len(no_photodiode) > 10 else "")
                raise ValueError(
                    f"Laser normalization needs photodiode_mean > 0 for every requested point; "
                    f"{len(no_photodiode)} of {total} have none (points {shown}). Set "
                    "preprocessing.laser_normalization.allow_missing_photodiode to fit them "
                    "unnormalized; each such point then records it."
                )
        else:
            no_photodiode = []

        # Baseline correction: asPLS params + weight vector
        bl_params: BaselineParams | None = None
        bl_weights: np.ndarray | None = None
        despike_params = despike_params_from_config(self.config)
        if any(domain != "hydration" for domain in raman_domains):
            pre_cfg = self.config.get("preprocessing", {})
            bl_cfg = pre_cfg.get("baseline", {})
            bl_params = BaselineParams(
                lam=bl_cfg.get("lam", 1e6),
                asymmetric_coef=bl_cfg.get("asymmetric_coef", 0.01),
                iters=bl_cfg.get("iters", 10),
                diff_order=bl_cfg.get("diff_order", 2),
                tol=bl_cfg.get("tol", 1e-3),
            )
            keep_windows = bl_cfg.get("keep_windows", [
                [600.0, 1130.0], [1300.0, 1720.0], [3000.0, 3800.0],
            ])
            keep_weight = bl_cfg.get("keep_weight", 0.01)
            bl_weights = build_weight_vector_from_windows(
                wavenumber_r1,
                keep_windows=[tuple(w) for w in keep_windows],
                default_weight=1.0,
                keep_weight=keep_weight,
            )

        # Emit preprocessing summary to terminal + WebSocket log
        if raman_domains:
            prep_parts = []
            if spectrum_type == "laser_normalized":
                prep_parts.append("laser_norm(applied upstream)")
            if pd_map:
                prep_parts.append(f"laser_norm(max_pd={max_pd:.0f}, {len(pd_map)} pts)")
            if no_photodiode:
                prep_parts.append(f"{len(no_photodiode)} requested pts have no photodiode (fitted unnormalized)")
            if bl_params is not None:
                prep_parts.append(f"baseline(asPLS lam={bl_params.lam:.0e}, iters={bl_params.iters})")
            if "hydration" in raman_domains:
                prep_parts.append("O-H fitted before baseline subtraction")
            # Map mode fits single points, which are never background-subtracted.
            prep_msg = f"Preprocessing: {', '.join(prep_parts)}"
            print(f"[map-fit] {prep_msg}", flush=True)
            try:
                on_log(-1, prep_msg)
            except Exception:
                pass

        no_photodiode_set = set(no_photodiode)
        # Points actually fitted from an R1 spectrum without normalization.
        laser_norm_not_applied: list[int] = []
        detections: dict[str, int] = {d: 0 for d in domains}
        last_progress_time = t_start
        fitted_count = 0

        for sp in scan_points:
            if cancel_event.is_set():
                logger.info("Map fit cancelled at point %d/%d", fitted_count, total)
                break

            point_index = sp.point_index
            coords = point_coords.get(point_index, (0.0, 0.0))
            domain_results: dict[str, DomainResult] = {}
            notes: list[str] = []
            rejections: list[str] = []

            # Fit each requested Raman domain
            if sp.id in r1_spectra and raman_domains:
                raw_intensity = r1_spectra[sp.id].copy()

                # Laser normalization: correct for laser power variation
                pd_val = pd_map.get(point_index)
                if pd_val and max_pd > 0:
                    raw_intensity = raw_intensity * (max_pd / pd_val)
                elif point_index in no_photodiode_set:
                    notes.append(LASER_NORM_NOT_APPLIED)
                    laser_norm_not_applied.append(point_index)

                # Apply R1 wavelength mask
                if len(raw_intensity) >= len(r1_mask):
                    intensity_r1 = raw_intensity[r1_mask]
                else:
                    intensity_r1 = raw_intensity

                # Only minerals and organics use the map's baseline correction.
                prepped_by_variant: dict[bool, np.ndarray] = {}
                for domain in raman_domains:
                    try:
                        if domain == "hydration":
                            factor = None if spectrum_type == "laser_normalized" else (max_pd / pd_val if pd_val else 1.0)
                            _, raw_r1 = parents.get(sp.id, (None, r1_spectra[sp.id]))
                            axis, signal, masked = map_hydration_input(
                                raw_r1, wavenumber_r1, r1_mask, factor,
                                hydration_masks.get(sp.id, (None, None)), self.config,
                            )
                            result = _fit_raman_domain(
                                axis, signal, self.config, domain, hydration_masked=masked, point_index=point_index,
                            )
                        else:
                            despike = domain not in _NON_DESPIKED_DOMAINS
                            if despike not in prepped_by_variant:
                                try:
                                    prepped_by_variant[despike] = _preprocess_r1_intensity(
                                        wavenumber_r1, intensity_r1, bl_params, bl_weights,
                                        despike_params=despike_params, despike=despike,
                                    )
                                except Exception:
                                    logger.debug("Preprocessing failed for point %d", point_index)
                                    prepped_by_variant[despike] = intensity_r1.astype(np.float64)
                            result = _fit_raman_domain(
                                wavenumber_r1, prepped_by_variant[despike], self.config, domain,
                                baseline_params=bl_params, baseline_weights=bl_weights, preprocessed=True,
                                rejections=rejections,
                            )
                    except Exception as exc:
                        logger.debug(
                            "Raman domain %s failed for point %d: %s",
                            domain,
                            point_index,
                            exc,
                        )
                        result = (DomainResult(status="not_assessed", reason="O-H fit failed")
                                  if domain == "hydration" else DomainResult(status="missing"))
                    domain_results[domain] = result
                    if result.status == "measured":
                        detections[domain] += 1
            else:
                # No R1 spectrum available
                for domain in raman_domains:
                    domain_results[domain] = (
                        DomainResult(status="not_assessed", reason="No R1 spectrum")
                        if domain == "hydration" else DomainResult(status="missing")
                    )

            # Fit fluorescence if requested
            if "fluorescence" in domains:
                try:
                    fluor_result = _fit_fluorescence_domain(
                        session,
                        sp.id,
                        self.config,
                        preloaded_parts=fluor_spectra.get(sp.id, {}),
                        saturation_scale=fluor_scales.get(sp.id, 1.0),
                        spectrum_type=spectrum_type,
                        wavelength=fluor_wavelength,
                    )
                except Exception as exc:
                    logger.debug(
                        "Fluorescence failed for point %d: %s", point_index, exc
                    )
                    fluor_result = DomainResult(status="missing")
                domain_results["fluorescence"] = fluor_result
                notes.extend(fluor_notes.get(sp.id, []))
                if fluor_result.status == "measured":
                    detections["fluorescence"] += 1

            # Build result and emit callbacks
            point_result = PointFitResult(
                point_index=point_index,
                x=coords[0],
                y=coords[1],
                results=domain_results,
                notes=notes,
            )
            for note in point_result.notes:
                try:
                    on_log(point_index, note)
                except Exception:
                    pass

            try:
                on_point_fitted(point_result)
            except Exception:
                logger.debug("on_point_fitted callback failed for point %d", point_index)

            fitted_count += 1
            elapsed = time.monotonic() - t_start

            # Log summary — show ALL detected peaks, not just the best
            peak_parts = []
            r2_parts = []
            for d, dr in domain_results.items():
                if dr.status == "measured" and dr.peaks:
                    r2 = dr.peaks[0].get("r2")
                    if r2 is not None:
                        r2_parts.append(f" {d} R²={r2:.3f}")
                    for pk in sorted(dr.peaks, key=lambda p: p.get("snr", 0), reverse=True):
                        assignment = pk.get("assignment", "?")
                        center = pk.get("center_cm1") or pk.get("center_nm")
                        snr = pk.get("snr", 0)
                        fwhm = pk.get("fwhm_cm1") or pk.get("fwhm_nm")
                        unit = "cm⁻¹" if pk.get("center_cm1") else "nm"
                        fwhm_str = f" FWHM={fwhm:.1f}" if fwhm else ""
                        peak_parts.append(f"{assignment}({center:.0f}{unit} SNR={snr:.1f}{fwhm_str})")
                elif dr.status == "below_threshold":
                    peak_parts.append(f"{d}:below_thresh")
                elif dr.reason:
                    peak_parts.append(f"{d}: {dr.reason}")
            peak_parts.extend(rejections)
            r2_str = ",".join(r2_parts)
            if peak_parts:
                log_msg = f"Pt {point_index}/{total}: {', '.join(peak_parts)}{r2_str}"
            else:
                log_msg = f"Pt {point_index}/{total}: no detections"

            try:
                on_log(point_index, log_msg)
            except Exception:
                pass

            # Progress callback (every N points or every 2 seconds)
            now = time.monotonic()
            if (
                fitted_count % _PROGRESS_EVERY_N_POINTS == 0
                or (now - last_progress_time) >= _PROGRESS_EVERY_SECONDS
                or fitted_count == total
            ):
                if fitted_count > 0:
                    rate = fitted_count / elapsed if elapsed > 0 else 0
                    eta = (total - fitted_count) / rate if rate > 0 else 0.0
                else:
                    eta = 0.0

                try:
                    on_progress(fitted_count, total, elapsed, eta)
                except Exception:
                    pass
                last_progress_time = now

        elapsed_total = time.monotonic() - t_start
        return MapFitSummary(
            total_points=fitted_count,
            detections=detections,
            elapsed_s=round(elapsed_total, 2),
            laser_norm_not_applied=sorted(laser_norm_not_applied),
        )
