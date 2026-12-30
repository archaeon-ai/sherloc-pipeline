"""Stateless interactive calculations with the Workbench's parameters and result policy."""

import hashlib
import json
import logging
import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Generic, Literal, Optional, TypeVar

import numpy as np
import pandas as pd
from scipy import interpolate

from sherloc_pipeline.core.baseline import BaselineParams
from sherloc_pipeline.core.fitting import (
    compute_r2,
    hydration_parsimony,
    multi_gaussian,
)
from sherloc_pipeline.core.fluor_id import assign_fluor_group
from sherloc_pipeline.core.mineral_id import (
    assign_min_id,
    classify_hydration_band,
    classify_organic_band,
)
from sherloc_pipeline.core.preprocessing import DespikeParams
from sherloc_pipeline.services.interactive_hydration import fit_interactive_hydration, fitted_channels
from sherloc_pipeline.services.quality import classify_fit_quality
from sherloc_pipeline.models.interactive import (
    BackgroundRequest,
    BackgroundResponse,
    BaselineParamsSchema,
    BaselineRequest,
    BaselineResponse,
    DespikeParamsSchema,
    DespikeRequest,
    DespikeResponse,
    FitParamsSchema,
    FitProvenance,
    FitRequest,
    FitResponse,
    PeakDTO,
    ProcessingParamsSchema,
)

logger = logging.getLogger(__name__)


class StepError(Exception):
    """An invalid input, unavailable asset or calculation error."""

    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True)
class FitEvidence:
    status: Literal["applied", "empty", "refused", "skipped", "failed"]
    warnings: tuple[str, ...]
    indices: tuple[int, ...]
    interval: tuple[int, int] | None
    screened: bool
    model: list[float | None] | None
    line: list[float | None] | None
    diagnostics: dict


Response = TypeVar("Response")


@dataclass(frozen=True)
class StepResult(Generic[Response]):
    """The established wire result plus evidence retained for analytical replay."""

    response: Response
    settings: dict
    background_data: pd.DataFrame | None = None
    fit: FitEvidence | None = None


def fit_evidence(response, fit_result, x, model, line, use=None):
    """Distinguish an actual computed curve from the fitter's placeholder arrays."""
    params = response.provenance.params_used.fitting
    domain = params.domain
    # The fitters read the first two values and accept a longer list.
    lo, hi = params.wavenumber_range[:2]
    inside = (x >= lo) & (x <= hi)
    # The comparison file draws the whole interval, including channels that
    # carried no weight. Keep the indices used for fitting distinct.
    support = tuple(int(i) for i in np.flatnonzero(inside))
    interval = (support[0], support[-1]) if support else None
    indices = support if use is None else tuple(i for i in support if use[i])
    warnings = tuple(getattr(fit_result, "warnings", ()) or ())
    check = response.hydration_batch_check
    # A screened comparison shows the Workbench fit alongside the batch's
    # refusal to assess the point. Preserve the original unscreened disposition.
    if use is None and domain == "hydration" and check and check.rising_baseline.status == "flagged":
        status = "refused"
    elif "fit_failed" in warnings:
        status = "failed"
    elif getattr(fit_result, "fit_skipped", False):
        status = "skipped"
    elif not indices or {"no_peaks_detected", "no_data_in_fit_range"}.intersection(warnings):
        status = "empty"
    elif model is None or len(model) != len(x) or not np.isfinite(model).all():
        status = "failed"
    elif response.n_peaks or (
        domain in ("minerals", "organics") and np.isfinite(getattr(fit_result, "rss", np.inf))
    ):
        # A finite fitted RSS can survive pruning of every reported Raman peak.
        status = "applied"
    else:
        status = "empty"

    fitted_line = None
    if line is not None and status in ("applied", "empty") and indices:
        fitted_line = [None] * len(x)
        for i in support:
            fitted_line[i] = float(line[i])
    fitted = None
    if status == "applied":
        fitted = [None] * len(x)
        for i in support:
            value = response.corrected[i] - response.residual[i]
            fitted[i] = value + float(line[i]) if line is not None else value
    diagnostics = {
        name: getattr(fit_result, name, None)
        for name in (
            "n_samples",
            "fit_skipped",
            "is_saturated",
            "n_saturated_channels",
            "n_masked_channels",
        )
    }
    return FitEvidence(status, warnings, indices, interval, use is not None, fitted, fitted_line, diagnostics)


class _BaselineRangeError(ValueError):
    """The requested baseline ROI cannot be fit against the supplied spectrum."""


def _baseline_params_from_schema(schema: BaselineParamsSchema) -> BaselineParams:
    """Convert schema to core BaselineParams."""
    return BaselineParams(lam=schema.lam, iters=schema.max_iter)


def fit_baseline_in_range(
    x: np.ndarray,
    y: np.ndarray,
    params: BaselineParams,
    wavenumber_range: Optional[list[float]],
    fit_baseline: Callable,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit/subtract a baseline over an optional ROI, preserving data outside it."""
    if wavenumber_range is None:
        mask = np.ones(x.shape, dtype=bool)
    else:
        lo, hi = wavenumber_range
        mask = (x >= lo) & (x <= hi)

    minimum_points = params.diff_order + 1
    if np.count_nonzero(mask) < minimum_points:
        if wavenumber_range is not None:
            raise _BaselineRangeError(
                f"wavenumber_range must contain at least {minimum_points} spectrum points"
            )
        raise _BaselineRangeError(
            f"Baseline fitting requires at least {minimum_points} spectrum points"
        )

    series = pd.Series(y[mask], index=x[mask])
    corrected_series, baseline_series = fit_baseline(series, params)

    # A range-limited correction is deliberately local: channels outside the
    # ROI remain byte-for-byte equivalent to the input.  A zero baseline there
    # makes the subtraction identity explicit while preserving fixed-length
    # arrays for downstream processing and export.
    corrected = y.copy()
    baseline = np.zeros_like(y)
    corrected[mask] = corrected_series.values
    baseline[mask] = baseline_series.values
    return corrected, baseline


_DEFAULT_BACKGROUND_PPP = 900.0


def background_exposure(config) -> tuple[float, bool]:
    """Return pulses per point and whether the shipped default was needed."""
    pre = getattr(config, "preprocessing", None) or {}
    bs = pre.get("background_subtraction", {}) if isinstance(pre, dict) else {}
    ppp = bs.get("pulses_per_point") if isinstance(bs, dict) else None
    if isinstance(ppp, bool) or not isinstance(ppp, (int, float)):
        return _DEFAULT_BACKGROUND_PPP, True
    value = float(ppp)
    return (value, False) if math.isfinite(value) and value > 0 else (_DEFAULT_BACKGROUND_PPP, True)


@dataclass(frozen=True)
class InteractiveSteps:
    """Bind the interactive profile to its instrument functions and asset reader."""

    config: Any
    baseline_in_range: Callable
    load_background: Callable
    despike_r1: Callable
    fit_raman: Callable
    fit_hydration: Callable
    fit_fluorescence: Callable
    mineral_rules: Callable
    hydration_check: Callable

    def baseline(self, body: BaselineRequest) -> StepResult[BaselineResponse]:
        """Apply baseline correction to a provided spectrum."""
        wn = body.wavenumber
        intensity = body.intensity

        if len(wn) != len(intensity):
            raise StepError(
                status_code=400, detail="wavenumber and intensity must have same length"
            )
        if len(wn) < 3:
            raise StepError(status_code=400, detail="Need at least 3 data points")

        # Check monotonicity
        for i in range(1, len(wn)):
            if wn[i] <= wn[i - 1]:
                raise StepError(
                    status_code=400, detail="wavenumber must be monotonically increasing"
                )

        params_schema = body.params or BaselineParamsSchema()
        if params_schema.method != "aspls":
            raise StepError(
                status_code=400, detail=f"Unsupported baseline method: {params_schema.method}"
            )

        params = _baseline_params_from_schema(params_schema)

        x = np.array(wn, dtype=np.float64)
        y = np.array(intensity, dtype=np.float64)
        try:
            corrected, baseline = self.baseline_in_range(
                x, y, params, params_schema.wavenumber_range
            )
        except _BaselineRangeError as exc:
            raise StepError(status_code=400, detail=str(exc))
        except Exception as exc:
            raise StepError(status_code=500, detail=f"Baseline computation failed: {exc}")

        response = BaselineResponse(
            raw=body.intensity,
            baseline=np.asarray(baseline, dtype=float).tolist(),
            corrected=np.asarray(corrected, dtype=float).tolist(),
            wavenumber=body.wavenumber,
            params_used=params_schema,
        )
        return StepResult(response, asdict(params))

    def despike(self, body: DespikeRequest) -> StepResult[DespikeResponse]:
        """Apply despiking (cosmic ray removal) to a provided spectrum."""
        wn = body.wavenumber
        intensity = body.intensity

        if len(wn) != len(intensity):
            raise StepError(
                status_code=400, detail="wavenumber and intensity must have same length"
            )
        if len(wn) < 2:
            raise StepError(status_code=400, detail="Need at least 2 data points")

        params_schema = body.params or DespikeParamsSchema()

        # Convert schema to core DespikeParams
        core_params = DespikeParams(
            window_size=params_schema.window_size,
            zscore_threshold=params_schema.zscore_threshold,
            max_iterations=params_schema.max_iterations,
            sulfate_guard_enable=params_schema.sulfate_guard,
        )

        x = np.array(wn, dtype=np.float64)
        y = np.array(intensity, dtype=np.float64)
        series = pd.Series(y, index=x)

        try:
            despiked_series, spike_mask_series = self.despike_r1(series, core_params, raman_shift=x)
        except Exception as exc:
            raise StepError(status_code=500, detail=f"Despiking failed: {exc}")

        spike_mask = spike_mask_series.values.astype(bool)

        response = DespikeResponse(
            despiked=np.asarray(despiked_series.values, dtype=float).tolist(),
            spike_mask=[bool(v) for v in spike_mask],
            n_spikes=int(spike_mask.sum()),
            params_used=params_schema,
        )
        return StepResult(response, asdict(core_params))

    def background(self, body: BackgroundRequest) -> StepResult[BackgroundResponse]:
        """Apply scaled background subtraction to a provided spectrum."""
        wn = body.wavenumber
        intensity = body.intensity

        if len(wn) != len(intensity):
            raise StepError(
                status_code=400, detail="wavenumber and intensity must have same length"
            )
        if len(wn) < 2:
            raise StepError(status_code=400, detail="Need at least 2 data points")

        config = self.config

        # Resolve scale factor: the scan's pulses per point relative to the
        # background's (preprocessing.background_subtraction.pulses_per_point).
        try:
            background_ppp, fallback = background_exposure(config)
        except OverflowError:
            if body.scale == "auto":
                raise
            # A scale given in the request does not use the configured exposure.
            background_ppp, fallback = None, False
        if body.scale == "auto":
            scale = body.scan_ppp / background_ppp
        else:
            scale = float(body.scale)

        try:
            bg_df = self.load_background(config, body.bg_type)
        except FileNotFoundError as exc:
            raise StepError(status_code=404, detail=str(exc))
        except Exception as exc:
            raise StepError(status_code=500, detail=f"Failed to load background: {exc}")

        # Interpolate background to match input wavenumber grid
        x = np.array(wn, dtype=np.float64)
        y = np.array(intensity, dtype=np.float64)

        bg_interp = interpolate.interp1d(
            bg_df["raman_shift"].values,
            bg_df["intensity"].values,
            kind="linear",
            bounds_error=False,
            fill_value="extrapolate",
        )

        bg_interpolated = bg_interp(x)
        scaled_bg = bg_interpolated * scale
        subtracted = y - scaled_bg

        response = BackgroundResponse(
            subtracted=np.asarray(subtracted, dtype=float).tolist(),
            background_scaled=np.asarray(scaled_bg, dtype=float).tolist(),
            scale_used=scale,
            bg_type=body.bg_type,
        )
        return StepResult(
            response,
            {
                "asset": dict(bg_df.attrs),
                "bg_type": body.bg_type,
                "scan_ppp": body.scan_ppp,
                "background_ppp": background_ppp,
                "background_ppp_fallback": fallback,
                "requested_scale": body.scale,
                "scale_used": scale,
                "interpolation": "linear",
                "extrapolation": "extrapolate",
                "native_bounds": [float(bg_df.raman_shift.min()), float(bg_df.raman_shift.max())],
            },
            background_data=bg_df,
        )

    def fit(self, body: FitRequest) -> StepResult[FitResponse]:
        """Run peak fitting on a provided spectrum."""
        wn = body.wavenumber
        intensity = body.intensity

        if len(wn) != len(intensity):
            raise StepError(
                status_code=400, detail="wavenumber and intensity must have same length"
            )
        if len(wn) < 2:
            raise StepError(status_code=400, detail="Need at least 2 data points")

        config = self.config
        params = body.params or ProcessingParamsSchema()
        fit_params_schema = params.fitting or FitParamsSchema()

        x = np.array(wn, dtype=np.float64)
        y = np.array(intensity, dtype=np.float64)

        is_fluor = fit_params_schema.domain == "fluorescence"

        # Baseline correction (skip for fluorescence — data is already intensity)
        bl_params_schema = None
        if is_fluor or params.baseline is None:
            corrected = y.copy()
            baseline = np.zeros_like(y)
        else:
            bl_params_schema = params.baseline
            bl_params = _baseline_params_from_schema(bl_params_schema)
            try:
                corrected, baseline = self.baseline_in_range(
                    x, y, bl_params, bl_params_schema.wavenumber_range
                )
            except _BaselineRangeError as exc:
                raise StepError(status_code=400, detail=str(exc))
            except Exception as exc:
                raise StepError(status_code=500, detail=f"Baseline failed: {exc}")

        domain = fit_params_schema.domain
        peaks: list[PeakDTO] = []
        hydration_check = None
        use = None
        line = None

        if is_fluor:
            # Fit fluorescence peaks in wavelength space (nm).
            fluor_cfg_obj = (
                config.get("fluorescence_fitting", {})
                if isinstance(config, dict)
                else getattr(config, "fluorescence_fitting", {})
            )
            fluor_cfg = (
                dict(fluor_cfg_obj)
                if isinstance(fluor_cfg_obj, dict)
                else {
                    k: getattr(fluor_cfg_obj, k)
                    for k in dir(fluor_cfg_obj)
                    if not k.startswith("_")
                }
            )

            fit_range = tuple(fit_params_schema.wavenumber_range)
            fwhm_range = tuple(fit_params_schema.fwhm_bounds)

            try:
                fluor_settings = dict(
                    fit_range=fit_range,
                    position_bounds=tuple(fluor_cfg.get("position_bounds", [270.0, 357.0])),
                    fwhm_range=fwhm_range,
                    min_peak_separation=float(fluor_cfg.get("min_peak_separation", 15.0)),
                    max_peaks=int(fit_params_schema.max_peaks),
                    snr_threshold=float(fit_params_schema.min_snr),
                    min_fwhm_nm=float(fluor_cfg.get("min_fwhm_nm", 8.0)),
                    noise_window=tuple(fluor_cfg.get("noise_window", [261.5, 262.3])),
                    saturation_threshold=float(fluor_cfg.get("saturation_threshold", 60000.0)),
                    saturation_channel_limit=int(fluor_cfg.get("saturation_channel_limit", 5)),
                    overlap_exclusion=tuple(fluor_cfg.get("overlap_exclusion", [337.4, 338.4])),
                )
                fluor_result = self.fit_fluorescence(x, corrected, **fluor_settings)
            except Exception as exc:
                raise StepError(status_code=500, detail=f"Fluorescence fitting failed: {exc}")

            for fp in fluor_result.peaks:
                group = assign_fluor_group(fp.center_nm)
                peaks.append(
                    PeakDTO(
                        center_cm1=fp.center_nm,
                        amplitude=fp.amplitude,
                        fwhm_cm1=fp.fwhm_nm,
                        area=fp.area,
                        snr=fp.snr,
                        fit_quality=fluor_result.r2,
                        mineral_assignment=group if group != "unidentified" else None,
                        fit_modality="fluorescence",
                        quality=classify_fit_quality(
                            r_squared=fluor_result.r2,
                            fwhm=fp.fwhm_nm,
                            modality="fluorescence",
                            fwhm_bounds=None,
                        ),
                    )
                )

            if fluor_result.peaks:
                params_array: list[float] = []
                for fp in fluor_result.peaks:
                    params_array.extend([fp.center_nm, fp.amplitude, fp.fwhm_nm])
                y_model_full = multi_gaussian(x, np.array(params_array))
            else:
                y_model_full = np.zeros_like(x)

            r_squared = fluor_result.r2
            model_selection_method = "aicc"
        else:
            # Raman / organics / hydration: use fit_spectrum (cm⁻¹ space)
            fit_cfg = dict(config.fitting)
            if domain == "hydration":
                try:
                    use = fitted_channels(config, x, body.hydration_masked_positions)
                except ValueError as exc:
                    raise StepError(status_code=400, detail=str(exc)) from exc
            if use is None:
                fit_cfg.pop("hydration_mask", None)  # preserve the unscreened fit's settings and hash
            fit_cfg["r1_fit_range"] = fit_params_schema.wavenumber_range
            fit_cfg["max_peaks"] = fit_params_schema.max_peaks
            fit_cfg["min_snr"] = fit_params_schema.min_snr
            fit_cfg["fit_fwhm_min_initial_cm1"] = fit_params_schema.fwhm_bounds[0]
            fit_cfg["fwhm_max_cm1"] = fit_params_schema.fwhm_bounds[1]
            if domain in ("hydration", "organics"):
                # No slit preference, as in the batch and map fits of both domains.
                fit_cfg["slit_pref_weight"] = 0.0
            # Same posthoc_filters.sharpness_max value the fitter uses for its
            # own pass_sharpness gate (core/fitting.py:270). Reading it here
            # keeps the classifier's cosmic-ray fail threshold in sync if the
            # operator ever retunes the config.
            sharpness_max = float(fit_cfg.get("posthoc_filters", {}).get("sharpness_max", 3.0))
            # Override only the selection method: the configured AICc settings
            # (threshold, bounds, reject_merged_candidates) must reach the fitter.
            base_parsimony = dict(fit_cfg.get("parsimony") or {})
            if domain == "hydration":
                fit_cfg["parsimony"] = hydration_parsimony(fit_cfg)
            elif fit_params_schema.model_selection == "f-test":
                fit_cfg["parsimony"] = {
                    **base_parsimony,
                    "model_selection": "ftest",
                    "ftest_alpha": 0.01,
                }
            else:
                fit_cfg["parsimony"] = {**base_parsimony, "model_selection": "aicc"}

            drawn_r2 = None
            try:
                if domain == "hydration":
                    fit_input = corrected
                    fit_result, line = fit_interactive_hydration(
                        self.fit_hydration, x, fit_input, fit_cfg, tuple(fit_params_schema.wavenumber_range), use
                    )
                    baseline = baseline + line
                    corrected = corrected - line
                    # The model drawn and the residual are the line plus the bands kept:
                    # components the fit dropped (below the minimum amplitude or display
                    # SNR, or merged into a neighbor) are not reported, so they are not drawn.
                    kept = np.array(
                        [[p.m_cm1, p.a, p.fwhm] for p in fit_result.peaks], dtype=float
                    ).ravel()
                    lo, hi = fit_params_schema.wavenumber_range
                    in_range = (x >= lo) & (x <= hi)
                    y_model_full = np.zeros_like(x, dtype=float)
                    if kept.size:
                        y_model_full[in_range] = multi_gaussian(x[in_range], kept)
                    # The R2 reported is that of the curve drawn; with no band kept there is
                    # no fit to describe, so none is reported. The fit's own R2 (all
                    # components, the value the batch gates on) stays in hydration_batch_check.
                    scored = in_range if use is None else in_range & use
                    drawn_r2 = (
                        float(compute_r2(corrected[scored], y_model_full[scored]))
                        if kept.size
                        else None
                    )
                else:
                    fit_result, y_model_full = self.fit_raman(x, corrected, fit_cfg)
            except Exception as exc:
                raise StepError(status_code=500, detail=f"Fitting failed: {exc}")

            if domain == "minerals":
                fitting_cfg = (
                    config.fitting if not isinstance(config.fitting, dict) else config.fitting
                )
                inline_rules = (
                    fitting_cfg.get("mineral_rules")
                    if isinstance(fitting_cfg, dict)
                    else getattr(fitting_cfg, "mineral_rules", None)
                )
                mineral_rules = self.mineral_rules(inline_rules=inline_rules)
                _assign = lambda center: assign_min_id(center, mineral_rules)
            elif domain == "organics":
                _assign = classify_organic_band
            elif domain == "hydration":
                _assign = classify_hydration_band
            else:
                _assign = lambda _: None

            for p in fit_result.peaks:
                center = p.m_cm1
                assignment = _assign(center) if center is not None else None
                sharpness_ratio = getattr(p, "sharpness_ratio", None)
                peaks.append(
                    PeakDTO(
                        center_cm1=center,
                        amplitude=p.a,
                        fwhm_cm1=p.fwhm,
                        area=p.area,
                        snr=p.snr,
                        fit_quality=drawn_r2 if domain == "hydration" else fit_result.r2,
                        mineral_assignment=assignment,
                        fit_modality=domain,
                        sharpness_ratio=sharpness_ratio,
                        pass_sharpness=getattr(p, "pass_sharpness", None),
                        quality=classify_fit_quality(
                            # Judged on the R2 shown beside it (the drawn curve's, for hydration).
                            r_squared=drawn_r2 if domain == "hydration" else fit_result.r2,
                            fwhm=p.fwhm,
                            modality=domain,
                            fwhm_bounds=(
                                fit_cfg["fit_fwhm_min_initial_cm1"],
                                fit_cfg["fwhm_max_cm1"],
                            ),
                            sharpness_ratio=sharpness_ratio,
                            sharpness_max=sharpness_max,
                        ),
                    )
                )

            r_squared = drawn_r2 if domain == "hydration" else fit_result.r2
            model_selection_method = (
                "aicc" if domain == "hydration" else fit_params_schema.model_selection
            )
            if domain == "hydration":
                hydration_check = self._hydration_batch_check(
                    config, body, x, y, fit_input, fit_result, fit_params_schema, use
                )

        if y_model_full is not None and len(y_model_full) > 0:
            residual = corrected - y_model_full[: len(corrected)]
        else:
            residual = np.zeros_like(corrected)

        fitting_json = json.dumps(fluor_cfg if is_fluor else fit_cfg, sort_keys=True, default=str)
        config_hash = f"sha256:{hashlib.sha256(fitting_json.encode()).hexdigest()[:12]}"

        response = FitResponse(
            peaks=peaks,
            n_peaks=len(peaks),
            r_squared=r_squared,
            model_selection_method=model_selection_method,
            residual=np.asarray(residual, dtype=float).tolist(),
            baseline=np.asarray(baseline, dtype=float).tolist(),
            corrected=np.asarray(corrected, dtype=float).tolist(),
            wavenumber=body.wavenumber,
            provenance=FitProvenance(
                params_used=ProcessingParamsSchema(
                    baseline=bl_params_schema,
                    fitting=fit_params_schema.model_copy(
                        update={"model_selection": model_selection_method}
                    ),
                ),
                config_hash=config_hash,
                # Posted arrays carry no calibration or intensity-unit evidence.
                calibration_version=None,
                intensity_unit=None,
                wavenumber_unit="nm" if is_fluor else "cm-1",
            ),
            hydration_batch_check=hydration_check,
        )
        evidence = fit_evidence(
            response, fluor_result if is_fluor else fit_result, x, y_model_full, line, use
        )
        return StepResult(response, fluor_settings if is_fluor else fit_cfg, fit=evidence)

    def _hydration_batch_check(
        self, config, body: FitRequest, x, y, fit_input, fit_result, fit_params_schema, use
    ):
        """The batch's hydration rules applied to this fit (warn and mark; the fit is unchanged).

        The rising-baseline rule reads the row before any baseline subtraction: the client's
        ``unbaselined_intensity`` when sent, else the posted row (before any baseline this
        route subtracts).
        """
        if body.unbaselined_intensity is not None:
            if len(body.unbaselined_intensity) != len(x):
                raise StepError(
                    status_code=400,
                    detail="unbaselined_intensity must have the same length as wavenumber",
                )
            y_unbaselined = np.array(body.unbaselined_intensity, dtype=np.float64)
        else:
            # Without the field, the posted row is taken as not baseline-subtracted by the client.
            y_unbaselined = y
        try:
            return self.hydration_check(
                config,
                x,
                fit_input,
                y_unbaselined,
                fit_result,
                fit_range=fit_params_schema.wavenumber_range,
                fwhm_bounds=fit_params_schema.fwhm_bounds,
                max_peaks=fit_params_schema.max_peaks,
                use=use,
            )
        except Exception:
            # The check is a record beside the fit, never a reason to fail the fit.
            logger.exception("hydration batch check failed")
            return None
