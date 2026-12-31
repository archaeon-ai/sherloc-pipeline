"""Attach an interactive model to the exact unscaled comparison signal that was fitted."""

import json
from dataclasses import dataclass, replace
from uuid import UUID

from sherloc_pipeline.models.comparison import Fit, Step
from sherloc_pipeline.models.interactive import FitRequest
from sherloc_pipeline.models.spectra import CosmicRayMask
from sherloc_pipeline.services.comparison import ResolvedRow, array_sha256
from sherloc_pipeline.services.interactive_processing import InteractiveSteps, StepError
from sherloc_pipeline.services.reference_import import canonical_bytes, digest

# Restrict the projection to numerical settings and classification rules. No
# configured storage paths, worker configuration or other deployment details.
FIT_SETTINGS = frozenset(
    """
    r1_fit_range max_peaks min_snr min_seed_snr min_display_snr min_amp_sigma_multiplier
    fit_fwhm_min_initial_cm1 filter_fwhm_min_cm1 fwhm_max_cm1 r_squared_min
    slit_width_cm1_default slit_pref_weight low_fwhm_edge_penalty peak_separation_cm1
    noise_estimation parsimony posthoc_filters mineral_rules hydration_noise_window
    hydration_ftest_alpha hydration_rising_baseline hydration_prefit_min_snr hydration_r2_min
    hydration_center_range fit_range position_bounds fwhm_range min_peak_separation
    snr_threshold min_fwhm_nm noise_window saturation_threshold saturation_channel_limit
    overlap_exclusion
""".split()
)


@dataclass(frozen=True)
class PointScreening:
    """The stored detector channels and their positions on the selected point's axis."""

    mask: CosmicRayMask
    positions: list[int]

    def provenance(self, row: ResolvedRow) -> dict:
        # The axis query may describe more than one R1 row. Match the parent
        # that supplied the fitted samples, independently of that query's order.
        spectra = row.node.source["provenance"]["source_spectra"]
        parent = next(s for s in spectra if UUID(s["spectrum_id"]) == self.mask.spectrum_id)
        fields = ("point_index", "region", "spectrum_type", "processing_level", "intensity_sha256")
        return {
            "method": self.mask.method,
            "settings_sha256": self.mask.model_sha256,
            "channel_indices": self.mask.channel_indices,
            "row_sha256": digest(self.mask.model_dump(mode="json", exclude_none=True)),
            "source_spectrum": {key: parent[key] for key in fields},
        }


def fit_row(
    row: ResolvedRow, fitting: dict, steps: InteractiveSteps,
    screening: PointScreening | None = None,
) -> ResolvedRow:
    """Keep the posted signal intact, including for hydration and terminal refusals."""
    domain = fitting["domain"]
    previous = None
    if domain == "hydration" and "baseline" in row.columns:
        previous = next(
            name for name in ("after_background", "despiked_y", "input_y") if name in row.columns
        )
    request = FitRequest(
        wavenumber=row.wavelength if domain == "fluorescence" else row.wavenumber,
        intensity=row.y,
        unbaselined_intensity=row.columns[previous] if previous else None,
        hydration_masked_positions=screening.positions if domain == "hydration" and screening else None,
        params={"fitting": fitting},
    )
    step = steps.fit(request)
    evidence = step.fit
    response = step.response
    model = evidence.model
    applied = model is not None
    columns = {}
    if applied:
        columns["fit_y"] = model
        columns["residual"] = [
            response.residual[i] if y is not None else None for i, y in enumerate(model)
        ]
    if evidence.line is not None:
        columns["fit_line"] = evidence.line

    diagnostic = response.hydration_batch_check
    if evidence.screened and diagnostic is None:
        # The interactive step can return a numerical fit after a diagnostic
        # error. A screened comparison needs a decision for every band.
        raise StepError(422, "O-H batch decision unavailable for this screened fit.")
    reasons = []
    if evidence.status == "refused":
        reasons.append("Rising baseline: hydration not assessed.")
    elif evidence.status == "skipped":
        reasons.append("Fit skipped.")
    elif evidence.status == "failed":
        reasons.append("Fit unavailable.")
    elif evidence.screened and diagnostic and diagnostic.outcome in ("not_measured", "not_assessed"):
        reasons.append(diagnostic.summary)
    elif not response.n_peaks:
        reasons.append("No peaks were reported in this fit range.")
    check = diagnostic.model_dump(mode="json") if diagnostic else None
    if check and evidence.status == "refused":
        check["bands"] = []
    rule = check["rising_baseline"]["status"] if check else None
    settings = {k: v for k, v in step.settings.items() if k in FIT_SETTINGS}
    provenance = {
        **response.provenance.model_dump(mode="json"),
        "input_result_digest": row.result_digest,
        "source_digest": row.source_digest,
        "input_sha256_le_f64": array_sha256(row.y),
        "unbaselined_column": previous,
        "unbaselined_sha256_le_f64": array_sha256(row.columns[previous]) if previous else None,
        "settings": json.loads(canonical_bytes(settings)),
        "warnings": list(evidence.warnings),
        "diagnostics": evidence.diagnostics,
        "rising_baseline_status": rule,
    }
    if evidence.screened:
        provenance["hydration_mask"] = screening.provenance(row)
    # A positive refusal is terminal. The legacy response may still contain
    # fitted bands, but none belongs to the user's comparison.
    peaks = [p.model_dump(mode="json") for p in response.peaks] if applied else []
    fit = Fit(
        schema_version=response.schema_version,
        status=evidence.status,
        request={"fitting": fitting},
        provenance=provenance,
        n_peaks=len(peaks),
        peaks=peaks,
        r_squared=response.r_squared if applied else None,
        model_selection_method=response.model_selection_method,
        hydration_batch_check=check,
        residual_column="residual" if applied else None,
        model_column="fit_y" if applied else None,
        basis="posted_intensity",
        interval_indices=list(evidence.interval) if evidence.interval else None,
    )
    n = row.node
    history = Step(
        operation="fit",
        inputs=["y"] + ([previous] if previous else []),
        status={"empty": "not_applicable", "skipped": "not_applicable"}.get(
            evidence.status, evidence.status
        ),
        parameters=fitting,
        results={
            "disposition": evidence.status,
            "model_column": fit.model_column,
            "n_peaks": fit.n_peaks,
            "warnings": list(evidence.warnings),
            "reasons": reasons,
        },
    )
    selection = {**n.selection, "recipe": {**n.selection["recipe"], "fitting": fitting}}
    node = n.model_copy(
        update={
            "selection": selection,
            "fit": fit,
            "steps": [*n.steps, history],
            "warnings": [*n.warnings, *reasons],
        }
    )
    path = [*row.path, domain.capitalize() + " fit"] if applied else row.path
    return replace(row, node=node, path=path, fit_columns=columns)
