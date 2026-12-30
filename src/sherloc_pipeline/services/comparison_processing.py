"""Apply the interactive steps to immutable, prepared comparison signals."""

import json
from dataclasses import replace

import numpy as np

from sherloc_pipeline.models.comparison import Node, Step
from sherloc_pipeline.models.interactive import BackgroundRequest, BaselineRequest, DespikeRequest
from sherloc_pipeline.services.comparison import ResolvedRow, array_sha256, native_axis
from sherloc_pipeline.services.interactive_processing import InteractiveSteps, StepError, StepResult
from sherloc_pipeline.services.reference_import import canonical_bytes, digest

SINGLE_POINT_WARNING = (
    "Background subtraction on single points may introduce artifacts. "
    "Consider using averaged spectra."
)


def background_input(applied: StepResult) -> ResolvedRow:
    """Keep the native asset separate from every interpolated and scaled version."""
    frame = applied.background_data
    settings = applied.settings
    x = frame["raman_shift"].astype(float).tolist()
    y = frame["intensity"].astype(float).tolist()
    if not np.isfinite([x, y]).all():
        raise StepError(422, "Nonfinite background samples")
    source = {
        "asset": settings["asset"],
        "bg_type": settings["bg_type"],
        "background_ppp": settings["background_ppp"],
        "background_ppp_fallback": settings["background_ppp_fallback"],
        "intensity_unit": "counts",
    }
    axis = native_axis(
        x,
        list(range(len(x))),
        {
            "region": None,
            "axis_source": "background",
            "calibration_version": None,
        },
    )
    fingerprint = digest({"source": source, "axis": axis.x_sha256_le_f64, "y": array_sha256(y)})
    node = Node(
        id="B" + fingerprint,
        kind="background",
        label=settings["bg_type"],
        parents=[],
        count=len(x),
        source=source,
        selection={"mode": "background"},
        axis=axis,
        y_unit="counts",
        level="supplied",
        steps=[],
        fit=None,
        warnings=[],
        input_sha256_le_f64=array_sha256(y),
        native_columns_sha256=None,
        curve_sha256=None,
    )
    return ResolvedRow(node, x, y, [], [], x, [], fingerprint)


def process_row(row: ResolvedRow, recipe: dict, steps: InteractiveSteps) -> ResolvedRow:
    """Run one ordered recipe. No output becomes visible until all steps succeed."""
    if recipe == row.node.selection["recipe"]:
        return row
    n = row.node
    y = row.y
    path = row.path.copy()
    history = n.steps.copy()
    warnings = n.warnings.copy()
    parents = row.parents
    columns = {"input_y": y}
    previous = "input_y"
    wn = row.wavenumber
    level = n.level

    if recipe["despike_method"] == "modz":
        result = steps.despike(
            DespikeRequest(
                wavenumber=wn,
                intensity=y,
                params=recipe["despike_params"],
            )
        )
        response = result.response
        y = response.despiked
        columns["despiked_y"] = y
        history.append(
            Step(
                operation="modz",
                inputs=[previous],
                status="applied",
                parameters=json.loads(canonical_bytes(result.settings)),
                results={
                    "n_spikes": response.n_spikes,
                    "replaced_indices": np.flatnonzero(response.spike_mask).tolist(),
                    "output": "despiked_y",
                },
            )
        )
        previous = "despiked_y"
        path.append("modz")

    if "background" in recipe:
        bg = recipe["background"]
        shots = (
            n.selection["exposure"]["reference_count"]
            if n.kind == "group"
            else n.source["scan"]["shots_per_point"]
        )
        if n.kind == "group" and shots is None and bg["scale"] == "auto":
            raise StepError(422, "Shots per point unavailable. Choose Manual Scale.")
        if n.kind == "point":
            warnings.append(SINGLE_POINT_WARNING)
        if shots is None and bg["scale"] == "auto":
            warnings.append("Shots per point unavailable. Auto Scale uses 900.")
        result = steps.background(
            BackgroundRequest(
                wavenumber=wn,
                intensity=y,
                scan_ppp=900 if shots is None else shots,
                **bg,
            )
        )
        background = background_input(result)
        parents = (*parents, background)
        y = result.response.subtracted
        columns.update(background_scaled=result.response.background_scaled, after_background=y)
        history.append(
            Step(
                operation="background",
                inputs=[previous, background.node.id],
                status="applied",
                parameters={
                    **result.settings,
                    "scan_ppp": shots if n.kind == "group" else result.settings["scan_ppp"],
                    "scan_ppp_fallback": shots is None and n.kind != "group",
                },
                results={
                    "output": "after_background",
                    "scaled": "background_scaled",
                    "target_bounds": [min(wn), max(wn)],
                },
            )
        )
        previous = "after_background"
        path.append("bkg")

    if "baseline" in recipe:
        baseline = recipe["baseline"]
        result = steps.baseline(BaselineRequest(wavenumber=wn, intensity=y, params=baseline))
        columns["baseline"] = result.response.baseline
        y = result.response.corrected
        history.append(
            Step(
                operation="baseline",
                inputs=[previous],
                status="applied",
                parameters={**baseline, "resolved": result.settings},
                results={"output": "y", "correction": "baseline"},
            )
        )
        level = recipe["level"]
        bounds = baseline.get("wavenumber_range")
        path.append(f"base {bounds[0]:g}–{bounds[1]:g} cm⁻¹" if bounds else "base")

    for values in [y, *columns.values()]:
        if len(values) != len(row.x) or not np.isfinite(values).all():
            raise StepError(422, "A processing step returned incomplete or nonfinite samples")
    node = n.model_copy(
        update={
            "level": level,
            "selection": {**n.selection, "recipe": recipe},
            "steps": history,
            "warnings": warnings,
            "parents": [p.node.id for p in parents],
        }
    )
    return replace(row, node=node, y=y, path=path, columns=columns, parents=parents)
