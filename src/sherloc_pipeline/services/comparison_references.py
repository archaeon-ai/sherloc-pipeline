"""Native laboratory rows. Selection does not confer a rover processing history."""

import numpy as np

from sherloc_pipeline import __version__
from sherloc_pipeline.models.comparison import NativeAxis, Node, Step
from sherloc_pipeline.services.comparison import ResolvedRow, array_sha256


def intensity_unit(unit):
    if not unit or not unit.strip():
        return "unknown"
    if unit.casefold() in ("counts", "count"):
        return "counts"
    if unit.casefold() in ("au", "a.u.", "arbitrary units"):
        return "au"
    return "other"


def reference_row(row_id, selector, recipe, data, vectors):
    """Retain one authorized measurement or source mean in its original order."""
    raman = data["modality"] == "raman"
    if (recipe["region"] == "R1") != raman:
        raise ValueError("Reference and comparison use different spectral quantities")
    if recipe["level"] not in data["available_levels"]:
        raise ValueError("This level is unavailable for the selected reference")
    if (
        recipe["despike_method"] != "none"
        or recipe.get("background")
        or recipe.get("fitting")
        or recipe["level"] == "bkg_base"
    ):
        raise ValueError("Only documented reference operations are available")

    x, y = vectors["x"], vectors["y"]
    if len(x) != data["point_count"] or len(y) != len(x) or not np.isfinite([x, y]).all():
        raise ValueError("Invalid reference samples")
    evidence = data["evidence"]
    delta = np.diff(x)
    breaks = set(evidence["break_before"])
    # Between the recorded breaks a drop starts a new segment only where the direction turns.
    # A stretch that never rises is one descending segment.
    bounds = [0, *sorted(breaks), len(x)]
    for start, end in zip(bounds, bounds[1:]):
        step = np.diff(x[start:end])
        if (step > 0).any():
            breaks.update((np.flatnonzero(step < 0) + start + 1).tolist())
    breaks = sorted(breaks)
    spacing = np.abs(np.delete(delta, [i - 1 for i in breaks]))
    axis = NativeAxis(
        quantity=data["x_quantity"],
        unit=data["x_unit"],
        source="reference",
        region=None,
        calibration_version=None,
        range=[min(x), max(x)],
        break_before=breaks,
        repeated_adjacent=int((delta == 0).sum()),
        x_sha256_le_f64=array_sha256(x),
        median_spacing=float(np.median(spacing)) if spacing.size else None,
        reported_resolution=evidence["resolution"],
    )
    if recipe["level"] == "base" and (not raman or breaks or len(x) < 3 or not np.all(delta > 0)):
        raise ValueError("Baseline requires a strictly increasing Raman shift axis")
    # Norm is a source assertion. Only an explicitly requested asPLS correction
    # can follow it, through the shared interactive step.
    normalized = recipe["level"] != "supplied"
    start = "norm" if normalized else "supplied"
    initial = {"region": recipe["region"], "despike_method": "none", "level": start}
    identity = {k: data[k] for k in ("release_id", "trace_revision_id")}
    if selector != {"kind": "reference", **identity}:
        raise ValueError("Reference identity changed")
    steps = [
        Step(
            operation="reference",
            inputs=[],
            status="applied",
            parameters={
                "column_role": data["column_role"],
                "source_processing_state": data["source_processing_state"],
            },
            results={
                "source_level": start,
                "output": "input_y",
                "normalization_basis": evidence["normalization_basis"] if normalized else None,
                "normalization_evidence": evidence["normalization_evidence"]
                if normalized
                else None,
            },
        )
    ]
    named = intensity_unit(data["y_unit"])
    warnings = []
    if named == "unknown":
        warnings.append("Intensity unit unstated.")
    if not data["excitation_unit"]:
        warnings.append("Excitation unit unstated.")
    elif data["excitation_value"] is None:
        warnings.append("Excitation unstated.")
    if not evidence["resolution"]:
        warnings.append("Resolution unstated.")
    provenance = {
        "application": {"version": __version__, "commit": None},
        "data_origin": "laboratory",
        "source_digest": data["source_digest"],
        "axis_source": "reference",
        "axis_sha256": data["axis_sha256"],
        "intensity_unit": data["y_unit"],
        "calibration_version": None,
        "excitation_nm": data["excitation_value"] if data["excitation_unit"] == "nm" else None,
        "excitation_basis": data["excitation_evidence"],
        "wavelength_unit": None if raman else "nm",
        "wavenumber_unit": "cm-1" if raman else None,
        "processing_chain": [s.model_dump() for s in steps],
    }
    n = Node(
        id=row_id,
        kind="reference",
        label=data["sample_name"],
        parents=[],
        count=len(x),
        source={
            "identity": identity,
            "reference": data,
            "provenance": provenance,
            "synthetic": evidence["synthetic"],
        },
        selection={"mode": "reference", "selector": selector, "recipe": initial},
        axis=axis,
        y_unit=named,
        level=start,
        steps=steps,
        fit=None,
        warnings=warnings,
        input_sha256_le_f64=array_sha256(y),
        columns_sha256=None,
        curve_sha256=None,
    )
    return ResolvedRow(
        n,
        x,
        y,
        [],
        [] if raman else x,
        x if raman else [],
        ["norm"] if normalized else ["As supplied"],
        data["source_digest"],
    )


def publication_credits(nodes):
    citations = []
    for node in nodes:
        if node.kind != "reference":
            continue
        meta = node.source.get("reference", {})
        text = meta.get("citation_text") or ""
        doi = meta.get("citation_doi")
        if doi and doi not in text:
            text = (text + " " + doi).strip()
        if text and text not in citations:
            citations.append(text)
    return citations
