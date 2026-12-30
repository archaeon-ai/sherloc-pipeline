"""Capture an interactive result and its evidence without changing any samples."""

import hashlib
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from sherloc_pipeline.models.comparison import NativeAxis, Node, Step
from sherloc_pipeline.services.reference_import import digest

MAX_CHANNELS = 16_384


def array_sha256(values) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def reference_digest(data: dict) -> str:
    """Keep catalog hashes distinct from the portable binary64 CSV digests."""
    return digest(
        {
            key: data[key]
            for key in (
                "release_id",
                "trace_revision_id",
                "file_revision_id",
                "source_sha256",
                "axis_sha256",
                "intensity_sha256",
                "point_count",
                "x_quantity",
                "x_unit",
                "y_unit",
                "excitation_value",
                "excitation_unit",
                "column_role",
            )
        }
    )


def native_axis(x, channels, provenance):
    if not x or len(x) != len(channels) or len(x) > MAX_CHANNELS:
        raise ValueError(f"Expected 1 to {MAX_CHANNELS} native samples with detector channels")
    changes = np.diff(x)
    # A new segment requires detector evidence. Rounded duplicates and
    # irregular sampling alone do not separate two adjacent readings.
    breaks = [
        j
        for j, channel in enumerate(channels[1:], 1)
        if channel != channels[j - 1] + 1 or x[j] < x[j - 1]
    ]
    wavelength = provenance["region"] == "R123"
    return NativeAxis(
        quantity="wavelength" if wavelength else "raman_shift",
        unit="nm" if wavelength else "cm-1",
        x_sha256_le_f64=array_sha256(x),
        source=provenance["axis_source"],
        range=[min(x), max(x)],
        median_spacing=float(np.median(changes)) if len(changes) else None,
        repeated_adjacent=int(np.count_nonzero(changes == 0)),
        break_before=breaks,
        reported_resolution=None,
        calibration_version=provenance["calibration_version"],
        region=provenance["region"],
    )


@dataclass(frozen=True)
class ResolvedRow:
    """Native vectors accompany the node in memory and in the CSV only."""

    node: Node
    x: list[float]
    y: list[float]
    channel_indices: list[int]
    wavelength: list[float]
    wavenumber: list[float]
    path: list[str]
    source_digest: str
    parents: tuple["ResolvedRow", ...] = ()

    columns: dict[str, list[float]] = field(default_factory=dict)
    fit_columns: dict[str, list[float | None]] = field(default_factory=dict)

    @cached_property
    def native_digest(self):
        """Identify the acquisition independently of local keys, builds and cleaning choices."""
        if self.node.kind == "reference":
            return reference_digest(self.node.source["reference"])
        if self.node.kind == "group":
            return digest([m["native_digest"] for m in self.node.selection["members"]])
        p = self.node.source["provenance"]
        scan = self.node.source["scan"]
        return digest(
            {
                "identity": self.node.source["identity"],
                "axis": p["axis_sha256"],
                "excitation": p["excitation_nm"],
                "calibration": p["calibration_version"],
                "basis": p["excitation_basis"],
                "intensity_unit": p["intensity_unit"],
                "source": {
                    k: v
                    for k, v in p["source"].items()
                    if k not in ("scan_id", "pipeline_version", "config_hash")
                },
                "representation": p["source_processing"]["spectrum_type"],
                "shots_per_point": scan["shots_per_point"],
                "points": [
                    {k: v for k, v in row.items() if k != "spectrum_id"}
                    for row in p["source_spectra"]
                ],
                "laser": [
                    step for step in p["processing_chain"] if step["step"] == "laser_normalization"
                ],
            }
        )

    @cached_property
    def signal_digest(self):
        """Identify the actual unscaled signal independently of fitted overlays."""
        return array_sha256(self.y)

    @cached_property
    def result_digest(self):
        return digest(
            {
                "source_digest": self.source_digest,
                "node": self.node.model_dump(exclude={"id", "label", "curve_sha256", "columns_sha256"}),
                "y": self.signal_digest,
                "inputs": [row.result_digest for row in self.parents],
                "fit_columns": self.fit_columns,
                "columns": {name: array_sha256(values) for name, values in self.columns.items()},
            }
        )

    def response(self, revision):
        n = self.node
        return {
            "row_id": n.id,
            "revision": revision,
            "source_digest": self.source_digest,
            "result_digest": self.result_digest,
            "native_digest": self.native_digest,
            "identity": n.source["identity"],
            "input_digest": n.input_sha256_le_f64,
            "signal_digest": self.signal_digest,
            "selection": n.selection,
            "label": n.label,
            "synthetic": n.source.get("synthetic", False)
            or n.source.get("scan", {}).get("synthetic", False),
            "axis": n.axis.model_dump(),
            "x": self.x,
            "y": self.y,
            "y_unit": n.y_unit,
            "channel_indices": self.channel_indices,
            "wavelength": self.wavelength,
            "wavenumber": self.wavenumber,
            "level": n.level,
            "path": self.path,
            "steps": [step.model_dump() for step in n.steps],
            "fit": n.fit,
            **self.fit_columns,
            "provenance": n.source["provenance"],
            **({"reference": n.source["reference"]} if n.kind == "reference" else {}),
            "warnings": n.warnings,
        }


def _stitch_evidence(recipe, spectrum, steps, warnings):
    if recipe["region"] == "R123":
        steps.append(
            Step(
                operation="r123_stitch",
                status="applied",
                inputs=[],
                parameters={"method": "overlap_sum", "regions": ["R1", "R2", "R3"]},
                results={
                    "uncovered_contributor_channels": spectrum.get(
                        "n_uncovered_contributor_channels", 0
                    )
                },
            )
        )
        if spectrum["despike_missing_regions"]:
            warnings.append(
                "Stored masks not applied. Missing "
                + ", ".join(spectrum["despike_missing_regions"])
            )


def starting_path(spectrum, recipe):
    """Read mask and laser outcomes from the same calculation that supplied y."""
    provenance = spectrum["provenance"]
    evidence = provenance["processing_chain"]
    path, steps, warnings = [], [], []
    if recipe["despike_method"] == "ml":
        masks = next((step["contributors"] for step in evidence if step["step"] == "despike"), [])
        applied = spectrum["despike_applied"]
        if applied:
            path.append("ML")
        else:
            warnings.append("Stored mask unavailable")
        steps.append(
            Step(
                operation="despike",
                inputs=[],
                status="applied" if applied else "not_applicable",
                parameters={"method": "ml"},
                results={
                    "contributors": masks,
                    "n_masked_channels": spectrum["n_masked_channels"],
                    "missing_regions": spectrum["despike_missing_regions"],
                },
            )
        )
    _stitch_evidence(recipe, spectrum, steps, warnings)
    laser = next((step for step in evidence if step["step"] == "laser_normalization"), None)
    stored = spectrum["spectrum_type"] == "laser_normalized"
    normalized = stored or (laser and laser["applied"])
    level = "norm" if normalized else "dark"
    path.append("norm" if normalized else "Dark · LN unavailable")
    steps.append(
        Step(
            operation="laser_normalization",
            inputs=[],
            status="applied" if normalized else "not_applicable",
            parameters={"basis": "stored" if stored else "scan_max_photodiode"},
            results=laser or {"stored": stored},
        )
    )
    return level, path, steps, warnings


def point_row(row_id, selector, recipe, scan, point, spectrum):
    provenance = spectrum["provenance"]
    channels = spectrum["channel_indices"]
    wn, wl, y = spectrum["wavenumber"], spectrum["wavelength"], spectrum["intensity"]
    if not (len(wn) == len(wl) == len(y)) or not np.isfinite([wn, wl, y]).all():
        raise ValueError("Incomplete or nonfinite point spectrum")
    x = wl if recipe["region"] == "R123" else wn
    level, path, steps, warnings = starting_path(spectrum, recipe)
    unit = provenance["intensity_unit"]
    label = f"{scan['target'] or 'Unnamed target'} · {scan['sol_number']} · p{point['point_index']}"
    node = Node(
        id=row_id,
        kind="point",
        label=label,
        parents=[],
        count=len(y),
        source={
            "scan": scan,
            "point": point,
            "spectrum_type": spectrum["spectrum_type"],
            "provenance": provenance,
            "identity": {
                "scan_name": scan["scan_name"],
                "sol": scan["sol_number"],
                "point_index": point["point_index"],
            },
        },
        selection={**provenance["selection"], "selector": selector, "recipe": recipe},
        axis=native_axis(x, channels, provenance),
        y_unit=unit if unit in ("counts", "au") else ("other" if unit else "unknown"),
        level=level,
        steps=steps,
        warnings=warnings,
        fit=None,
        curve_sha256=None,
        input_sha256_le_f64=array_sha256(y),
        columns_sha256=None,
    )
    return ResolvedRow(node, x, y, channels, wl, wn, path, provenance["source_digest"])


METHODS = {"mean": "Mean", "median": "Median", "trim_mean": "Trimmed mean"}


def reduction_info(average, n, effective, m, resolved_trim):
    """Report the actual cut, including the pipeline's plain mean fallback."""
    method = average["method"]
    cut = m if n > 2 * m else 0
    return {
        "method": method,
        "requested_trim_pct": average.get("trim_pct"),
        "resolved_trim_pct": resolved_trim,
        "effective_trim_pct_per_tail": effective,
        "m_trimmed_per_tail": m,
        "cut_per_tail": cut,
        "plain_mean_fallback": method == "trim_mean" and cut == 0,
    }


def average_row(row_id, selector, recipe, scan, points, spectrum, parents, resolved_trim):
    """Retain processed contributors, including omissions and partial coverage."""
    prov = spectrum["provenance"]
    count = len(parents)
    if not count or len({p.node.id for p in parents}) != count:
        raise ValueError("Expected distinct contributors")
    requested = selector.get("point_indices", list(points))
    actual = [parent.node.source["point"]["point_index"] for parent in parents]
    missing = sorted(set(requested) - set(actual))
    n_requested = (
        len(requested) if selector["kind"] == "subset" else max(len(requested), scan["n_points"])
    )
    info = reduction_info(
        selector["average"],
        count,
        spectrum["effective_trim_pct_per_tail"],
        spectrum["m_trimmed_per_tail"],
        resolved_trim,
    )
    step = next(s for s in prov["processing_chain"] if s["step"] == "aggregate")
    stored = prov["source_processing"]["spectrum_type"] == "laser_normalized"
    masks = [s for parent in parents for s in parent.node.steps if s.operation == "despike"]
    covered = sum(s.status == "applied" for s in masks)
    normalized = sum(parent.node.level == "norm" for parent in parents)
    path, steps, warnings = [], [], []
    if masks:
        status = "applied" if covered == count else "partial" if covered else "not_applicable"
        if covered:
            path.append("ML" if covered == count else f"ML {covered}/{count}")
        if covered < count:
            warnings.append(f"Stored masks applied to {covered}/{count} points")
        steps.append(
            Step(
                operation="despike",
                inputs=[],
                status=status,
                parameters={"method": "ml", "scope": "per_contributor"},
                results={
                    "covered": covered,
                    "n_points": count,
                    "missing_regions": spectrum["despike_missing_regions"],
                },
            )
        )
    _stitch_evidence(recipe, spectrum, steps, warnings)
    level = "norm" if normalized == count else "mixed" if normalized else "dark"
    path.append(
        {
            "norm": "norm",
            "mixed": f"Mixed · LN {normalized}/{count}",
            "dark": "Dark · LN unavailable",
        }[level]
    )
    if level == "mixed":
        warnings.append("Some points have no positive photodiode mean.")
    steps.append(
        Step(
            operation="laser_normalization",
            inputs=[],
            status={"norm": "applied", "mixed": "partial", "dark": "not_applicable"}[level],
            parameters={"basis": "stored" if stored else "scan_max_photodiode"},
            results={"normalized": normalized, "n_points": count},
        )
    )
    if n_requested > count:
        warnings.append(f"{count} of {n_requested} requested points used")
    method = METHODS[info["method"]]
    path.append("Mean" if info["plain_mean_fallback"] else method)
    if info["plain_mean_fallback"]:
        warnings.append("No values removed. Mean used.")
    elif info["method"] == "trim_mean" and info["resolved_trim_pct"] == 0:
        warnings.append(
            "Zero percent still trims at least one value per tail. For no trimming use Mean."
        )
    ids = [parent.node.id for parent in parents]
    steps.append(
        Step(
            operation="aggregate",
            inputs=ids,
            status="applied",
            parameters=selector["average"],
            results={**step, **info, "n_requested": n_requested, "omitted_indices": missing},
        )
    )
    selection = {
        **prov["selection"],
        "selector": selector,
        "recipe": recipe,
        "contributor_indices": actual,
        "omitted_indices": missing,
        "n_requested": n_requested,
        "n_used": count,
        "average": info,
        "laser_normalized": normalized,
        "stored_normalization": stored,
        "ml_covered": covered if masks else None,
    }
    suffix = (
        "scan" if selector["kind"] == "scan" else f"{count} point" + ("s" if count != 1 else "")
    )
    label = f"{scan['target'] or 'Unnamed target'} · {scan['sol_number']} · {path[-1]} ({suffix})"
    y = spectrum["intensity"]
    source = {
        "scan": scan,
        "spectrum_type": prov["source_processing"]["spectrum_type"],
        "provenance": prov,
        "identity": {
            "scan_name": scan["scan_name"],
            "sol": scan["sol_number"],
            "point_indices": selector.get("point_indices", "all"),
        },
    }
    first = parents[0]
    node = Node(
        id=row_id,
        kind=selector["kind"],
        label=label,
        parents=ids,
        count=len(y),
        source=source,
        selection=selection,
        axis=first.node.axis,
        y_unit=first.node.y_unit,
        level=level,
        steps=steps,
        fit=None,
        warnings=warnings,
        curve_sha256=None,
        input_sha256_le_f64=array_sha256(y),
        columns_sha256=None,
    )
    return ResolvedRow(
        node,
        first.x,
        y,
        first.channel_indices,
        first.wavelength,
        first.wavenumber,
        path,
        prov["source_digest"],
        parents,
    )
