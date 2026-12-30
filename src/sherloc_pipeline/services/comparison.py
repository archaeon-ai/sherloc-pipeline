"""Capture an interactive result and its evidence without changing any samples."""

import hashlib
from dataclasses import dataclass

import numpy as np

from sherloc_pipeline.models.comparison import NativeAxis, Node, Step
from sherloc_pipeline.services.reference_import import digest

MAX_CHANNELS = 16_384


def array_sha256(values) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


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
    return NativeAxis(
        quantity="raman_shift",
        unit="cm-1",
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

    @property
    def result_digest(self):
        return digest(
            {
                "source_digest": self.source_digest,
                "node": self.node.model_dump(exclude={"id", "label", "curve_sha256"}),
                "y": array_sha256(self.y),
            }
        )

    def response(self, revision):
        n = self.node
        return {
            "row_id": n.id,
            "revision": revision,
            "source_digest": self.source_digest,
            "result_digest": self.result_digest,
            "selection": n.selection,
            "label": n.label,
            "synthetic": n.source["scan"]["synthetic"],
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
            "provenance": n.source["provenance"],
            "warnings": n.warnings,
        }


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
        axis=native_axis(wn, channels, provenance),
        y_unit=unit if unit in ("counts", "au") else ("other" if unit else "unknown"),
        level=level,
        steps=steps,
        warnings=warnings,
        fit=None,
        curve_sha256=None,
        input_sha256_le_f64=array_sha256(y),
    )
    return ResolvedRow(node, wn, y, channels, wl, wn, path, provenance["source_digest"])
