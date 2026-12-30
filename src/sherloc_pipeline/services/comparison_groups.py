"""Combine compatible whole scans and retain the exact voting units and exposure rule."""

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from sherloc_pipeline.core.fitting import compute_noise_std
from sherloc_pipeline.models.comparison import Node, Step
from sherloc_pipeline.models.instrument import InstrumentState
from sherloc_pipeline.services.comparison import METHODS, ResolvedRow, array_sha256, reduction_info
from sherloc_pipeline.services.interactive_processing import StepError
from sherloc_pipeline.services.reference_import import digest


@dataclass(frozen=True)
class NoiseRule:
    signal: tuple[float, float]
    noise: tuple[float, float]
    factor: float = 1.0


NOISE_RULES = {
    "cm-1": NoiseRule((700.0, 1800.0), (2000.0, 2100.0)),
    "nm": NoiseRule((276.0, 357.0), (261.5, 262.3)),
}
OPTIONS = {"all_points": "All points", "scan_averages": "Mean of scan averages"}
MIXED_SHOTS = "Assumes intensity is proportional to shots. Fluorescence may not scale with shots."
UNKNOWN_SHOTS = "Shots per point unavailable. Combined as stored."
CHECK_MEMBERSHIP = "Check membership. Source relationships are incomplete."


def compare_plain_mean(row: ResolvedRow, mean: np.ndarray) -> ResolvedRow:
    """Compare the same prepared inputs, before any live correction or display transform."""
    unit = row.node.axis.unit
    rule = NOISE_RULES[unit]
    x = np.asarray(row.x)
    y = np.asarray(row.y)
    signal = (x >= rule.signal[0]) & (x <= rule.signal[1])
    noise = (x >= rule.noise[0]) & (x <= rule.noise[1])
    enough = bool(signal.any() and noise.sum() >= 2)
    rms = float(np.sqrt(np.mean((y[signal] - mean[signal]) ** 2))) if enough else None
    std = compute_noise_std(x, y, window=rule.noise) if enough else None
    exceeds = rms > rule.factor * std if enough else None
    check = {
        "unit": unit,
        "statistic": "population_standard_deviation",
        "signal_window": list(rule.signal),
        "noise_window": list(rule.noise),
        "factor": rule.factor,
        "signal_samples": int(signal.sum()),
        "noise_samples": int(noise.sum()),
        "rms_difference": rms,
        "noise_std": std,
        "exceeds_noise": exceeds,
        "mean_sha256_le_f64": array_sha256(mean),
        "stage": "before_live_processing",
    }
    warnings = row.node.warnings.copy()
    if exceeds:
        warnings.append("Differs from the mean by more than the noise.")
    elif not enough:
        warnings.append("Noise check unavailable. Insufficient samples in the comparison windows.")
    node = row.node.model_copy(
        update={
            "warnings": warnings,
            "selection": {**row.node.selection, "noise_check": check},
        }
    )
    return replace(row, node=node)


def instrument_value(value):
    """Use one representation for missing settings and equivalent numeric values."""
    if value is None:
        return None
    text = str(value).strip()
    if text.casefold() in ("", "n/a", "nan", "none"):
        return None
    try:
        number = float(text)
    except ValueError:
        return text
    return number if np.isfinite(number) else None


def instrument_settings(scan):
    raw = scan.loupe_metadata or scan.pds4_metadata or {}
    instrument, ccd = scan.instrument_state, scan.ccd_configuration

    def read(record, key, field):
        normalized = instrument_value(getattr(record, field, None))
        if normalized is not None:
            return normalized
        if key in ("LASER_INT_TIME", "LASER_REP_RATE"):
            parsed = InstrumentState.parse_time_value(raw.get(key))
            if parsed is not None:
                return parsed
        return instrument_value(raw.get(key))

    settings = {
        "laser_int_time_us": read(instrument, "LASER_INT_TIME", "laser_int_time_us"),
        "laser_rep_rate_hz": read(instrument, "LASER_REP_RATE", "laser_rep_rate_hz"),
        "laser_current_a": read(instrument, "LASER_CURRENT", "laser_current_a"),
        "calibration_version": instrument_value(raw.get("calibration_version")),
    }
    for field in (
        "gain_2d",
        "mode_2d",
        "region_enable",
        "horz_clock_lim",
        "vert_col1_low",
        "vert_col1_high",
        "vert_col2_low",
        "vert_col2_high",
        "vert_col3_low",
        "vert_col3_high",
    ):
        key = field.upper() if field in ("mode_2d", "region_enable") else "CCD_" + field.upper()
        settings[field] = read(ccd, key, field)
    return settings


def normalization_key(value):
    normalized = instrument_value(value)
    return None if normalized is None or str(normalized).casefold() == "n" else normalized


def target_key(target):
    return " ".join((target or "").replace("_", " ").casefold().split())


@dataclass(frozen=True)
class Member:
    scan: dict
    settings: dict
    points: tuple[ResolvedRow, ...]
    stacked: np.ndarray
    requested: list[int]
    missing_regions: list[str]
    average: ResolvedRow | None = None
    plain: np.ndarray | None = None

    @property
    def shots(self):
        return self.scan["shots_per_point"]

    def evidence(self):
        n = len(self.points)
        used = [p.node.source["point"]["point_index"] for p in self.points]
        info = {
            "id": self.scan["id"],
            "scan_name": self.scan["scan_name"],
            "sol": self.scan["sol_number"],
            "n_used": n,
            "n_requested": max(len(self.requested), self.scan["n_points"]),
            "point_indices": used,
            "omitted_indices": sorted(set(self.requested) - set(used)),
            "shots_per_point": self.shots,
            "instrument": self.settings,
            "native_digest": digest([p.native_digest for p in self.points]),
            "source_digest": digest([p.source_digest for p in self.points]),
            "normalization": self.points[0].node.steps[-1].parameters["basis"],
            "max_photodiode": self.points[0].node.steps[-1].results.get("max_photodiode"),
        }
        if self.average:
            info["average"] = self.average.node.selection["average"]
        return info


def check_compatibility(members: list[Member]):
    first = members[0]
    base = first.points[0]
    axis = base.node.axis
    origin = base.node.source["provenance"]
    target = target_key(first.scan["target"])
    if not target or not first.scan["scan_type"]:
        raise StepError(422, "A recorded target and scan type are required.")

    def basis(prov):
        return (
            prov["intensity_unit"],
            prov["source_processing"]["spectrum_type"],
            normalization_key(prov["source"]["processing_applied"]),
            tuple(sorted({sp["processing_level"] for sp in prov["source_spectra"]})),
        )

    for member in members:
        scan = member.scan
        if (
            target_key(scan["target"]) != target
            or scan["scan_type"] != first.scan["scan_type"]
            or scan["target_type"] != first.scan["target_type"]
        ):
            raise StepError(422, "Choose scans of one target and type.")
        if any(point.node.level != "norm" for point in member.points):
            raise StepError(422, "Laser normalization is incomplete. Keep the scans separate.")
        point = member.points[0]
        native = point.node.axis
        prov = point.node.source["provenance"]
        # axis_sha256 includes *both complete* native arrays before region selection.
        if (
            axis != native
            or point.channel_indices != base.channel_indices
            or prov["axis_sha256"] != origin["axis_sha256"]
            or prov["excitation_basis"] != origin["excitation_basis"]
            or prov["excitation_nm"] != origin["excitation_nm"]
            or scan["laser_wavelength_nm"] != first.scan["laser_wavelength_nm"]
        ):
            raise StepError(422, "Axes differ. These scans cannot be averaged.")
        if member.settings != first.settings:
            raise StepError(
                422, "Calibration or instrument settings differ. Keep the scans separate."
            )
        for contributor in member.points:
            if (
                basis(contributor.node.source["provenance"]) != basis(origin)
                or contributor.node.steps[-1].parameters["basis"]
                != base.node.steps[-1].parameters["basis"]
            ):
                raise StepError(
                    422, "Intensity or normalization methods differ. Keep the scans separate."
                )
    shots = {m.shots for m in members}
    if None in shots and len(shots) > 1:
        raise StepError(422, "Cannot combine recorded and missing shots per point.")
    if any(s is not None and s <= 0 for s in shots):
        raise StepError(422, "Shots per point must be positive.")


def reduce_members(members, selector, config, compute_average: Callable):
    """Reduce prepared points once, or prepared scan outputs once, in the requested basis."""
    pooled = selector["option"] == "all_points"
    chosen = selector["average"] if pooled else {"method": "mean"}
    counts = [m.shots for m in members]
    mixed = len(set(counts)) > 1
    reference = max(counts) if counts[0] is not None else None
    if pooled:
        values = np.concatenate([m.stacked for m in members], axis=0)
        exposure = np.repeat(counts, [len(m.points) for m in members]) if mixed else None
    else:
        values = np.stack([m.average.y for m in members])
        exposure = np.asarray(counts) if mixed else None

    def reduce(values, average):
        method = average["method"]
        weights = None
        if mixed:
            values = values.astype(np.float64) / exposure[:, None]
            if method == "mean":
                weights = exposure
        y, effective, cut, _ = compute_average(
            values, method, average.get("trim_pct"), config, weights=weights
        )
        if mixed and method == "trim_mean" and not 0 < 2 * cut < len(values):
            # Nothing can be trimmed. The mean that takes its place is weighted like any other.
            weights = exposure
            y = compute_average(values, "mean", None, config, weights=weights)[0]
        return (y * reference if mixed else y), effective, cut, weights

    result, effective, cut, weights = reduce(values, chosen)
    plain = None
    if pooled and chosen["method"] != "mean":
        plain = reduce(values, {"method": "mean"})[0]
    elif not pooled and any(m.plain is not None for m in members):
        ordinary = np.asarray(
            [m.plain if m.plain is not None else m.average.y for m in members], dtype=np.float64
        )
        plain = reduce(ordinary, {"method": "mean"})[0]
    policy = {
        "reference_count": reference,
        "mixed": mixed,
        "per_shot": mixed,
        "output_multiplier": reference if mixed else 1,
        "unit": "point" if pooled else "scan",
        "weight_basis": "shots" if weights is not None else "equal",
        "weights": weights.tolist() if weights is not None else [1] * len(values),
    }
    return result, plain, policy, effective, cut


def group_row(
    row_id,
    selector,
    recipe,
    members,
    config,
    compute_average,
    resolved_trim,
    *,
    incomplete=False,
    reviewed=False,
):
    """Build an ordered parent graph, with one reduction before any corrections."""
    y, plain, exposure, effective, cut = reduce_members(members, selector, config, compute_average)
    if not np.isfinite(y).all():
        raise StepError(422, "The combined signal contains nonfinite values.")
    option = selector["option"]
    pooled = option == "all_points"
    points = tuple(p for member in members for p in member.points)
    parents = points if pooled else tuple(m.average for m in members)
    ids = [p.node.id for p in parents]
    evidence = [m.evidence() for m in members]
    total = len(points)
    requested = sum(m["n_requested"] for m in evidence)
    warnings = []
    if incomplete:
        warnings.append(CHECK_MEMBERSHIP)
    if requested > total:
        warnings.append(f"{total} of {requested} requested points used")
    average = selector["average"] if pooled else {"method": "mean"}
    reduction = reduction_info(average, len(parents), effective, cut, resolved_trim)
    reductions = [reduction] if pooled else [m["average"] for m in evidence]
    robust = any(r["method"] != "mean" and not r["plain_mean_fallback"] for r in reductions)
    if exposure["mixed"]:
        detail = ", ".join(
            f"{m['scan_name']} (sol {m['sol']}): {m['shots_per_point']}" for m in evidence
        )
        exposure["warning"] = f"Shots per point · {detail}. {MIXED_SHOTS}"
        exposure["assumption"] = MIXED_SHOTS
        warnings.append(exposure["warning"])
        if robust:
            warnings.append(
                "Per shot, each point counts once."
                if pooled
                else "Within each scan, each per-shot point counts once."
            )
    elif exposure["reference_count"] is None:
        warnings.append(UNKNOWN_SHOTS)

    label = "Mean" if reduction["plain_mean_fallback"] else METHODS[average["method"]]
    if reduction["plain_mean_fallback"]:
        warnings.append("No values removed. Mean used.")
    elif pooled and reduction["resolved_trim_pct"] == 0:
        warnings.append(
            "Zero percent still trims at least one value per tail. For no trimming use Mean."
        )
    if not pooled:
        for member in members:
            for warning in member.average.node.warnings:
                if warning.startswith(("Zero percent", "No values removed")):
                    warnings.append(f"Sol {member.scan['sol_number']} · {warning}")

    masks = [s for p in points for s in p.node.steps if s.operation == "despike"]
    covered = sum(s.status == "applied" for s in masks)
    missing_regions = sorted({r for m in members for r in m.missing_regions})
    if masks and covered < total:
        warnings.append(f"Stored masks applied to {covered}/{total} points")
    if missing_regions:
        warnings.append("Stored masks not applied. Missing " + ", ".join(missing_regions))
    path = []
    if covered:
        path.append("ML" if covered == total else f"ML {covered}/{total}")
    path.append("norm")
    if exposure["mixed"]:
        path.append("Per shot")
    path += [OPTIONS[option]]
    if pooled:
        path.append(label)
    steps = [
        Step(
            operation="combine_scans",
            inputs=ids,
            status="applied",
            parameters={
                "option": option,
                "method": average["method"],
                "normalization": "per_scan",
                "exposure": exposure,
            },
            results={
                "output": "input_y",
                "n_points": total,
                "n_scans": len(members),
                "reduction": reduction,
            },
        )
    ]
    first = points[0]
    selection = {
        "mode": "group",
        "option": option,
        "selector": selector,
        "recipe": recipe,
        "members": evidence,
        "n_requested": requested,
        "n_used": total,
        "exposure": exposure,
        "missing_regions": missing_regions,
        "laser_normalized": total,
        "ml_covered": covered if masks else None,
        "stored_normalization": first.node.source["spectrum_type"] == "laser_normalized",
        "membership_incomplete": incomplete,
        "membership_reviewed": incomplete and reviewed,
    }
    if pooled:
        selection["average"] = reduction
    else:
        selection["outer_average"] = reduction
    fingerprint = digest(
        {
            "members": evidence,
            "source": selector,
            "exposure": exposure,
            "inputs": [p.source_digest for p in parents],
            "membership_incomplete": incomplete,
            "method": recipe["despike_method"],
        }
    )
    # Only common axis and instrument evidence belongs on the combined row.
    origin = first.node.source["provenance"]
    provenance = {
        key: origin[key]
        for key in (
            "axis_source",
            "axis_sha256",
            "calibration_version",
            "excitation_nm",
            "excitation_basis",
            "wavelength_unit",
            "wavenumber_unit",
            "intensity_unit",
            "region",
            "application",
        )
    }
    provenance.update(
        source_digest=fingerprint, processing_chain=[step.model_dump() for step in steps]
    )
    source = {
        "identity": {
            "members": [
                {"scan_name": m["scan_name"], "sol": m["sol"], "point_indices": "all"}
                for m in evidence
            ]
        },
        "target": members[0].scan["target"],
        "scan_type": members[0].scan["scan_type"],
        "synthetic": any(m.scan["synthetic"] for m in members),
        "provenance": provenance,
    }
    node = Node(
        id=row_id,
        kind="group",
        label=f"{source['target']} · {len(members)} scans",
        count=len(y),
        source=source,
        selection=selection,
        axis=first.node.axis,
        parents=ids,
        y_unit=first.node.y_unit,
        level="norm",
        steps=steps,
        fit=None,
        warnings=warnings,
        curve_sha256=None,
        input_sha256_le_f64=array_sha256(y),
        native_columns_sha256=None,
    )
    result = ResolvedRow(
        node,
        first.x,
        y.tolist(),
        first.channel_indices,
        first.wavelength,
        first.wavenumber,
        path,
        fingerprint,
        parents,
    )
    return compare_plain_mean(result, plain) if plain is not None else result
