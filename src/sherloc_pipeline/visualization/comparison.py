"""Draw and verify spectral comparisons at physical size.

To reconstruct a download offline, copy this file beside spectra.csv and
metadata.json and run python comparison.py. Dependencies are NumPy, Pillow
and Matplotlib. The web renderer and local reader share the same artists.
"""

import base64
import csv
import re
from datetime import datetime
from itertools import islice
from xml.etree import ElementTree
import hashlib
import io
import json
import math
import sys
import zipfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image
from matplotlib.backends.backend_agg import RendererAgg

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000")
PATTERNS = ("solid", "longdash", "dashdot", "dot")
STROKES = {
    "solid": "-",
    "shortdash": (0, (3, 1.8)),
    "longdash": (0, (6, 2)),
    "dot": (0, (1, 1.5)),
    "dashdot": (0, (5, 2, 1, 2)),
}
INK = "#1E293B"
MM_PER_PT = 25.4 / 72


class FigureError(ValueError):
    """A refusal written for the user. Other errors never leave the renderer."""


def font_file(families):
    for face in families:
        try:
            file = font_manager.findfont(face, fallback_to_default=False)
        except ValueError:
            continue
        return face, Path(file)
    raise FigureError("No supported figure typeface is available")


def fallback_fonts(file, text):
    missing = {ord(c) for c in text} - font_manager.get_font(file).get_charmap().keys()
    if not missing:
        return {}
    fallback = Path(font_manager.findfont("DejaVu Sans", fallback_to_default=False))
    if missing - font_manager.get_font(fallback).get_charmap().keys():
        raise FigureError("The figure typefaces cannot display every character in the labels")
    return {"DejaVu Sans": hashlib.sha256(fallback.read_bytes()).hexdigest()}


def bounds(defaults, options):
    low = defaults[0] if options["minimum"] is None else options["minimum"]
    high = defaults[1] if options["maximum"] is None else options["maximum"]
    if not math.isfinite(high - low) or not low < high:
        raise FigureError("Choose finite, distinct axis limits")
    return [low, high]


def ticks(limits, step):
    """Use exact decimal multiples, including a tick exactly at a specified end."""
    low, high = (Decimal(str(v)) for v in limits)
    interval = Decimal(str(step))
    first = math.ceil(low / interval)
    last = math.floor(high / interval)
    if last - first > 500:
        raise FigureError("Too many ticks. Increase the interval.")
    values = [i * interval for i in range(first, last + 1)]
    places = max(0, -interval.normalize().as_tuple().exponent)
    labels = [
        format(v.normalize(), "E") if places > 9 or abs(v) >= 1e10 else format(v, f".{places}f")
        for v in values
    ]
    result = [float(v) for v in values]
    if len(result) != len(set(result)):
        raise FigureError("The axis interval is too small to distinguish adjacent values")
    return result, labels


def default_step(span, previous=None):
    raw = span / 6 if previous is None else previous
    if not math.isfinite(raw) or raw <= 0:
        raise FigureError("Choose finite, distinct axis limits")
    power = 10.0 ** math.floor(math.log10(raw))
    for factor in (1, 2, 5, 10, 20):
        step = factor * power
        if math.isfinite(step) and (step >= raw if previous is None else step > raw):
            return step
    raise FigureError("Choose a different axis interval")


def axis(limits, label, unit, show, options, reverse=False, zoom=False):
    explicit = zoom or options["minimum"] is not None or options["maximum"] is not None
    step = options["interval"] or default_step(limits[1] - limits[0])
    values, numbers = ticks(limits, step)
    return dict(
        limits=limits,
        mode="explicit" if explicit else "auto",
        direction="decreasing" if reverse else "increasing",
        label=label if options["visible"] else "",
        unit=unit,
        show_ticks=show if options["ticks"] is None else options["ticks"],
        show_numbers=show if options["numbers"] is None else options["numbers"],
        ticks=values,
        numbers=numbers,
        step=step,
    )


def relative_luminance(color):
    """Linear-light sRGB for contrast against the white page."""
    rgb = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
    return sum(v * k for v, k in zip(linear, (0.2126, 0.7152, 0.0722), strict=True))


def measure(curve, interval):
    """Measure the unique interior maximum above the two native endpoints."""
    x, y = curve["x"], curve["y"]
    lo, hi = interval
    failure = FigureError(f"{curve['label']}: Choose one peak inside the interval.")
    indices = [i for i, value in enumerate(x) if lo <= value <= hi]
    if len(indices) < 3 or not lo < hi:
        raise failure
    left, right = indices[0], indices[-1]
    # The interval must be covered by one continuous segment. A gap just
    # inside a bound also matters even if no selected samples precede it.
    starts = [0, *curve["break_before"], len(x)]
    if not any(
        a <= left <= right < b and x[a] <= lo and hi <= x[b - 1] for a, b in zip(starts, starts[1:])
    ):
        raise failure
    if len(indices) != right - left + 1 or any(x[i] >= x[i + 1] for i in range(left, right)):
        raise failure
    values = y[left : right + 1]
    if not all(math.isfinite(v) for v in values):
        raise failure
    highest = max(values)
    if highest in (values[0], values[-1]) or values.count(highest) > 1:
        raise failure
    heights = [
        y[i] - (y[left] + (y[right] - y[left]) * (x[i] - x[left]) / (x[right] - x[left]))
        for i in range(left + 1, right)
    ]
    height = max(heights)
    peak = left + 1 + heights.index(height)
    if (
        not math.isfinite(height)
        or height <= 0
        or heights.count(height) != 1
        or not y[peak - 1] < y[peak] > y[peak + 1]
    ):
        raise failure
    return {
        "left_index": left,
        "right_index": right,
        "left_x": x[left],
        "right_x": x[right],
        "peak_index": peak,
        "peak_x": x[peak],
        "height": height,
    }


def display_factors(curves, settings):
    match = settings["peak_match"]
    manual = settings["manual_scales"]
    measurements = {}
    if match:
        measurements = {c["id"]: measure(c, match["interval"]) for c in curves}
        anchor = measurements[match["anchor_id"]]["height"]
    factors = []
    for c in curves:
        key = c["id"]
        measured = measurements.get(key)
        scale = anchor / measured["height"] if measured else manual.get(key, 1.0)
        if not math.isfinite(scale) or scale <= 0:
            raise FigureError("Display scale must be positive and finite")
        factors.append(
            dict(
                scale=scale,
                scale_source="peak" if measured else "manual" if key in manual else "native",
                measurement=measured,
                manual_offset=settings["manual_offsets"].get(key, 0.0),
            )
        )
    return factors


def union(segments):
    """The stretches that at least one segment covers, in order and apart from each other."""
    merged = []
    for a, b in sorted(segments):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def common_coverage(curves, limits):
    """Whether some stretch of the range lies within a continuous segment of every curve."""
    shared = [tuple(limits)]
    for c in curves:
        x = c["x"]
        starts = [0, *c["break_before"], len(x)]
        segments = union((min(x[a:b]), max(x[a:b])) for a, b in zip(starts, starts[1:]))
        shared = [(max(a, c0), min(b, c1)) for a, b in shared for c0, c1 in segments]
        shared = [(a, b) for a, b in shared if a < b]
    return len(curves) < 2 or bool(shared)


def stack(curves, settings):
    """Resolve all factors from the unscaled signals, then place the visible samples."""
    x_limits = settings["x_limits"]
    overlay = settings["mode"] == "overlay"
    factors = display_factors(curves, settings)
    warnings = []
    window = (276, 357) if curves[0]["x_unit"] == "nm" else (640, 4200)

    def unusable(pair):
        return pair[0] >= pair[1] or any(
            not any(pair[0] <= x <= pair[1] for x in c["x"]) for c in curves
        )

    automatic_x = [
        max(window[0], *(min(c["x"]) for c in curves)),
        min(window[1], *(max(c["x"]) for c in curves)),
    ]
    if unusable(automatic_x):
        automatic_x = [min(min(c["x"]) for c in curves), max(max(c["x"]) for c in curves)]
    if x_limits and unusable(x_limits):
        raise FigureError("A spectrum has no samples in the current range. Reset axes.")
    limits = x_limits or automatic_x
    options = settings["options"]
    limits = bounds(limits, options["x_axis"])
    if any(not any(limits[0] <= x <= limits[1] for x in c["x"]) for c in curves):
        raise FigureError("A spectrum has no samples in the current range. Reset axes.")
    ends = (options["x_axis"]["minimum"], options["x_axis"]["maximum"])
    by_hand = bool(x_limits) or any(v is not None for v in ends)
    if by_hand and any(
        automatic_x[0] <= x <= automatic_x[1] and not limits[0] <= x <= limits[1]
        for c in curves
        for x in c["x"]
    ):
        warnings.append("Horizontal range cropped")
    if not common_coverage(curves, limits):
        warnings.append("No common coverage")
    spans = []
    totals = []
    for c, factor in zip(curves, factors, strict=True):
        x = np.asarray(c["x"])
        visible = (x >= limits[0]) & (x <= limits[1])
        signal = np.asarray(c["y"], dtype=float)
        if c.get("fit_y") is not None:
            model = np.asarray(c["fit_y"], dtype=float)
            valid = np.isfinite(model)
            if not (valid & visible).any():
                warnings.append(f"{c['label']}: Fit outside the current range")
            elif (valid & ~visible).any():
                warnings.append(f"{c['label']}: Fit cropped")
            signal = np.concatenate([signal, model[valid]])
            visible = np.concatenate([visible, visible[valid]])
        with np.errstate(over="ignore"):
            scaled = signal * factor["scale"]
        if not np.isfinite(scaled).all():
            raise FigureError("Display scale produces a nonfinite intensity")
        values = scaled[visible]
        spans.append((float(values.min()), float(values.max())))
        totals.append((float(scaled.min()), float(scaled.max())))
    gap = 0.2 * (max(b - a for a, b in spans) or max(abs(a) for a, b in spans) or 1)
    automatic = [0.0] * len(curves)
    for i in range(len(curves) - 2, -1, -1):
        automatic[i] = automatic[i + 1] + spans[i + 1][1] - spans[i][0] + gap
    placed = []
    for i, factor in enumerate(factors):
        adjusted = automatic[i] + factor["manual_offset"]
        if not all(math.isfinite(v + adjusted) for v in totals[i]):
            raise FigureError("Offset produces a nonfinite intensity")
        applied = 0.0 if overlay else adjusted
        factor.update(auto_offset=automatic[i], offset=applied)
        placed.append((spans[i][0] + applied, spans[i][1] + applied))
    lo, hi = min(a for a, _ in placed), max(b for _, b in placed)
    if not overlay and any(a <= d for (a, _), (_, d) in zip(placed, placed[1:])):
        warnings.append("Stacked spectra overlap or cross in the current range.")
    pad = 0.05 * (hi - lo or 1)
    vertical = bounds([lo - pad, hi + pad], options["y_axis"])
    for c, (a, b), factor in zip(curves, placed, factors, strict=True):
        if b < vertical[0] or a > vertical[1]:
            raise FigureError(f"{c['label']}: No samples in the current intensity range")
        if a < vertical[0] or b > vertical[1]:
            warnings.append(f"{c['label']}: Intensity cropped")
            if c.get("fit_y") is not None:
                supported = [
                    y * factor["scale"] + factor["offset"]
                    for x, y in zip(c["x"], c["fit_y"], strict=True)
                    if y is not None and limits[0] <= x <= limits[1]
                ]
                if supported and not any(vertical[0] <= y <= vertical[1] for y in supported):
                    warnings.append(f"{c['label']}: Fit outside the current intensity range")
                elif any(not vertical[0] <= y <= vertical[1] for y in supported):
                    warnings.append(f"{c['label']}: Fit cropped")
    return limits, vertical, gap, factors, warnings


def line_styles(curves, factors, settings, warnings):
    """Keep each automatic slot stable after reordering and inside an overlay."""
    overrides = settings["options"]["styles"]
    overlay = settings["mode"] == "overlay"
    # An automatic name takes its library trace, if only one row shows it, or the slot number
    # when its label is repeated or a typed name already uses it. The page refuses to type the
    # name another row has.
    automatic = [c["label"].strip() for c in curves]
    counts = Counter(automatic)
    typed = {(overrides.get(c["id"], {}).get("name") or "").strip() for c in curves}
    traces = Counter(c.get("trace_label") for c in curves)
    names = []
    for c, label in zip(curves, automatic, strict=True):
        if counts[label] > 1 or label in typed:
            trace = c.get("trace_label")
            label += f" · {trace if trace and traces[trace] == 1 else c['palette_slot'] + 1}"
        names.append(label)
    seen = set()
    rows = []
    for i, (curve, factor, name) in enumerate(zip(curves, factors, names, strict=True)):
        choice = overrides.get(curve["id"], {})
        slot = curve["palette_slot"]
        block, position = divmod(slot, len(COLORS))
        pattern = (block + position if overlay else block) % len(PATTERNS)
        name = (choice.get("name") or name).strip()
        color = (choice.get("color") or COLORS[position]).upper()
        line = choice.get("line") or PATTERNS[pattern]
        if 1.05 / (relative_luminance(color) + 0.05) < 3:
            warnings.append(f"{name}: Low contrast against white")
        if (color, line) in seen:
            warnings.append(f"{name}: Repeated color and line pattern")
        seen.add((color, line))
        rows.append(
            dict(
                id=curve["id"],
                order=i + 1,
                label=name,
                color=color,
                color_mode="manual" if choice.get("color") else "auto",
                line=line,
                line_mode="manual" if choice.get("line") else "auto",
                palette_slot=slot,
                width_pt=choice.get("width_pt") or settings["artwork"]["trace_width_pt"],
                **factor,
                keep_own_settings=curve["keep_own_settings"],
            )
        )
    if len({s["label"] for s in rows}) != len(rows):
        raise FigureError("Choose a unique name for each spectrum")
    if overlay and len(curves) > 20:
        warnings.append("More than 20 spectra. Consider Stack.")
    return rows


def common_unit(curves):
    same_role = len({bool(c.get("laboratory")) for c in curves}) == 1
    units = {c["y_unit"] for c in curves}
    return same_role and len(units) == 1 and not units.intersection({"unknown", "other"})


def unit_label(unit):
    return "a.u." if unit == "au" else unit


def names_and_paths(curves, rows, xlim, options, warnings):
    visible = options["legend_position"] != "off"
    numbered = len(rows) >= 3
    fits = sum(c.get("fit_y") is not None for c in curves)
    content = options["legend_content"]
    if content == "auto":
        content = "names"
    unlike = not common_unit(curves)
    caption = []
    groups = []
    for i, (c, row) in enumerate(zip(curves, rows, strict=True), 1):
        label = row["label"]
        unit = (
            (c.get("stated_unit") or "other") if c["y_unit"] == "other" else unit_label(c["y_unit"])
        )
        name = label + (f" ({unit})" if unlike else "")
        text = f"{i}  {name}" if numbered else name
        if content == "numbers":
            text = str(i)
        elif content == "names_and_path" and c.get("path"):
            text += "\n" + " → ".join(c["path"])
        support = c["baseline_bounds"]
        note = ""
        if support and (xlim[0] < support[0] or xlim[1] > support[1]):
            note = f"base {support[0]:g}–{support[1]:g} cm⁻¹"
            text += "\n" + note
        caption.append(f"{i}  {name}" + (" · " + note if note else ""))
        entries = [(c["id"] + "-signal", text)]
        if c.get("fit_y") is not None:
            prefix = f"{i}  " if fits > 1 else ""
            entries.append((c["id"] + "-fit", prefix + c["fit_domain"].capitalize() + " fit"))
        if visible:
            groups.append(entries)
    if fits > 1 and (options.get("mode") == "overlay" or any("overlap" in w for w in warnings)):
        warnings.append("Overlapping fits may be difficult to distinguish.")
    return groups, content, "\n".join(caption)


def measure_text(font, fallback, text_pt):
    renderer = RendererAgg(1, 1, 144)
    prop = font_manager.FontProperties(family=[font, *fallback], size=text_pt)

    def width(text):
        return renderer.get_text_width_height_descent(text, prop, False)[0] * 25.4 / 144

    return width


def wrap_label(text, width, available):
    parts = []
    for paragraph in text.splitlines():
        if width(paragraph) <= available:
            parts.append(paragraph)
            continue
        current = ""
        for word in paragraph.split():
            if width(word) > available:
                raise FigureError(
                    "Legend name exceeds the page width. Use a shorter name or a wider page."
                )
            joined = (current + " " + word).strip()
            if width(joined) > available:
                parts.append(current)
                current = word
            else:
                current = joined
        parts.append(current)
    return "\n".join(parts)


def legend_lines(groups, position, page_width, size, width):
    """Pack a source and its fit together whenever the pair fits on one line."""
    em = MM_PER_PT * size
    swatch, space = 2.35 * em, 1.25 * em
    right = position == "right"
    usable = min(page_width * 0.41, page_width - 29) if right else page_width - 6
    lines, heights = [], []
    used = widest = 0
    pitch = 4.5 * size / 7
    for group in groups:
        items = []
        for artist, name in group:
            text = wrap_label(name, width, usable - swatch - 0.4)
            pieces = text.splitlines()
            length = max(width(v) for v in pieces) + swatch + 0.4
            items.append(({"artist": artist, "text": text}, length, len(pieces) * pitch))
        group_size = sum(item[1] for item in items) + space * (len(items) - 1)
        if used and group_size <= usable and used + space + group_size > usable:
            used = 0
        for item, length, height in items:
            if right or not used or used + space + length > usable:
                lines.append([])
                heights.append(0)
                used = 0
            lines[-1].append(item)
            used += (space if used else 0) + length
            widest = max(widest, used)
            heights[-1] = max(heights[-1], height)
    return dict(
        visible=position != "off",
        position=position if position != "off" else "below",
        lines=lines,
        line_heights_mm=heights,
        line_pitch_mm=pitch,
        bottom_mm=2.0,
        left_mm=page_width - 2.5 - widest if right else None,
    )


def fit_ticks(spec, choice, length, size, width, horizontal, grid, stroke_pt):
    numbered = spec["show_numbers"]
    if not (numbered or spec["show_ticks"] or grid) or len(spec["ticks"]) < 2:
        return False
    if numbered:
        extents = [width(t) if horizontal else MM_PER_PT * size for t in spec["numbers"]]
        needed = max((a + b) / 2 for a, b in zip(extents, extents[1:])) + 1
    else:
        # Centers of bare marks or grid lines stay two stroke widths apart.
        needed = 2 * stroke_pt * MM_PER_PT
    spacing = length * spec["step"] / (spec["limits"][1] - spec["limits"][0])
    if spacing >= needed:
        return False
    if choice["interval"] is not None:
        kind = "labels" if numbered else "marks"
        raise FigureError(f"Tick {kind} overlap. Increase the interval or page size.")
    spec["step"] = default_step(spec["limits"][1] - spec["limits"][0], spec["step"])
    spec["ticks"], spec["numbers"] = ticks(spec["limits"], spec["step"])
    return True


def fit_page(
    options,
    page_width,
    text_pt,
    width,
    axes,
    legend,
    numbered,
    annotation,
    count,
    overlay,
    stroke_pt,
):
    em = MM_PER_PT * text_pt
    pitch = legend["line_pitch_mm"]
    key_height = sum(legend["line_heights_mm"])
    right_key = legend["position"] == "right"
    above = legend["position"] == "above"
    base = 76 + (0 if overlay else 10 * max(0, count - 5))
    default_height = (
        max(base, key_height + 6) if right_key else base + max(0, key_height - 2 * pitch)
    )
    height = options["page"]["height_mm"] or default_height
    if height > 360:
        raise FigureError("Figure exceeds 360 mm. Select fewer spectra or shorten the key.")
    if right_key:
        legend["bottom_mm"] = (height - key_height) / 2
    elif above:
        legend["bottom_mm"] = height - key_height - 1.5 - (pitch if annotation else 0)
    x, y = axes["x"], axes["y"]

    def label_margin(spec, vertical=False):
        space = 2 + (1.4 * em + 1.4 if spec["label"] else 0)
        if spec["show_ticks"]:
            space += 1
        if spec["show_numbers"]:
            space += 1.2 + (
                max((width(v) for v in spec["numbers"]), default=0) if vertical else 1.2 * em
            )
        return space

    for _ in range(12):
        x_edge = 1.6 + (
            max((width(v) for v in x["numbers"]), default=0) / 2 if x["show_numbers"] else 0
        )
        left = max(label_margin(y, True), x_edge)
        bottom = label_margin(x) + (key_height if not above and not right_key else 0)
        right = max((0.025 * page_width + 1.4 * em + 1.5) if numbered else 3, x_edge)
        if right_key:
            right += page_width - legend["left_mm"]
        top = 2 + em * 0.6 + (key_height if above else 0) + (pitch if annotation else 0)
        available_w, available_h = page_width - left - right, height - bottom - top
        if min(available_w, available_h) < 12 or legend["bottom_mm"] < 1:
            raise FigureError(
                "Insufficient space for the plot. Increase page size or shorten the key."
            )
        grid = options["grid"]
        x_grid, y_grid = grid in ("x", "both"), grid in ("y", "both")
        if fit_ticks(x, options["x_axis"], available_w, text_pt, width, True, x_grid, stroke_pt):
            continue
        if fit_ticks(y, options["y_axis"], available_h, text_pt, width, False, y_grid, stroke_pt):
            continue
        if width(x["label"]) > available_w:
            raise FigureError("X label exceeds the plot width")
        if width(y["label"]) > available_h + 2:
            raise FigureError("Y label exceeds the plot height")
        return height, [left, bottom, right, top]
    raise FigureError("Tick labels overlap. Increase the page size.")


def layout(curves, settings):
    options, defaults = settings["options"], settings["artwork"]
    artwork = options["page"]
    widths = {**defaults["science_mm"], **defaults["alternate_mm"]}
    page_width = artwork["width_mm"] or widths[artwork["preset"]]
    text_pt = artwork["text_pt"] or defaults["text_pt"]
    overlay = settings["mode"] == "overlay"
    xlim, ylim, gap, factors, warnings = stack(curves, settings)
    xunit = curves[0]["x_unit"]
    nm = xunit == "nm"
    if nm and options["reverse_x"]:
        raise FigureError("Reverse X is available only for Raman shift")
    xo, yo = options["x_axis"], options["y_axis"]
    horizontal = xo["title"] or ("Wavelength" if nm else "Raman shift")
    x_label = horizontal + (" (nm)" if nm else " (cm⁻¹)")
    units = {c["y_unit"] for c in curves}
    comparable = common_unit(curves)
    if any(c.get("laboratory") for c in curves):
        if not all(c.get("laboratory") for c in curves):
            warnings.append("Instrument settings and processing may differ from the sample's.")
        # A custom unit is compared as its source states it.
        stated = {
            (c["y_unit"], c.get("stated_unit") if c["y_unit"] == "other" else None) for c in curves
        }
        if len(stated) > 1 or "unknown" in units:
            warnings.append("Intensity units differ or are unstated.")
        excitation = {c.get("excitation_nm") for c in curves}
        if None in excitation or len(excitation) > 1:
            warnings.append("Excitation differs or is unstated.")
        resolution = {
            (c["resolution"]["value"], c["resolution"]["unit"]) if c.get("resolution") else None
            for c in curves
        }
        if None in resolution or len(resolution) > 1:
            warnings.append("Resolution differs or is unstated.")
    unit = unit_label(curves[0]["y_unit"]) if comparable else "source units"
    scaled = any(f["scale_source"] != "native" for f in factors)
    if scaled:
        title = (yo["title"] or "Relative intensity") + ("" if overlay else " (offset)")
        unit = "relative"
    else:
        title = (yo["title"] or "Intensity") + (f" ({unit})" if overlay else f" ({unit}, offset)")
    axes = {
        "x": axis(xlim, x_label, xunit, True, xo, options["reverse_x"], bool(settings["x_limits"])),
        "y": axis(ylim, title, unit, overlay and comparable, yo),
    }
    rows = line_styles(curves, factors, settings, warnings)
    groups, content, caption = names_and_paths(
        curves, rows, xlim, {**options, "mode": settings["mode"]}, warnings
    )
    labels = "".join(text for group in groups for _, text in group).replace("\n", "")
    # Only an automatic name shown in the key can stand in for the annotation.
    disclosed = options["legend_position"] != "off" and content != "numbers"
    annotation = None
    for c, row in zip(curves, rows, strict=True):
        typed = options["styles"].get(c["id"], {}).get("name")
        named = disclosed and not typed and re.search(r"\bsynthetic\b", row["label"], re.IGNORECASE)
        if c.get("synthetic") and not named:
            annotation = "Synthetic sample"
    font, file = font_file(defaults["font_families"])
    fallback = fallback_fonts(file, labels + axes["x"]["label"] + axes["y"]["label"])
    font_metrics = {}
    for family in [font, *fallback]:
        face = font_manager.get_font(font_manager.findfont(family, fallback_to_default=False))
        font_metrics[family] = {
            "units_per_em": face.units_per_EM,
            "ascender": face.ascender,
            "descender": face.descender,
        }
    width = measure_text(font, fallback, text_pt)
    legend = legend_lines(groups, options["legend_position"], page_width, text_pt, width)
    numbered = len(curves) >= 3 and legend["visible"] and not overlay
    height, margins = fit_page(
        options,
        page_width,
        text_pt,
        width,
        axes,
        legend,
        numbered,
        annotation,
        len(curves),
        overlay,
        defaults["axes_width_pt"],
    )
    if numbered:
        plot_height = height - margins[1] - margins[3]
        centers = []
        for c, f in zip(curves, factors, strict=True):
            ys = [v for x, v in zip(c["x"], c["y"], strict=True) if xlim[0] <= x <= xlim[1]]
            y = float(np.median(ys)) * f["scale"] + f["offset"]
            centers.append((y - ylim[0]) * plot_height / (ylim[1] - ylim[0]))
        centers.sort()
        numbered = (
            centers[0] >= 0
            and centers[-1] <= plot_height
            and all(b - a > text_pt * MM_PER_PT for a, b in zip(centers, centers[1:]))
        )
    legend.update(row_numbers=numbered, content=content)
    statement = (
        "Overlaid spectra." if overlay else "Stacked spectra."
    ) + " Factors and offsets apply only to plotted values."
    return dict(
        order=[c["id"] for c in curves],
        active_id=settings["active_id"],
        rows=rows,
        gap=gap,
        gap_fraction=0.2,
        mode=settings["mode"],
        peak_match=settings["peak_match"],
        options=options,
        warnings=list(dict.fromkeys(warnings)),
        annotation=annotation,
        caption=statement + "\n" + caption,
        axes=axes,
        grid=dict(
            mode=options["grid"],
            line=options["grid_line"],
            color="#CBD5E1",
            width_pt=defaults["axes_width_pt"],
        ),
        legend=legend,
        fit_style=dict(color=INK, width_pt=defaults["trace_width_pt"], line="shortdash"),
        page=dict(
            width_mm=page_width,
            height_mm=height,
            height_mode="explicit" if artwork["height_mm"] is not None else "auto",
            margins_lbrt_mm=margins,
            axes_width_pt=defaults["axes_width_pt"],
            tick_length_pt=2.6,
            text_pt=text_pt,
            font=font,
            font_metrics=font_metrics,
            fallback_fonts=fallback,
            font_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            ink=INK,
            paper="#FFFFFF",
            color_space="RGB",
        ),
    )


def verify_layout(fig):
    """Check actual text and key bounds after drawing at physical size."""
    renderer = fig.canvas.get_renderer()
    boxes = [a.get_tightbbox(renderer) for a in fig.axes]
    boxes.extend(item.get_window_extent(renderer) for item in [*fig.legends, *fig.texts])
    for i, box in enumerate(boxes):
        if (
            box.x0 < -0.1
            or box.y0 < -0.1
            or box.x1 > fig.bbox.x1 + 0.1
            or box.y1 > fig.bbox.y1 + 0.1
        ):
            raise FigureError("A label is clipped. Increase page size or shorten a label.")
        if any(box.overlaps(other) for other in boxes[:i]):
            raise FigureError("The plot and key overlap. Increase page size or shorten a label.")


def draw(display, curves, *, dpi=None, pixels=None):
    """Draw every native vertex. Insert line breaks without replacing a sample."""
    page = display["page"]
    w, h = page["width_mm"], page["height_mm"]
    left, bottom, right, top = page["margins_lbrt_mm"]
    inches = np.nextafter(np.asarray(pixels) / dpi, np.inf) if dpi else (w / 25.4, h / 25.4)
    # Keep the proof sharp on high-density displays without tying the
    # publication raster to the browser or exceeding a 2048 px preview.
    preview_dpi = min(360, math.floor(2048 * 25.4 / max(w, h)))
    fig = Figure(figsize=inches, dpi=dpi or preview_dpi, facecolor=page["paper"])
    FigureCanvasAgg(fig)
    ax = fig.add_axes([left / w, bottom / h, (w - left - right) / w, (h - bottom - top) / h])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set(linewidth=page["axes_width_pt"], color=page["ink"])
    for dim, spec in display["axes"].items():
        getattr(ax, "set_" + dim + "ticks")(
            spec["ticks"], spec["numbers"] if spec["show_numbers"] else []
        )
        limits = spec["limits"]
        getattr(ax, "set_" + dim + "lim")(
            *(limits[::-1] if spec["direction"] == "decreasing" else limits)
        )
        ax.tick_params(
            axis=dim,
            direction="out",
            length=page["tick_length_pt"] if spec["show_ticks"] else 0,
            width=page["axes_width_pt"],
            colors=page["ink"],
            labelsize=page["text_pt"],
            pad=2.5,
        )
        getattr(ax, "set_" + dim + "label")(
            spec["label"], color=page["ink"], fontsize=page["text_pt"], labelpad=3.4
        )
    grid = display["grid"]
    ax.set_axisbelow(True)
    if grid["mode"] != "off":
        ax.grid(
            True,
            axis=grid["mode"],
            which="major",
            linewidth=grid["width_pt"],
            color=grid["color"],
            linestyle=STROKES["dot"] if grid["line"] == "dotted" else "-",
        )
    annotation = display.get("annotation")
    if annotation:
        fig.text(
            0.5,
            1 - 1.5 / h,
            annotation,
            ha="center",
            va="top",
            fontsize=page["text_pt"],
            color=page["ink"],
        )
    artists = {}
    legend = display["legend"]
    for style in reversed(display["rows"]):
        c = curves[style["id"]]
        x = np.asarray(c["x"], dtype=float)
        y = np.asarray(c["y"], dtype=float) * style["scale"] + style["offset"]
        name = style["id"] + "-signal"
        breaks = c["break_before"]
        (artist,) = ax.plot(
            np.insert(x, breaks, np.nan),
            np.insert(y, breaks, np.nan),
            color=style["color"],
            linewidth=style["width_pt"],
            linestyle=STROKES[style["line"]],
            gid=name,
            clip_on=True,
        )
        artists[name] = artist
        if c.get("fit_y") is not None:
            fit = display["fit_style"]
            name = style["id"] + "-fit"
            model = np.asarray(c["fit_y"], dtype=float) * style["scale"] + style["offset"]
            (artist,) = ax.plot(
                np.insert(x, breaks, np.nan),
                np.insert(model, breaks, np.nan),
                color=fit["color"],
                linewidth=fit["width_pt"],
                linestyle=STROKES[fit["line"]],
                gid=name,
                clip_on=True,
            )
            artists[name] = artist
        if legend["row_numbers"]:
            low, high = display["axes"]["x"]["limits"]
            center = np.median(y[(x >= low) & (x <= high)])
            ax.text(
                1.025,
                center,
                str(style["order"]),
                transform=ax.get_yaxis_transform(),
                fontsize=page["text_pt"],
                va="center",
                color=page["ink"],
            )
    origin = legend["bottom_mm"]
    line_heights = legend.get("line_heights_mm") or [legend["line_pitch_mm"]] * len(legend["lines"])
    for line, pitch in reversed(list(zip(legend["lines"], line_heights, strict=True))):
        on_right = legend["position"] == "right"
        fig.legend(
            [artists[item["artist"]] for item in line],
            [item["text"] for item in line],
            loc="lower left" if on_right else "lower center",
            ncol=len(line),
            frameon=False,
            fontsize=page["text_pt"],
            bbox_to_anchor=(legend["left_mm"] / w if on_right else 0.5, origin / h),
            borderpad=0,
            borderaxespad=0,
            handlelength=1.85,
            handletextpad=0.5,
            columnspacing=1.25,
            labelcolor=page["ink"],
        )
        origin += pitch
    fig.canvas.draw()
    verify_layout(fig)
    if all("expected_signal" in c for c in curves.values()):
        verify_vertices(display, curves, fig)
    return fig


MAX_PIXELS = 64_000_000
MAX_OUTPUT_BYTES = 256 * 1024 * 1024


class SizeLimit(FigureError):
    """The requested physical drawing exceeds an output bound."""


def output_sizes(page, outputs):
    """Round physical dimensions once. Vector media have no raster density."""
    specs = []
    for choice in outputs:
        kind, dpi = choice["format"], choice.get("dpi")
        w, h = page["width_mm"], page["height_mm"]
        pixels = None
        if kind in ("png", "tiff"):
            if type(dpi) is not int or not 72 <= dpi <= 1200:
                raise FigureError("Raster density must be an integer from 72 to 1200 dpi")
            pixels = [math.floor(length * dpi / 25.4 + 0.5) for length in (w, h)]
            if math.prod(pixels) > MAX_PIXELS:
                raise SizeLimit(
                    f"{kind.upper()} exceeds 64 megapixels. Reduce the page size or density."
                )
        elif kind not in ("svg", "pdf", "eps") or dpi is not None:
            raise FigureError("Invalid vector format or density")
        specs.append(
            dict(
                filename="figure." + kind,
                format=kind,
                width_mm=w,
                height_mm=h,
                dpi=dpi,
                pixels=pixels,
            )
        )
    if not specs or len({item["format"] for item in specs}) != len(specs):
        raise FigureError("Choose at least one format and select each only once")
    return specs


def style_options(display):
    page = display["page"]
    return {
        "font.family": [page["font"], *page["fallback_fonts"]],
        "text.usetex": False,
        "text.parse_math": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "sherloc-comparison/1",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.use14corefonts": False,
        "ps.useafm": False,
        "path.simplify": False,
        "lines.scale_dashes": False,
        "savefig.bbox": None,
        "savefig.transparent": False,
        "text.hinting": "none",
    }


def rgb_page(fig):
    width, height = fig.canvas.get_width_height()
    # The axes and figure are both opaque white. Retain RGB rather than
    # emitting an unused fourth channel in either raster format.
    return Image.frombuffer(
        "RGBA", (width, height), fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1
    ).convert("RGB")


def raster_bytes(image, kind, dpi):
    buffer = io.BytesIO()
    options = {"compression": "tiff_lzw"} if kind == "tiff" else {}
    image.save(buffer, format=kind.upper(), dpi=(dpi, dpi), **options)
    data = buffer.getvalue()
    with Image.open(io.BytesIO(data)) as check:
        density = check.info.get("dpi", ())
        if (
            check.mode != "RGB"
            or check.size != image.size
            or len(density) != 2
            or any(abs(v - dpi) > 0.013 for v in density)
            or kind == "tiff"
            and (check.tag_v2[259] != 5 or check.tag_v2[296] != 2)
        ):
            raise FigureError(f"{kind.upper()} size or density differs from the requested figure")
    return data


def vector_bytes(fig, kind):
    buffer = io.BytesIO()
    metadata = {"svg": {"Date": None}, "pdf": {"CreationDate": None, "ModDate": None}, "eps": {}}[
        kind
    ]
    fig.savefig(buffer, format=kind, metadata=metadata)
    return buffer.getvalue()


def figure_files(display, curves, specs, *, include_preview=False):
    """One drawing for all vector formats, and the same axes at each raster density."""
    with mpl.rc_context(style_options(display)):
        fig = draw(display, curves)
        try:
            if include_preview:
                with rgb_page(fig) as image:
                    yield "preview.png", raster_bytes(image, "png", int(fig.dpi))
            for spec in specs:
                kind, dpi = spec["format"], spec["dpi"]
                try:
                    if dpi is None:
                        data = vector_bytes(fig, kind)
                    else:
                        raster = draw(display, curves, dpi=dpi, pixels=spec["pixels"])
                        try:
                            with rgb_page(raster) as image:
                                if list(image.size) != spec["pixels"]:
                                    raise FigureError(
                                        "Raster dimensions differ from the requested size"
                                    )
                                data = raster_bytes(image, kind, dpi)
                        finally:
                            raster.clear()
                            del raster
                except (OSError, RuntimeError, ValueError, OverflowError) as exc:
                    raise FigureError(f"{kind.upper()} could not be drawn at this size") from exc
                yield spec["filename"], data
        finally:
            fig.clear()


def render(curves, settings, outputs=None, download=False):
    display = layout(curves, settings)
    specs = output_sizes(display["page"], [{"format": "svg"}] if outputs is None else outputs)
    total = 0
    result = {"display": display, "outputs": specs, "files": {}, "svg": None}
    for filename, data in figure_files(
        display, {c["id"]: c for c in curves}, specs, include_preview=True
    ):
        if filename == "preview.png":
            result["png"] = base64.b64encode(data).decode("ascii")
            continue
        total += len(data)
        if total > MAX_OUTPUT_BYTES:
            raise SizeLimit("Comparison files exceed 256 MiB")
        if filename == "figure.svg" and not download and len(specs) == 1:
            result["svg"] = base64.b64encode(data).decode("ascii")
        if download:
            result["files"][filename] = data
    result["figure_bytes"] = total
    return result


def worker():
    """Return generated bytes over the child pipe. No output path is accepted."""
    try:
        result = render(**json.load(sys.stdin))
    except FigureError as exc:
        json.dump({"error": str(exc), "limit": isinstance(exc, SizeLimit)}, sys.stdout)
        return
    with zipfile.ZipFile(sys.stdout.buffer, "w") as archive:
        for filename, data in result.pop("files").items():
            archive.writestr(filename, data)
        archive.writestr("result.json", json.dumps(result, allow_nan=False))


# The offline reader uses only the published native data contract. It does
# not import the application, resolve sources, or run processing or fitting.
FORMAT = "sherloc-comparison/1"
CSV_FIELDS = (
    "node_id,kind,trace_order,index,channel,x,x_unit,wavelength_nm,raman_shift_cm_1,"
    "y_unit,level,input_y,despiked_y,background_scaled,after_background,baseline,y,"
    "fit_line,fit_y,residual,scale,offset,plot_y,plot_fit_y,schema_version"
).split(",")
# No other digest covers these; the document records one over all of them for each node.
BOUND_COLUMNS = (
    "channel,wavelength_nm,raman_shift_cm_1,despiked_y,background_scaled,after_background,"
    "baseline,fit_line,fit_y,residual"
).split(",")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_digest(value):
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def array_bytes(values):
    return np.asarray(values, dtype="<f8").tobytes()


def check_values(actual, expected, message):
    a, b = np.asarray(actual), np.asarray(expected)
    require(
        a.shape == b.shape
        and np.array_equal(np.isfinite(a), np.isfinite(b))
        and np.allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True),
        message,
    )


def unique_fields(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON field")
    return obj


def check_document(doc):
    require(doc["schema_version"] == FORMAT, "Unsupported comparison version")
    require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", doc["export_id"]), "Invalid export identifier")
    account = doc["account"]
    require(
        account["subject"].strip()
        and account["provider"].strip()
        and account["tier"] in ("team", "public", "offline")
        and type(account["synthetic"]) is bool,
        "Incomplete account",
    )
    software = doc["software"]
    require(
        software["pipeline"]
        and software["renderer"]
        and software["versions"]
        and software["python"],
        "Incomplete software versions",
    )
    times = [doc[key] for key in ("analysis_started_utc", "analysis_completed_utc", "created_utc")]
    require(all(t.endswith("Z") for t in times), "Expected UTC timestamps")
    stamps = list(map(datetime.fromisoformat, times))
    require(stamps == sorted(stamps), "Inconsistent UTC order")
    spec = doc["csv"]
    require(
        spec["filename"] == "spectra.csv"
        and spec["columns"] == CSV_FIELDS
        and spec["delimiter"] == ","
        and spec["newline"] == "CRLF"
        and spec["missing"] == ""
        and spec["atol"] == spec["rtol"] == 1e-12,
        "Unexpected CSV contract",
    )
    require(0 < spec["rows"] <= 5_000_000, "Unexpected sample count")
    nodes = doc["nodes"]
    ids = set()
    for node in nodes:
        key = node["id"]
        require(
            re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", key) and key not in ids,
            "Invalid node identifier",
        )
        require(1 <= node["count"] <= 16_384, "Invalid native length")
        parents = node["parents"]
        require(
            set(parents) <= ids and len(parents) == len(set(parents)), "Invalid or missing parent"
        )
        require(node["source"] and node["selection"] and node["label"], "Incomplete source record")
        require(
            isinstance(node["steps"], list) and isinstance(node["warnings"], list),
            "Missing processing evidence",
        )
        ids.add(key)
    display = doc["display"]
    order = display["order"]
    require(
        0 < len(order) <= 32
        and set(order) <= ids
        and len(order) == len(set(order))
        and display["active_id"] in order,
        "Missing or duplicated displayed node",
    )
    require(
        order == [r["id"] for r in display["rows"]]
        and list(range(1, len(order) + 1)) == [r["order"] for r in display["rows"]],
        "Inconsistent row order",
    )
    require(
        {n["id"] for n in nodes if n["curve_sha256"] is not None} == set(order),
        "Missing curve digest",
    )
    required = set(order)
    for node in reversed(nodes):
        if node["id"] in required:
            required.update(node["parents"])
    require(required == ids, "Unreferenced input node")
    page = display["page"]
    require(
        all(25 <= page[k] <= 360 for k in ("width_mm", "height_mm")) and 5 <= page["text_pt"] <= 18,
        "Invalid physical size",
    )
    require(output_sizes(page, doc["outputs"]) == doc["outputs"], "Unexpected output settings")
    require("synthetic" in doc["notes"] and "caption" in doc["notes"], "Missing notes")
    config = doc["configuration"]
    for kind in ("source_digests", "result_digests"):
        require(set(config[kind]) == set(order), "Missing source or result fingerprint")
    require(set(config["native_digests"]) == set(order), "Missing native fingerprint")
    require(
        config["nodes_sha256"] == canonical_digest(nodes), "Changed graph or processing evidence"
    )
    expected = canonical_digest(
        {
            "actor": account,
            "revision": config["proof_revision"],
            "results": [config["result_digests"][key] for key in order],
            "display": display,
            "renderer": software,
            "outputs": doc["outputs"],
            "preview_sha256": config["preview_sha256"],
        }
    )
    require(expected == config["proof_digest"], "Changed proof settings or results")


def read_node(reader, node, style):
    """Use native ordinal positions, including duplicates and segment boundaries."""
    key, count = node["id"], node["count"]
    records = list(islice(reader, count))
    require(len(records) == count, f"{key}: missing samples")
    for i, row in enumerate(records):
        require(None not in row and None not in row.values(), f"{key}: CSV field count")
        require(row["node_id"] == key and row["index"] == str(i), f"{key}: native order")
        require(row["schema_version"] == FORMAT, "Unexpected CSV version")
        require(row["trace_order"] == (str(style["order"]) if style else ""), f"{key}: row order")
        for name in ("kind", "y_unit", "level"):
            require(row[name] == node[name], f"{key}: {name}")
        require(row["x_unit"] == node["axis"]["unit"], f"{key}: coordinate unit")
        require(not row["channel"] or row["channel"].isdecimal(), f"{key}: detector index")

    def column(name, optional=False):
        result = []
        for row in records:
            token = row[name]
            if token == "" and optional:
                result.append(np.nan)
            else:
                value = float(token)
                require(math.isfinite(value), f"{key}: nonfinite {name}")
                result.append(value)
        return np.array(result, dtype=float)

    def present(name):
        return any(r[name] for r in records)

    bound = hashlib.sha256()
    for name in BOUND_COLUMNS:
        values = column(name, True)
        valid = np.isfinite(values)
        bound.update(valid.astype("u1").tobytes() + array_bytes(values[valid]))
    require(bound.hexdigest() == node["columns_sha256"], f"{key}: column digest")

    x = column("x")
    axis = node["axis"]
    require(axis["unit"] in ("cm-1", "nm"), "Unsupported coordinate")
    check_values(
        x,
        column("wavelength_nm" if axis["unit"] == "nm" else "raman_shift_cm_1"),
        "Primary coordinate",
    )
    check_values([x.min(), x.max()], axis["range"], f"{key}: axis limits")
    require(
        hashlib.sha256(array_bytes(x)).hexdigest() == axis["x_sha256_le_f64"], f"{key}: x digest"
    )
    require(
        axis["repeated_adjacent"] == int((np.diff(x) == 0).sum()), f"{key}: duplicate coordinates"
    )
    gaps = axis["break_before"]
    require(
        gaps == sorted(set(gaps)) and all(type(i) is int and 0 < i < count for i in gaps),
        f"{key}: invalid segment start",
    )
    if node["kind"] == "reference":
        # A reference segment can run down in position. One that turns lacks a break.
        steps = [np.diff(part) for part in np.split(x, gaps)]
        complete = not any((s < 0).any() and (s > 0).any() for s in steps)
    else:
        complete = set(np.flatnonzero(np.diff(x) < 0) + 1) <= set(gaps)
    require(complete, f"{key}: missing axis break")
    source = column("input_y")
    require(
        hashlib.sha256(array_bytes(source)).hexdigest() == node["input_sha256_le_f64"],
        f"{key}: source digest",
    )
    y = column("y")
    basis = column("despiked_y") if present("despiked_y") else source
    if present("background_scaled") or present("after_background"):
        check_values(
            basis - column("background_scaled"), column("after_background"), f"{key}: background"
        )
        basis = column("after_background")
    if present("baseline"):
        check_values(basis - column("baseline"), y, f"{key}: baseline")
    else:
        check_values(basis, y, f"{key}: unscaled signal")
    if node["level"] == "bkg_base":
        require(present("after_background") and present("baseline"), f"{key}: missing correction")
    if node["level"] == "base":
        require(present("baseline"), f"{key}: missing baseline")

    model = column("fit_y", True)
    residual = column("residual", True)
    line = column("fit_line", True)
    fit = node["fit"]
    applied = fit and fit["status"] == "applied"
    if fit:
        require(fit["status"] in ("applied", "refused", "empty", "skipped"), "Invalid fit status")
        require(len(fit["peaks"]) == fit["n_peaks"], f"{key}: reported peak count")
        lo, hi = fit["request"]["fitting"]["wavenumber_range"]
        supported = (x >= lo) & (x <= hi)
        indices = np.flatnonzero(supported)
        expected = [int(indices[0]), int(indices[-1])] if indices.size else None
        require(fit["interval_indices"] == expected, f"{key}: fit bounds")
        if present("fit_line"):
            require(
                fit["request"]["fitting"]["domain"] == "hydration"
                and np.array_equal(np.isfinite(line), supported),
                f"{key}: hydration line",
            )
        if fit["status"] == "refused":
            require(not fit["peaks"] and not present("fit_line"), f"{key}: refused bands")
    else:
        require(not present("fit_line"), f"{key}: unexpected fitted line")
    if applied:
        require(
            np.array_equal(np.isfinite(model), supported)
            and np.array_equal(np.isfinite(residual), supported),
            f"{key}: fitted support",
        )
        check_values(y - residual, model, f"{key}: model from residual")
    else:
        require(not present("fit_y") and not present("residual"), f"{key}: unsupported model")
    if not style:
        require(
            not any(present(name) for name in ("plot_y", "plot_fit_y", "offset", "scale")),
            f"{key}: hidden input is plotted",
        )
        return None
    scale, offset = style["scale"], style["offset"]
    require(math.isfinite(scale) and scale > 0 and math.isfinite(offset), "Invalid transform")
    check_values(column("scale"), np.full(count, scale), f"{key}: display factor")
    check_values(column("offset"), np.full(count, offset), f"{key}: offset")
    signal = column("plot_y")
    fitted = column("plot_fit_y", True)
    check_values(signal, y * scale + offset, f"{key}: plotted signal")
    check_values(fitted, model * scale + offset, f"{key}: plotted model")
    valid = np.isfinite(fitted)
    fingerprint = hashlib.sha256(
        array_bytes(x)
        + array_bytes(signal)
        + valid.astype("u1").tobytes()
        + array_bytes(fitted[valid])
    ).hexdigest()
    require(fingerprint == node["curve_sha256"], f"{key}: curve digest")
    return dict(
        id=key,
        label=node["label"],
        x=x.tolist(),
        x_unit=axis["unit"],
        y=y.tolist(),
        fit_y=model.tolist() if applied else None,
        break_before=gaps,
        expected_signal=signal,
        expected_fit=fitted,
    )


def verify_transforms(display, curves):
    rows = display["rows"]
    order = display["order"]
    rule = display["peak_match"]
    if rule:
        require(
            rule["rule"] == "endpoint-chord/1"
            and rule["participants"] == order
            and rule["anchor_id"] in order,
            "Invalid peak participants",
        )
    requested = {
        "peak_match": rule,
        "mode": display["mode"],
        "manual_scales": {r["id"]: r["scale"] for r in rows if r["scale_source"] == "manual"},
        "manual_offsets": {r["id"]: r["manual_offset"] for r in rows},
        "x_limits": display["axes"]["x"]["limits"],
        "options": {
            "x_axis": {"minimum": None, "maximum": None},
            "y_axis": {"minimum": None, "maximum": None},
        },
    }
    _, _, gap, factors, _ = stack([curves[k] for k in order], requested)
    check_values(gap, display["gap"], "Stack gap")
    for row, actual in zip(rows, factors, strict=True):
        require(actual["scale_source"] == row["scale_source"], "Incorrect scale source")
        for key in ("scale", "offset", "auto_offset", "manual_offset"):
            check_values(actual[key], row[key], row["id"] + ": " + key)
        if rule:
            for key, value in actual["measurement"].items():
                if key in ("left_x", "right_x") and row["measurement"].get(key) is None:
                    continue
                check_values(value, row["measurement"][key], row["id"] + ": " + key)
        else:
            require(row["measurement"] is None, "Unexpected peak measurement")


def read_bundle(folder):
    path = folder / "spectra.csv"
    record = folder / "metadata.json"
    require(
        record.stat().st_size + path.stat().st_size <= MAX_OUTPUT_BYTES,
        "Comparison files exceed 256 MiB",
    )
    document = json.loads(record.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    check_document(document)
    spec = document["csv"]
    with path.open("rb") as data:
        require(hashlib.file_digest(data, "sha256").hexdigest() == spec["sha256"], "CSV checksum")
    display = document["display"]
    styles = {r["id"]: r for r in display["rows"]}
    curves = {}
    with path.open(encoding="utf-8", newline="") as data:
        reader = csv.DictReader(data)
        require(reader.fieldnames == CSV_FIELDS, "CSV header")
        for node in document["nodes"]:
            row = read_node(reader, node, styles.get(node["id"]))
            if row is not None:
                require(
                    hashlib.sha256(array_bytes(row["y"])).hexdigest()
                    == document["configuration"]["signal_digests"][node["id"]],
                    f"{node['id']}: unscaled signal digest",
                )
                curves[node["id"]] = row
        require(next(reader, None) is None and reader.line_num == spec["rows"] + 1, "CSV length")
    verify_transforms(display, curves)
    return document, curves


def verify_vertices(display, curves, fig):
    """Check the actual artist paths, before clipping, against the CSV columns."""
    artists = {line.get_gid(): line for line in fig.axes[0].lines}
    for key in display["order"]:
        c = curves[key]
        for suffix in ("signal", "fit"):
            expected = c["expected_" + suffix]
            if not np.isfinite(expected).any():
                continue
            artist = artists.pop(key + "-" + suffix)
            xy = artist.get_path().vertices
            check_values(
                xy[:, 0], np.insert(c["x"], c["break_before"], np.nan), key + ": plotted abscissa"
            )
            check_values(
                xy[:, 1], np.insert(expected, c["break_before"], np.nan), key + ": plotted ordinate"
            )
    require(not artists, "Unexpected extra plotted curve")


def verify_svg(data, display, curves):
    """Inspect serialized vector paths at printer-point precision after viewport clipping."""
    root = ElementTree.fromstring(data)
    require(root.find(".//{*}image") is None, "Raster layer in the vector figure")
    page = display["page"]
    length = 72 / 25.4
    left, bottom, right, top = np.asarray(page["margins_lbrt_mm"]) * length
    w, h = page["width_mm"] * length, page["height_mm"] * length
    require(
        np.allclose(
            [float(n) for n in root.get("viewBox").split()], [0, 0, w, h], rtol=0, atol=1e-6
        ),
        "SVG page size",
    )
    lo, hi = display["axes"]["x"]["limits"]
    low, high = display["axes"]["y"]["limits"]

    def inside(points):
        # The file holds six decimals. Both sides are judged at that precision.
        px, py = np.round(points, 6).T
        return (
            (px >= left - 1e-6)
            & (px <= w - right + 1e-6)
            & (py >= top - 1e-6)
            & (py <= h - bottom + 1e-6)
        )

    for name, c in curves.items():
        x = np.asarray(c["x"])
        dx = (hi - x if display["axes"]["x"]["direction"] == "decreasing" else x - lo) / (hi - lo)
        for suffix in ("signal", "fit"):
            y = c["expected_" + suffix]
            if not np.isfinite(y).any():
                continue
            ident = name + "-" + suffix
            path = root.find(f".//*[@id='{ident}']/{{*}}path")
            require(path is not None and path.get("clip-path"), f"{ident}: missing SVG clip")
            coordinates = np.asarray(
                re.findall(r"[ML]\s*([-+.eE0-9]+)\s+([-+.eE0-9]+)", path.get("d", "")), dtype=float
            ).reshape((-1, 2))
            actual = coordinates[inside(coordinates)]
            projected = np.column_stack(
                [
                    left + dx * (w - left - right),
                    top + (high - y) / (high - low) * (h - top - bottom),
                ]
            )
            expected = projected[inside(projected)]
            require(
                actual.shape == expected.shape and np.allclose(actual, expected, rtol=0, atol=1e-6),
                f"{ident}: serialized SVG coordinates differ",
            )


def rebuild(folder):
    """Draw a local comparison without using an application installation or a store."""
    doc, curves = read_bundle(folder)
    display = doc["display"]
    page = display["page"]
    for family, checksum in {
        page["font"]: page["font_sha256"],
        **page.get("fallback_fonts", {}),
    }.items():
        path = Path(
            font_manager.findfont(
                font_manager.FontProperties(family=[family]), fallback_to_default=False
            )
        )
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            print(f"Warning: {family} font file differs from the original.", file=sys.stderr)
    files = {}
    total = 0
    for name, data in figure_files(display, curves, doc["outputs"]):
        if name == "figure.svg":
            verify_svg(data, display, curves)
        total += len(data)
        require(total <= MAX_OUTPUT_BYTES, "Figure files exceed 256 MiB")
        files[name] = data
    target = folder / "rebuilt"
    require(not target.is_symlink(), "Use a local output directory")
    target.mkdir(exist_ok=True)
    for name, data in files.items():
        path = target / name
        require(not path.is_symlink(), "Use a local output file")
        path.write_bytes(data)
    quantity = "spectrum" if len(curves) == 1 else "spectra"
    inputs = "node" if len(doc["nodes"]) == 1 else "nodes"
    print(
        f"{len(curves)} {quantity}, {len(doc['nodes'])} {inputs}, {doc['csv']['rows']} samples. "
        "Verified native values and plotted vertices at atol = rtol = 1e-12."
    )
    if "figure.svg" in files:
        print("Verified SVG coordinates within 1e-6 pt.")


def main():
    if sys.argv[1:] == ["--render"]:
        worker()
        return 0
    try:
        require(
            len(sys.argv) <= 2, "Expected one directory containing spectra.csv and metadata.json"
        )
        rebuild(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
    except Exception as exc:
        print(f"FAIL {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
