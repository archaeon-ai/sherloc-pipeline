"""Render comparison figures on a fixed physical page, independent of the web UI."""

import base64
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.textpath import TextToPath

SCIENCE_WIDTHS_MM = {"one_column": 90, "two_columns": 183}
SCIENCE_ALTERNATE_MM = (57, 121, 184)
FONTS = ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
TEXT_PT, AXIS_PT, TRACE_PT = 8, 0.5, 0.75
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


def font_file():
    for face in FONTS:
        try:
            file = font_manager.findfont(face, fallback_to_default=False)
        except ValueError:
            continue
        return face, Path(file)
    raise ValueError("No supported figure typeface is available")


def fallback_fonts(file, text):
    missing = {ord(c) for c in text} - font_manager.get_font(file).get_charmap().keys()
    if not missing:
        return {}
    fallback = Path(font_manager.findfont("DejaVu Sans", fallback_to_default=False))
    if missing - font_manager.get_font(fallback).get_charmap().keys():
        raise ValueError("The figure typefaces cannot display every character in the labels")
    return {"DejaVu Sans": hashlib.sha256(fallback.read_bytes()).hexdigest()}


def axis(limits, label, unit, show):
    raw = (limits[1] - limits[0]) / 6
    if not math.isfinite(raw) or raw <= 0:
        raise ValueError("Choose finite, distinct axis limits")
    power = 10 ** math.floor(math.log10(raw))
    if not power or not math.isfinite(limits[0] / power):
        raise ValueError("Choose finite, distinct axis limits")
    step = next(n * power for n in (1, 2, 5, 10) if n * power >= raw)
    ticks = [k * step for k in range(math.ceil(limits[0] / step), math.floor(limits[1] / step) + 1)]
    precision = max(0, -math.floor(math.log10(step)))
    return dict(
        limits=limits,
        mode="auto",
        direction="increasing",
        label=label,
        unit=unit,
        show_ticks=show,
        show_numbers=show,
        ticks=ticks,
        numbers=[f"{v:.{precision}f}" for v in ticks],
        step=step,
    )


def measure(curve, interval):
    """Measure the unique interior maximum above the two native endpoints."""
    x, y = curve["x"], curve["y"]
    lo, hi = interval
    failure = ValueError(f"{curve['label']}: Choose one peak inside the interval.")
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
            raise ValueError("Display scale must be positive and finite")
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
    limits = x_limits or [
        max(window[0], *(min(c["x"]) for c in curves)),
        min(window[1], *(max(c["x"]) for c in curves)),
    ]
    if limits[0] >= limits[1] or any(
        not any(limits[0] <= x <= limits[1] for x in c["x"]) for c in curves
    ):
        if x_limits:
            raise ValueError("A spectrum has no samples in the current range. Reset axes.")
        limits = [min(min(c["x"]) for c in curves), max(max(c["x"]) for c in curves)]
    if limits[0] >= limits[1]:
        raise ValueError("An axis needs at least two distinct coordinates")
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
            raise ValueError("Display scale produces a nonfinite intensity")
        values = scaled[visible]
        spans.append((float(values.min()), float(values.max())))
        totals.append((float(scaled.min()), float(scaled.max())))
    gap = 0.2 * (max(b - a for a, b in spans) or max(abs(a) for a, b in spans) or 1)
    automatic = [0.0] * len(curves)
    for i in range(len(curves) - 2, -1, -1):
        automatic[i] = automatic[i + 1] + spans[i + 1][1] - spans[i][0] + gap
    bounds = []
    for i, factor in enumerate(factors):
        adjusted = automatic[i] + factor["manual_offset"]
        if not all(math.isfinite(v + adjusted) for v in totals[i]):
            raise ValueError("Offset produces a nonfinite intensity")
        applied = 0.0 if overlay else adjusted
        factor.update(auto_offset=automatic[i], offset=applied)
        bounds.append((spans[i][0] + applied, spans[i][1] + applied))
    lo, hi = min(a for a, _ in bounds), max(b for _, b in bounds)
    if not overlay and any(a <= d for (a, _), (_, d) in zip(bounds, bounds[1:])):
        warnings.append("Stacked spectra overlap or cross in the current range.")
    pad = 0.05 * (hi - lo or 1)
    return limits, [lo - pad, hi + pad], gap, factors, warnings


def layout(curves, settings):
    overlay = settings["mode"] == "overlay"
    font, file = font_file()
    fallback = fallback_fonts(file, "cm⁻¹" + "".join(c["label"] for c in curves))
    width = SCIENCE_WIDTHS_MM["one_column"]
    xlim, ylim, gap, factors, warnings = stack(curves, settings)
    xunit = curves[0]["x_unit"]
    xaxis = axis(xlim, "Wavelength (nm)" if xunit == "nm" else "Raman shift (cm⁻¹)", xunit, True)
    if settings["x_limits"]:
        xaxis["mode"] = "explicit"
    rows = []
    lines = [[]]
    used = 0.0
    text_path = TextToPath()
    prop = font_manager.FontProperties(fname=str(file), size=TEXT_PT)
    numbered = len(curves) >= 3
    n_fits = sum(c.get("fit_y") is not None for c in curves)
    key_depth = 1
    for i, (curve, factor) in enumerate(zip(curves, factors, strict=True)):
        label = curve["label"]
        bounds = curve["baseline_bounds"]
        slot = curve["palette_slot"]
        block, position = divmod(slot, len(COLORS))
        pattern = (block + position if overlay else block) % len(PATTERNS)
        rows.append(
            dict(
                id=curve["id"],
                order=i + 1,
                label=label,
                color=COLORS[slot % len(COLORS)],
                color_mode="auto",
                line=PATTERNS[pattern],
                line_mode="auto",
                palette_slot=slot,
                width_pt=TRACE_PT,
                **factor,
                keep_own_settings=curve["keep_own_settings"],
            )
        )
        text = f"{i + 1}  {label}" if numbered else label
        if bounds and (xlim[0] < bounds[0] or xlim[1] > bounds[1]):
            text += f"\nbase {bounds[0]:g}–{bounds[1]:g} cm⁻¹"
            key_depth = 2
        entries = [("-signal", text)]
        if curve.get("fit_y") is not None:
            prefix = f"{i + 1}  " if n_fits > 1 else ""
            entries.append(("-fit", prefix + curve["fit_domain"].capitalize() + " fit"))
        for suffix, entry in entries:
            length = (
                max(
                    text_path.get_text_width_height_descent(part, prop, False)[0]
                    for part in entry.splitlines()
                )
                + 2.35 * TEXT_PT
            ) * MM_PER_PT
            spacing = 1.25 * TEXT_PT * MM_PER_PT if used else 0
            if length > width - 5:
                raise ValueError("Legend name exceeds the page width")
            if used + length + spacing > width - 5:
                lines.append([])
                used = spacing = 0
            lines[-1].append({"artist": curve["id"] + suffix, "text": entry})
            used += length + spacing
    normal_pitch = 4.5 * TEXT_PT / 7
    pitch = normal_pitch * key_depth
    height = (
        76
        + (0 if overlay else 10 * max(0, len(curves) - 5))
        + normal_pitch * max(0, key_depth * len(lines) - 2)
    )
    if height > 360:
        raise ValueError("Stack exceeds 360 mm. Select fewer rows.")
    units = {c["y_unit"] for c in curves}
    comparable = len(units) == 1 and not units.intersection({"other", "unknown"})
    unit = curves[0]["y_unit"] if comparable else "source units"
    scaled = any(f["scale_source"] != "native" for f in factors)
    if scaled:
        title = "Relative intensity" if overlay else "Relative intensity (offset)"
        unit = "relative"
    else:
        title = f"Intensity ({unit})" if overlay else f"Intensity ({unit}, offset)"
    yaxis = axis(ylim, title, unit, overlay and comparable)
    numbered_rows = numbered and not overlay
    plot_height = height - 16 - pitch * len(lines)
    if numbered_rows:
        centers = []
        for c, f in zip(curves, factors, strict=True):
            ys = [v for x, v in zip(c["x"], c["y"], strict=True) if xlim[0] <= x <= xlim[1]]
            centers.append(float(np.median(ys)) * f["scale"] + f["offset"])
        centers.sort()
        numbered_rows = all(
            (b - a) * plot_height / (ylim[1] - ylim[0]) > TEXT_PT * MM_PER_PT
            for a, b in zip(centers, centers[1:])
        )
    left_margin = 8
    if yaxis["show_numbers"]:
        left_margin += 2 + MM_PER_PT * max(
            (text_path.get_text_width_height_descent(s, prop, False)[0] for s in yaxis["numbers"]),
            default=0,
        )
        if left_margin > width - 25:
            raise ValueError("Axis numbers exceed the page width")
    return dict(
        order=[c["id"] for c in curves],
        active_id=settings["active_id"],
        rows=rows,
        gap=gap,
        gap_fraction=0.2,
        mode=settings["mode"],
        peak_match=settings["peak_match"],
        warnings=warnings,
        axes={
            "x": xaxis,
            "y": yaxis,
        },
        grid=dict(mode="off", line="solid", color="#CBD5E1", width_pt=AXIS_PT),
        legend=dict(
            visible=True,
            position="below",
            content="names",
            lines=lines,
            row_numbers=numbered_rows,
            bottom_mm=2,
            line_pitch_mm=pitch,
        ),
        fit_style=dict(color=INK, width_pt=TRACE_PT, line="shortdash"),
        page=dict(
            width_mm=width,
            height_mm=height,
            height_mode="auto",
            margins_lbrt_mm=[left_margin, 13 + pitch * len(lines), 7 if numbered_rows else 4, 3],
            axes_width_pt=AXIS_PT,
            tick_length_pt=2.6,
            text_pt=TEXT_PT,
            font=font,
            fallback_fonts=fallback,
            font_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            ink=INK,
            paper="#FFFFFF",
            color_space="RGB",
        ),
    )


def draw(display, curves):
    """Draw every native vertex. Insert line breaks without replacing a sample."""
    page = display["page"]
    w, h = page["width_mm"], page["height_mm"]
    left, bottom, right, top = page["margins_lbrt_mm"]
    fig = Figure(figsize=(w / 25.4, h / 25.4), dpi=144, facecolor=page["paper"])
    FigureCanvasAgg(fig)
    ax = fig.add_axes([left / w, bottom / h, (w - left - right) / w, (h - bottom - top) / h])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set(linewidth=page["axes_width_pt"], color=page["ink"])
    for dim, spec in display["axes"].items():
        getattr(ax, "set_" + dim + "ticks")(
            spec["ticks"], spec["numbers"] if spec["show_numbers"] else []
        )
        getattr(ax, "set_" + dim + "lim")(*spec["limits"])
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
    for line in reversed(legend["lines"]):
        fig.legend(
            [artists[item["artist"]] for item in line],
            [item["text"] for item in line],
            loc="lower center",
            ncol=len(line),
            frameon=False,
            fontsize=page["text_pt"],
            bbox_to_anchor=(0.5, origin / h),
            borderpad=0,
            borderaxespad=0,
            handlelength=1.85,
            handletextpad=0.5,
            columnspacing=1.25,
            labelcolor=page["ink"],
        )
        origin += legend["line_pitch_mm"]
    fig.canvas.draw()
    return fig


def render(curves, settings):
    display = layout(curves, settings)
    with mpl.rc_context(
        {
            "font.family": [display["page"]["font"], *display["page"]["fallback_fonts"]],
            "text.usetex": False,
            "text.parse_math": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "sherloc-comparison/1",
            "path.simplify": False,
            "lines.scale_dashes": False,
            "savefig.bbox": None,
            "text.hinting": "none",
        }
    ):
        fig = draw(display, {c["id"]: c for c in curves})
        buffer = io.BytesIO()
        fig.savefig(buffer, format="svg", metadata={"Date": None})
    return {"display": display, "svg": base64.b64encode(buffer.getvalue()).decode("ascii")}


if __name__ == "__main__":
    try:
        result = render(**json.load(sys.stdin))
    except ValueError as exc:
        result = {"error": str(exc)}
    json.dump(result, sys.stdout, allow_nan=False)
