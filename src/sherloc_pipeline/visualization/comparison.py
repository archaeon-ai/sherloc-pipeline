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
    power = 10 ** math.floor(math.log10(raw))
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


def stack(curves, x_limits):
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
    spans = []
    for c in curves:
        x = np.asarray(c["x"])
        visible = (x >= limits[0]) & (x <= limits[1])
        values = np.asarray(c["y"])[visible]
        if c.get("fit_y") is not None:
            model = np.asarray(c["fit_y"], dtype=float)
            values = np.concatenate([values, model[visible & np.isfinite(model)]])
        spans.append((float(values.min()), float(values.max())))
    gap = 0.2 * (max(b - a for a, b in spans) or max(abs(a) for a, b in spans) or 1)
    offsets = [0.0] * len(curves)
    for i in range(len(curves) - 2, -1, -1):
        offsets[i] = offsets[i + 1] + spans[i + 1][1] - spans[i][0] + gap
    lo, hi = spans[-1][0], spans[0][1] + offsets[0]
    pad = 0.05 * (hi - lo or 1)
    return limits, [lo - pad, hi + pad], gap, offsets


def layout(curves, active_id, x_limits):
    font, file = font_file()
    fallback = fallback_fonts(file, "cm⁻¹" + "".join(c["label"] for c in curves))
    width = SCIENCE_WIDTHS_MM["one_column"]
    xlim, ylim, gap, offsets = stack(curves, x_limits)
    xunit = curves[0]["x_unit"]
    xaxis = axis(xlim, "Wavelength (nm)" if xunit == "nm" else "Raman shift (cm⁻¹)", xunit, True)
    if x_limits:
        xaxis["mode"] = "explicit"
    rows = []
    lines = [[]]
    used = 0.0
    text_path = TextToPath()
    prop = font_manager.FontProperties(fname=str(file), size=TEXT_PT)
    numbered = len(curves) >= 3
    n_fits = sum(c.get("fit_y") is not None for c in curves)
    key_depth = 1
    for i, (curve, offset) in enumerate(zip(curves, offsets, strict=True)):
        label = curve["label"]
        bounds = curve["baseline_bounds"]
        slot = curve["palette_slot"]
        rows.append(
            dict(
                id=curve["id"],
                order=i + 1,
                label=label,
                color=COLORS[slot % len(COLORS)],
                color_mode="auto",
                line=PATTERNS[(slot // len(COLORS)) % len(PATTERNS)],
                line_mode="auto",
                palette_slot=slot,
                width_pt=TRACE_PT,
                scale=1.0,
                scale_source="native",
                auto_offset=offset,
                manual_offset=0.0,
                offset=offset,
                measurement=None,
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
    height = 76 + 10 * max(0, len(curves) - 5) + normal_pitch * max(0, key_depth * len(lines) - 2)
    if height > 360:
        raise ValueError("Stack exceeds 360 mm. Select fewer rows.")
    units = {c["y_unit"] for c in curves}
    unit = "counts" if units == {"counts"} else "source units"
    return dict(
        order=[c["id"] for c in curves],
        active_id=active_id,
        rows=rows,
        gap=gap,
        gap_fraction=0.2,
        mode="stack",
        peak_match=None,
        axes={
            "x": xaxis,
            "y": axis(ylim, f"Intensity ({unit}, offset)", unit, False),
        },
        grid=dict(mode="off", line="solid", color="#CBD5E1", width_pt=AXIS_PT),
        legend=dict(
            visible=True,
            position="below",
            content="names",
            lines=lines,
            row_numbers=numbered,
            bottom_mm=2,
            line_pitch_mm=pitch,
        ),
        fit_style=dict(color=INK, width_pt=TRACE_PT, line="shortdash"),
        page=dict(
            width_mm=width,
            height_mm=height,
            height_mode="auto",
            margins_lbrt_mm=[8, 13 + pitch * len(lines), 7 if numbered else 4, 3],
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


def render(curves, active_id, x_limits=None):
    display = layout(curves, active_id, x_limits)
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
