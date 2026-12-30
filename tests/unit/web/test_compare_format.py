"""Check the final physical drawing independently of the live chart size."""

import base64
import csv
import io
import zipfile
from xml.etree import ElementTree

import pytest
from pydantic import ValidationError

from sherloc_pipeline.models.comparison import ARTWORK, Comparison, Display, FigureOptions
from sherloc_pipeline.visualization.comparison import (
    COLORS,
    layout,
    relative_luminance,
    render,
    ticks,
)
from tests.unit.web.test_compare import (
    EXPORT,
    api as api,
    database as database,
    enforce_reads as enforce_reads,
    point_request,
    resolved_export,
    reviewed_download,
)
from tests.unit.web.test_compare_display import curve, settings


def sources(count, with_fit=False):
    return [
        {
            **curve(
                chr(97 + i),
                [4, -3, 3, 12, 24.0, 1.1, 2],
                fit=[None, 0, 1, 11, 23, 1, None] if with_fit and i == 0 else None,
            ),
            "label": f"Synthetic rock A · 9000 · p{i}",
            "path": ["norm", "Trimmed mean", "base"],
            "synthetic": True,
        }
        for i in range(count)
    ]


def figure(curves, **options):
    result = render(curves, settings(options=options))
    d = Display.model_validate(result["display"])
    return d, ElementTree.fromstring(base64.b64decode(result["svg"]))


@pytest.mark.parametrize(
    "preset,mm",
    [
        ("one_column", 90),
        ("two_columns", 183),
        ("alternate_one", 57),
        ("alternate_two", 121),
        ("alternate_three", 184),
    ],
)
def test_science_widths_and_ten_rows_retain_full_size_keys_and_model(preset, mm):
    d, svg = figure(sources(10, True), page={"preset": preset})
    assert d.page.width_mm == mm
    assert float(svg.attrib["width"][:-2]) == pytest.approx(mm * 72 / 25.4)
    assert (d.page.text_pt, d.page.axes_width_pt) == (8, 0.5)
    assert d.page.height_mm == pytest.approx(
        126 + max(0, sum(d.legend.line_heights_mm) - 2 * 4.5 * 8 / 7)
    )
    assert d.page.height_mode == "auto" and d.legend.row_numbers
    assert len(d.legend.lines) > 1
    assert len([entry for line in d.legend.lines for entry in line]) == 11
    assert svg.find(".//*[@id='a-fit']/{*}path") is not None
    assert len([s for s in svg.iter() if s.attrib.get("id", "").endswith("-signal")]) == 10
    assert [r.width_pt for r in d.rows] == [0.75] * 10
    assert [r.color for r in d.rows] == list(COLORS) * 2
    assert [r.line for r in d.rows] == ["solid"] * 5 + ["longdash"] * 5


@pytest.mark.parametrize("grid", ["off", "x", "y", "both"])
@pytest.mark.parametrize("legend", ["off", "above", "below", "right"])
def test_grid_and_key_placement_at_final_size(grid, legend):
    d, svg = figure(
        sources(3, True),
        grid=grid,
        grid_line="dotted",
        legend_position=legend,
        legend_content="names_and_path",
        page={"preset": "two_columns"},
    )
    assert d.legend.visible == (legend != "off")
    assert d.legend.row_numbers == d.legend.visible
    if legend == "off":
        assert d.annotation == "Synthetic sample"
        assert not d.legend.lines
    else:
        assert d.legend.position == legend
        assert "→" in d.legend.lines[0][0].text
        if legend == "right":
            assert d.legend.left_mm is not None
        if legend == "above":
            assert d.legend.bottom_mm > 38

    def grid_count(dim):
        group = svg.find(f".//*[@id='matplotlib.axis_{dim}']")
        return sum(
            "#cbd5e1" in p.get("style", "").lower() and "dasharray" in p.get("style", "")
            for p in group.iter()
        )

    assert (grid_count(1) > 0) == (grid in ("x", "both"))
    assert (grid_count(2) > 0) == (grid in ("y", "both"))


def test_manual_labels_are_plain_text_and_order_and_identity_are_independent():
    rows = sources(3)
    rows[2]["label"] = rows[1]["label"]
    options = {
        "styles": {
            "a": {"name": "$A$ <fit> & value", "width_pt": 1.2, "line": "dot", "color": "#990033"}
        }
    }
    for curves in (rows, rows[::-1]):
        d, svg = figure(curves, **options)
        a = next(r for r in d.rows if r.id == "a")
        assert a.label == "$A$ <fit> & value"
        assert a.width_pt == 1.2 and a.color == "#990033" and a.line == "dot"
        assert a.color_mode == a.line_mode == "manual"
        assert len({r.label for r in d.rows}) == 3
        assert any("$A$ <fit> & value" in text for text in svg.itertext())
        assert rows[0]["label"] == "Synthetic rock A · 9000 · p0"
    with pytest.raises(ValueError, match="unique"):
        figure(rows, styles={"a": {"name": rows[1]["label"] + " · 2"}})
    with pytest.raises(ValueError, match="unique"):
        figure(rows, styles={"a": {"name": "same"}, "b": {"name": "same"}})


def test_reverse_raman_and_explicit_ticks_keep_ascending_record_and_native_samples():
    curves = sources(1)
    d, svg = figure(
        curves,
        reverse_x=True,
        x_axis={"minimum": 701, "interval": 1.25, "title": "Shift", "ticks": False},
        y_axis={"minimum": 0, "maximum": 23, "ticks": True, "numbers": False, "title": "Signal"},
    )
    assert d.axes.x.limits == [701, 706]
    assert d.axes.x.direction == "decreasing"
    assert d.axes.x.label == "Shift (cm⁻¹)"
    assert d.axes.x.numbers == ["701.25", "702.50", "703.75", "705.00"]
    assert d.axes.x.show_numbers and not d.axes.x.show_ticks
    assert d.axes.y.label == "Signal (counts, offset)"
    assert d.axes.y.show_ticks and not d.axes.y.show_numbers
    assert d.axes.y.limits == [0, 23]
    assert any("cropped" in w for w in d.warnings)
    path = svg.find(".//*[@id='a-signal']/{*}path")
    values = path.get("d").split()
    assert float(values[1]) > float(values[4])
    assert curves[0]["x"] == list(range(700, 707))
    assert ticks([0.1, 0.3], 0.1) == ([0.1, 0.2, 0.3], ["0.1", "0.2", "0.3"])


def test_narrow_auto_axis_can_increase_step_and_reports_unusable_explicit_steps():
    c = sources(1)
    c[0]["x"] = [700 + i * 0.098 for i in range(7)]
    normal, _ = figure(c)
    narrow, _ = figure(c, page={"preset": "alternate_one"})
    assert narrow.axes.x.step > normal.axes.x.step
    assert len(set(narrow.axes.x.numbers)) == len(narrow.axes.x.ticks)
    with pytest.raises(ValueError, match="Tick labels overlap"):
        figure(c, page={"preset": "alternate_one"}, x_axis={"interval": 0.1})
    with pytest.raises(ValueError, match="Too many ticks"):
        figure(c, x_axis={"interval": 0.0001})


def test_hidden_key_keeps_partial_baseline_in_caption_and_auto_bounds_remain_independent():
    curves = sources(1)
    curves[0]["baseline_bounds"] = [701, 704]
    d, svg = figure(
        curves,
        x_axis={"visible": False, "maximum": 705},
        legend_position="off",
        page={"width_mm": 123, "height_mm": 100, "text_pt": 10},
    )
    assert d.axes.x.limits == [700, 705] and d.axes.x.label == ""
    assert d.page.height_mode == "explicit" and d.page.text_pt == 10
    assert "base 701–704 cm⁻¹" in d.caption
    assert d.annotation in list(svg.itertext())


def test_low_contrast_duplicate_strokes_and_overlapping_models_are_disclosed():
    rows = sources(2, True)
    rows[1]["fit_y"] = rows[0]["fit_y"]
    rows[1]["fit_domain"] = "minerals"
    choice = {"color": "#fefefe", "line": "solid"}
    d = layout(rows, settings(mode="overlay", options={"styles": {"a": choice, "b": choice}}))
    messages = " ".join(d["warnings"])
    assert (
        "Low contrast" in messages
        and "Repeated color" in messages
        and "Overlapping fits" in messages
    )
    assert all(s["scale"] == 1 for s in d["rows"])


def test_palette_contrast_and_identification_without_hue():
    # Relative luminance alone cannot reliably separate the third and fourth
    # strokes. The first and third need distinct cues under tritanopia.
    gray = [relative_luminance(c) for c in COLORS]
    assert [1.05 / (v + 0.05) for v in gray] == pytest.approx(
        [5.19, 3.87, 3.42, 3.06, 21], abs=0.01
    )
    assert abs(gray[2] - gray[3]) < 0.05
    source = sources(5)
    for mode in ("stack", "overlay"):
        d = layout(source, settings(mode=mode))
        assert len({entry["text"] for line in d["legend"]["lines"] for entry in line}) == 5
        for i, j in [(0, 2), (2, 3)]:
            assert d["legend"]["row_numbers"] or d["rows"][i]["line"] != d["rows"][j]["line"]


@pytest.mark.parametrize(
    "options",
    [
        {"page": {"height_mm": 24}},
        {"page": {"width_mm": 361}},
        {"page": {"text_pt": 19}},
        {"page": {"preset": "unknown"}},
        {"x_axis": {"interval": 0}},
        {"y_axis": {"minimum": 5, "maximum": 5}},
        {"y_axis": {"title": "\n"}},
        {"styles": {"a": {"name": " "}}},
        {"styles": {"a": {"color": "red"}}},
        {"styles": {"a": {"width_pt": 0.2}}},
        {"styles": {"a": {"line": "dotted"}}},
        {"styles": {"a": {"width_pt": float("inf")}}},
    ],
)
def test_invalid_format_is_refused_before_drawing(options):
    with pytest.raises(ValidationError):
        settings(options=options)


@pytest.mark.parametrize(
    "options,message",
    [
        ({"styles": {"a": {"name": "漢"}}}, "typefaces"),
        ({"styles": {"a": {"name": "M" * 120}}}, "Legend name"),
        ({"page": {"height_mm": 25}}, "Insufficient space"),
        ({"y_axis": {"title": "Intensity " * 14}}, "Y label"),
        ({"y_axis": {"minimum": 300, "maximum": 400}}, "No samples"),
        ({"x_axis": {"title": "Raman " * 24}}, "X label"),
    ],
)
def test_reject_unprintable_or_clipped_layouts(options, message):
    with pytest.raises(ValueError, match=message):
        figure(sources(5), **options)


@pytest.mark.asyncio
async def test_actual_request_records_choices_auto_results_and_unaltered_inputs(api, enforce_reads):
    async with api() as client:
        body, sources_read = await resolved_export(
            client, [point_request(row_id="a"), point_request(index=1, row_id="b")]
        )
        assert sources_read[0]["defaults"]["figure"] == ARTWORK
        for options in [{"styles": {"z": {"name": "other"}}}, {"page": {"text_pt": 20}}]:
            body["display"]["options"] = options
            assert (await client.post(EXPORT, json=body)).status_code == 422
        body["display"]["options"] = {
            "styles": {
                "b": {"name": "Synthetic B", "width_pt": 1.4, "line": "dashdot", "color": "#3377AA"}
            },
            "reverse_x": True,
            "legend_position": "right",
            "grid": "both",
            "grid_line": "dotted",
            "x_axis": {"minimum": 700, "maximum": 1300, "interval": 100},
            "page": {"preset": "two_columns"},
        }
        proof, data = await reviewed_download(client, body)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        doc = Comparison.model_validate_json(z.read("metadata.json"))
        assert doc.display.model_dump() == proof["display"]
        assert doc.display.options.reverse_x and doc.display.rows[1].label == "Synthetic B"
        assert doc.display.options.page.width_mm is None and doc.display.page.width_mm == 183
        rows = list(csv.DictReader(io.StringIO(z.read("spectra.csv").decode())))
    for key, original in zip(("a", "b"), sources_read, strict=True):
        points = [s for s in rows if s["node_id"] == key]
        assert [float(s["x"]) for s in points] == original["x"]
        assert [float(s["y"]) for s in points] == original["y"]
        assert original["result_digest"] == doc.configuration["result_digests"][key]


@pytest.mark.parametrize(
    "options,annotated",
    [
        ({}, False),
        ({"styles": {"a": {"name": "Photosynthetic pigment"}}}, True),
        ({"styles": {"a": {"name": "Synthetic pigment"}}}, True),
        ({"legend_position": "off"}, True),
        ({"legend_content": "numbers"}, True),
    ],
)
def test_only_automatic_names_in_a_visible_key_disclose_invented_data(options, annotated):
    d, svg = figure(sources(1), **options)
    assert d.annotation == ("Synthetic sample" if annotated else None)
    assert ("Synthetic sample" in list(svg.itertext())) == annotated


def test_an_automatic_name_must_carry_synthetic_as_a_word():
    curves = sources(1)
    curves[0]["label"] = "Photosynthetic pigment"
    d, _ = figure(curves)
    assert d.annotation == "Synthetic sample"


def test_typing_a_name_never_changes_another_row_name():
    curves = sources(2)
    for c in curves:
        c["label"] = "Synthetic rock A"
    for ordered in (curves, curves[::-1]):
        d = layout(ordered, settings(options={"styles": {"a": {"name": "Synthetic vein"}}}))
        names = {r["id"]: r["label"] for r in d["rows"]}
        assert names == {"a": "Synthetic vein", "b": "Synthetic rock A · 2"}
        with pytest.raises(ValueError, match="unique"):
            layout(ordered, settings(options={"styles": {"a": {"name": "Synthetic rock A · 2"}}}))


@pytest.mark.parametrize("rock", ["Synthetic rock A", "Synthetic " + "rock " * 29 + "ABCDE"])
def test_names_stay_unique_when_a_repeated_row_goes_or_comes(rock):
    curves = sources(3)
    for c in curves[:2]:
        c["label"] = rock
    config = settings(options={"styles": {"c": {"name": rock}}})
    for rows in (curves, [curves[0], curves[2]]):
        names = {r["id"]: r["label"] for r in layout(rows, config)["rows"]}
        assert names["a"] == rock + " · 1" and names["c"] == rock
    # Once the typed name is given up, the page sends the name the other row keeps.
    config["options"]["styles"] = {"a": {"name": names["a"]}, "c": {"name": "Synthetic rock C"}}
    FigureOptions.model_validate({"styles": config["options"]["styles"]})
    kept = {r["id"]: r["label"] for r in layout([curves[0], curves[2]], config)["rows"]}
    assert kept == {"a": names["a"], "c": "Synthetic rock C"}


DENSE = {
    "x": {"minimum": 700, "maximum": 706, "interval": 0.012},
    "y": {"minimum": -5, "maximum": 30, "interval": 0.07},
}


@pytest.mark.parametrize("dim", ["x", "y"])
@pytest.mark.parametrize("marks,grid", [(True, False), (False, True), (False, False)])
def test_marks_and_grid_lines_without_numbers_must_stay_apart(dim, marks, grid):
    options = {
        "x_axis": {"numbers": False, "ticks": False},
        "y_axis": {"numbers": False, "ticks": False},
        "grid": dim if grid else "off",
        "page": {"preset": "alternate_one"},
    }
    options[dim + "_axis"].update(DENSE[dim], ticks=marks)
    if not marks and not grid:
        figure(sources(1), **options)
        return
    with pytest.raises(ValueError, match="Tick marks overlap. Increase the interval or page size."):
        figure(sources(1), **options)


def test_an_automatic_interval_grows_until_unnumbered_marks_are_apart():
    request = settings(options={"x_axis": {"numbers": False}, "page": {"preset": "alternate_one"}})
    normal = layout(sources(1), request)["axes"]["x"]
    request["artwork"]["axes_width_pt"] = 12
    wide = layout(sources(1), request)["axes"]["x"]
    assert wide["step"] > normal["step"]


@pytest.mark.parametrize(
    "options,x_limits",
    [
        ({"x_axis": {"minimum": 701}}, None),
        ({"x_axis": {"maximum": 705}}, None),
        ({"x_axis": {"minimum": 701, "maximum": 705}, "reverse_x": True}, None),
        ({}, [701, 705]),
    ],
)
def test_hand_chosen_horizontal_limits_that_drop_samples_are_reported_once(options, x_limits):
    d = layout(sources(2), settings(options=options, x_limits=x_limits))
    assert d["warnings"].count("Horizontal range cropped") == 1


def test_automatic_window_and_complete_hand_limits_are_not_a_horizontal_crop():
    curves = sources(1)
    curves[0]["x"] = [600, 701, 702, 703, 704, 705, 706]
    for request in (settings(), settings(x_limits=[640, 706])):
        d = layout(curves, request)
        assert d["axes"]["x"]["limits"][0] == 640
        assert "Horizontal range cropped" not in d["warnings"]
