"""Native coordinates and analytical values are independent of display placement."""

import copy
import csv
import io
import zipfile
from xml.etree import ElementTree

import numpy as np
import pytest
from pydantic import ValidationError

from sherloc_pipeline.models.comparison import Comparison, Display
from sherloc_pipeline.visualization.comparison import common_coverage, layout, measure, stack
from sherloc_pipeline.web.compare_schemas import DisplaySettings
from tests.unit.web.test_compare import (
    EXPORT,
    api as api,
    database as database,
    enforce_reads as enforce_reads,
    check_svg_vertices,
    point_request,
    resolved_export,
    reviewed_download,
)
from tests.unit.web.test_compare_fit import fit_request
from tests.unit.web.test_compare_processing import result


def curve(key, y, *, x=None, gaps=None, fit=None):
    return dict(
        id=key,
        x=x or list(range(700, 700 + len(y))),
        y=y,
        fit_y=fit,
        fit_domain="minerals" if fit else None,
        x_unit="cm-1",
        y_unit="counts",
        label="Synthetic " + key,
        palette_slot=ord(key) - ord("a"),
        keep_own_settings=False,
        baseline_bounds=None,
        break_before=gaps or [],
    )


def settings(**kw):
    return DisplaySettings(active_id="a", **kw).model_dump()


def match(anchor="a", interval=(700, 704)):
    return dict(
        rule="endpoint-chord/1", interval=list(interval), anchor_id=anchor, participants=["a", "b"]
    )


@pytest.mark.parametrize(
    ("first", "second", "gap", "top"),
    [
        ([0, 0], [0, 0], 0.2, 0.2),
        ([-8, -8], [2, 2], 1.6, 11.6),
        ([-5, -1], [-7, -3], 0.8, 2.8),
        ([0, 10], [-20, -14], 2, -12),
    ],
)
def test_automatic_offset_for_flat_equal_and_unequal_spans(first, second, gap, top):
    _, _, actual, rows, warnings = stack([curve("a", first), curve("b", second)], settings())
    assert actual == pytest.approx(gap)
    assert rows[0]["auto_offset"] == pytest.approx(top)
    assert rows[1]["auto_offset"] == 0
    assert not warnings


def test_scaled_model_and_signed_adjustment_precede_coverage_padding():
    curves = [
        curve("a", [999, -5, 1, 2], fit=[None, -10, 4, None]),
        curve("b", [999, -2, 0, 2]),
    ]
    original = copy.deepcopy(curves)
    config = settings(x_limits=[701, 703], manual_scales={"a": 2.0}, manual_offsets={"b": 10})
    limits, bounds, gap, rows, warnings = stack(curves, config)
    assert limits == [701, 703]
    assert gap == pytest.approx(5.6)
    assert rows[1]["offset"] == 10
    assert rows[0]["offset"] == pytest.approx(27.6)
    assert bounds == pytest.approx([6.2, 37])
    assert warnings == [
        "Horizontal range cropped",
        "Stacked spectra overlap or cross in the current range.",
    ]
    _, bounds, _, flat, _ = stack(curves, {**config, "mode": "overlay"})
    assert bounds == pytest.approx([-21.4, 9.4])
    assert [s["offset"] for s in flat] == [0, 0]
    assert [s["auto_offset"] for s in flat] == [27.6, 0]
    assert flat[1]["manual_offset"] == 10
    assert curves == original


def test_no_common_samples_uses_union_and_an_explicit_empty_row_blocks_export():
    curves = [curve("a", [1, 2]), curve("b", [-1, 3], x=[705, 707])]
    limits, _, _, _, warnings = stack(curves, settings())
    assert limits == [700, 707]
    assert warnings == ["No common coverage"]
    with pytest.raises(ValueError, match="no samples"):
        stack(curves, settings(x_limits=[700, 702]))


def test_missing_common_coverage_is_stated_in_any_range_and_between_segments():
    apart = [curve("a", [1, 2, 1]), curve("b", [1, 2, 1], x=[706, 707, 708])]
    for config in (settings(), settings(x_limits=[700.5, 707.5])):
        assert "No common coverage" in stack(apart, config)[-1]
    y, first = [1, 2, 1, 2], [700, 701, 706, 707]
    alternating = [
        curve("a", y, x=first, gaps=[2]),
        curve("b", y, x=[703, 704, 710, 711], gaps=[2]),
    ]
    assert "No common coverage" in stack(alternating, settings())[-1]
    shared = [curve("a", y, x=first, gaps=[2]), curve("b", [1, 2, 1], x=[700, 703, 708])]
    assert "No common coverage" not in stack(shared, settings())[-1]


def test_common_coverage_of_32_rows_with_overlapping_segments():
    y, sweeps = [1, 2, 1, 2], [700, 710, 705, 715]
    rows = [curve(chr(97 + i), y, x=sweeps, gaps=[2]) for i in range(32)]
    assert common_coverage(rows, [700, 715])
    apart = curve("z", y, x=[690, 695, 720, 725], gaps=[2])
    assert not common_coverage([*rows[1:], apart], [690, 725])


def test_endpoint_chord_on_uneven_sampling_keeps_the_zoom_independent_height():
    curves = [
        curve("a", [1, 2, 7, 5], x=[700, 701, 702, 704]),
        curve("b", [3, 3, 5, 3, 3]),
    ]
    original = copy.deepcopy(curves)
    spec = settings(peak_match=match(), manual_offsets={"a": -0.5})
    drawing = layout(curves, spec)
    a, b = drawing["rows"]
    assert a["measurement"] == {
        "left_index": 0,
        "right_index": 3,
        "peak_index": 2,
        "left_x": 700,
        "right_x": 704,
        "peak_x": 702,
        "height": 4,
    }
    assert a["scale"] == 1 and b["scale"] == 2
    assert a["offset"] == pytest.approx(a["auto_offset"] - 0.5)
    assert drawing["axes"]["y"]["label"] == "Relative intensity (offset)"
    cropped = layout(curves, {**spec, "x_limits": [701, 703]})
    assert [s["scale"] for s in cropped["rows"]] == [1, 2]
    assert cropped["gap"] == 1.0 and drawing["gap"] == pytest.approx(1.2)
    assert curves == original
    Display.model_validate(drawing)
    for field, invalid in [
        ("scale", 2),
        ("offset", 0),
        ("scale_source", "native"),
        ("measurement", None),
    ]:
        altered = copy.deepcopy(drawing)
        altered["rows"][0][field] = invalid
        with pytest.raises(ValidationError):
            Display.model_validate(altered)


@pytest.mark.parametrize(
    ("x", "y", "gaps"),
    [
        ([701, 702, 704], [1, 4, 1], []),
        ([700, 701, 703], [1, 4, 1], []),
        ([700, 704], [1, 1], []),
        ([700, 702, 702, 704], [1, 4, 3, 1], []),
        ([700, 703, 702, 704], [1, 4, 3, 1], []),
        ([700, 701, 702, 704], [1, 4, 3, 1], [2]),
        ([699, 701, 702, 704], [1, 2, 4, 1], [1]),
        (None, [1, 1, 1, 1, 1], []),
        (None, [3, 2, 1, 2, 3], []),
        (None, [0, 2, 2, 1, 0], []),
        (None, [0, 2, 0, 2, 0], []),
        (None, [0, 3, 1, 5, 4], []),
        # The greatest height above the chord is not a peak of the signal.
        (None, [0, 5, 6, 4, 5], []),
        (None, [0, 5, 6, 6.5, 7], []),
        (None, [0, 1, float("nan"), 2, 0], []),
    ],
)
def test_ineligible_intervals_preserve_native_input(x, y, gaps):
    c = curve("a", y, x=x, gaps=gaps)
    saved = copy.deepcopy(c)
    with pytest.raises(ValueError, match="one peak"):
        measure(c, [700, 704])
    assert saved == c


@pytest.mark.parametrize("factor", [0, -1, True, "1", float("inf")])
def test_invalid_manual_factor(factor):
    with pytest.raises(ValidationError):
        settings(manual_scales={"a": factor})


def test_finite_scale_must_also_keep_all_offscreen_outputs_finite():
    with pytest.raises(ValueError, match="nonfinite"):
        stack([curve("a", [0, 1, 100])], settings(x_limits=[700, 701], manual_scales={"a": 1e307}))


@pytest.mark.asyncio
async def test_export_remeasures_every_signal_before_scaling_the_supported_fit(api, enforce_reads):
    async with api() as client:
        first = point_request(index=1, row_id="a")
        second = point_request(index=2, row_id="b")
        fitted = fit_request(second, "minerals", await result(client, second))
        body, resolved = await resolved_export(client, [first, fitted])
        before = copy.deepcopy(body["rows"])
        rule = match("a", (930, 1070))
        body["display"].update(peak_match=rule, manual_offsets={"b": -7.5}, x_limits=[880, 1160])
        proof, archive = await reviewed_download(client, body)
        assert body["rows"] == before
        wrong = {**body, "mode": "download", "expected_proof_digest": proof["proof_digest"]}
        wrong["display"] = {**body["display"], "mode": "overlay"}
        assert (await client.post(EXPORT, json=wrong)).status_code == 409
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        doc = Comparison.model_validate_json(z.read("metadata.json"))
        samples = list(csv.DictReader(io.StringIO(z.read("spectra.csv").decode())))
        check_svg_vertices(z.read("figure.svg"), doc, samples)
    assert doc.display.peak_match.model_dump() == rule
    assert doc.display.rows[0].scale == 1
    assert doc.display.rows[1].scale != 1
    assert "Fit cropped" in " ".join(proof["warnings"])
    for row, source in zip(doc.display.rows, resolved, strict=True):
        assert doc.configuration["result_digests"][row.id] == source["result_digest"]
        assert doc.configuration["native_digests"][row.id] == source["native_digest"]
        m = row.measurement
        x, y = map(np.array, (source["x"], source["y"]))
        inside = (x >= 930) & (x <= 1070)
        xx, yy = x[inside], y[inside]
        independent = yy - np.interp(xx, xx[[0, -1]], yy[[0, -1]])
        assert row.scale * independent.max() == pytest.approx(
            doc.display.rows[0].measurement.height
        )
        assert m.peak_x == xx[independent.argmax()]
        assert m.left_x == xx[0] and m.right_x == xx[-1]
        for s in (r for r in samples if r["node_id"] == row.id):
            i = int(s["index"])
            assert float(s["x"]) == x[i] and float(s["y"]) == y[i]
            assert float(s["plot_y"]) == y[i] * row.scale + row.offset
            model = source.get("fit_y", [None] * len(x))[i]
            if model is None:
                assert not s["plot_fit_y"]
            else:
                assert float(s["plot_fit_y"]) == model * row.scale + row.offset
    assert any(s["plot_fit_y"] for s in samples)


@pytest.mark.asyncio
async def test_overlay_draw_order_manual_gain_and_match_request_validation(api, enforce_reads):
    async with api() as client:
        body, _ = await resolved_export(
            client, [point_request(row_id="a"), point_request(index=3, row_id="b")]
        )
        rule = match()
        for invalid in [
            {"manual_offsets": {"c": 4}},
            {"manual_scales": {"c": 2}},
            {"peak_match": rule, "manual_scales": {"b": 1}},
            *[
                {"peak_match": {**rule, **change}}
                for change in [
                    {"participants": ["a"]},
                    {"anchor_id": "c"},
                    {"participants": ["b", "a"]},
                    {"rule": "unknown"},
                    {"interval": [704, 700]},
                    {"heights": [1, 2]},
                    {"interval": [10, 20]},
                ]
            ],
        ]:
            request = {**body, "display": {**body["display"], **invalid}}
            assert (await client.post(EXPORT, json=request)).status_code == 422
        body["display"].update(mode="overlay", manual_scales={"b": 3}, manual_offsets={"b": 23})
        proof, data = await reviewed_download(client, body)
    drawing = proof["display"]
    assert drawing["axes"]["y"]["show_numbers"]
    assert drawing["axes"]["y"]["label"] == "Relative intensity"
    a, b = drawing["rows"]
    assert a["offset"] == b["offset"] == 0
    assert b["manual_offset"] == 23 and b["scale_source"] == "manual"
    assert b["line"] == "longdash" and a["line"] == "solid"
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        elements = [e.get("id") for e in ElementTree.fromstring(z.read("figure.svg")).iter()]
        assert elements.index("a-signal") > elements.index("b-signal")
