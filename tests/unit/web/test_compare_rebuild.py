"""Verify drawing a comparison from its two data files in isolation."""

import copy
import dataclasses
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from sherloc_pipeline.database.connection import get_session_factory
from sherloc_pipeline.database.models import ScanORM, SpectrumORM
from sherloc_pipeline.models.comparison import CSV_FIELDS, FORMAT, Account, NativeAxis, Node
from sherloc_pipeline.services import comparison_export as export
from sherloc_pipeline.services.comparison import ResolvedRow, array_sha256
from sherloc_pipeline.visualization import comparison as drawing
from sherloc_pipeline.web.compare_schemas import DisplaySettings
from sherloc_pipeline.web.routes import compare
from tests.unit.web.synthetic_scans import synthetic_id
from tests.unit.web.test_compare import (
    api as api,
    database as database,
    enforce_reads as enforce_reads,
    point_request,
    resolved_export,
    reviewed_download,
)
from tests.unit.web.test_compare_fit import fit_request, store_axis
from tests.unit.web.test_compare_groups import group_request
from tests.unit.web.test_compare_processing import (
    background as background,
    corrected_request,
    result,
)
from tests.unit.web.test_compare_publication import ALL_FORMATS, check_files


class SyntheticMeasurement(ResolvedRow):
    """Approved numerical fixture for the renderer only, outside the scan resolver."""

    @property
    def native_digest(self):
        return self.source_digest


def synthetic_reference():
    x = [
        650.0,
        700.0,
        720.0,
        800.0,
        900.0,
        920.0,
        940.0,
        940.0,
        955.0,
        1000.0,
        1050.0,
        1060.0,
        1125.0,
        1200.0,
        1200.0,
        1250.0,
        1590.0,
    ]
    y = [
        0.0,
        0.1,
        0.25,
        0.16,
        0.1,
        0.15,
        0.12,
        0.14,
        0.13,
        0.95,
        0.14,
        0.13,
        0.2,
        0.11,
        0.19,
        0.23,
        0.11,
    ]
    axis = NativeAxis(
        quantity="raman_shift",
        unit="cm-1",
        x_sha256_le_f64=array_sha256(x),
        source="synthetic",
        range=[min(x), max(x)],
        median_spacing=float(np.median(np.diff(x))),
        repeated_adjacent=2,
        break_before=[5],
        reported_resolution=None,
        calibration_version=None,
        region=None,
    )
    node = Node(
        id="synthetic_reference",
        kind="reference",
        label="Synthetic reference",
        parents=[],
        count=len(x),
        source={
            "synthetic": True,
            "export_allowed": True,
            "identity": {"release_id": "synthetic", "trace_revision_id": "measurement"},
        },
        selection={"mode": "reference", "recipe": {"level": "supplied"}},
        axis=axis,
        y_unit="au",
        level="supplied",
        steps=[],
        fit=None,
        warnings=[],
        curve_sha256=None,
        input_sha256_le_f64=array_sha256(y),
        columns_sha256=None,
    )
    return SyntheticMeasurement(
        node=node,
        x=x,
        y=y,
        channel_indices=[],
        wavelength=[],
        wavenumber=x,
        path=["As supplied"],
        source_digest=array_sha256(x + y),
    )


def store_group(database):
    shift = 950 + (np.arange(681) - 70) * 4.9999
    with get_session_factory(database).begin() as db:
        for sol in (9000, 9001, 9002):
            scan = db.get(ScanORM, synthetic_id(sol))
            scan.n_channels = len(shift)
            for point in scan.scan_points:
                signal = (
                    0.31
                    + np.exp(-4 * np.log(2) * ((shift - 1015) / 38) ** 2)
                    + 0.012 * np.sin(shift / 4 + point.point_index)
                )
                sp = db.get(SpectrumORM, synthetic_id(sol, point.point_index, "R1"))
                store_axis(sp, shift, scan.shots_per_point * signal)


def export_reference(folder, *formats, row=None, **settings):
    """Write the two data files of one invented measurement, without a server."""
    actor = Account(provider="dev", subject="synthetic-author", tier="team", synthetic=True)
    rows = [row or synthetic_reference()]
    display = DisplaySettings(active_id=rows[0].node.id, **settings).model_dump()
    outputs = [{"format": f, "dpi": 150} if f == "png" else {"format": f} for f in formats]
    proof = export.render(rows, 1, actor, display, outputs, True)
    archive = export.bundle(rows, proof, actor, export.utc_now(), export.utc_now())
    folder.mkdir(exist_ok=True)
    with archive, zipfile.ZipFile(archive) as z:
        for name in ("metadata.json", "spectra.csv"):
            (folder / name).write_bytes(z.read(name))
    return folder


def run_local(folder):
    return subprocess.run(
        [sys.executable, "-I", "comparison.py"],
        cwd=folder,
        timeout=60,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )


@pytest.mark.asyncio
async def test_rebuild_fitted_group_and_synthetic_measurement_from_only_two_data_files(
    api,
    database,
    request,
    monkeypatch,
    background,
    tmp_path,
):
    assert drawing.CSV_FIELDS == CSV_FIELDS and drawing.FORMAT == FORMAT
    store_group(database)
    request.getfixturevalue("enforce_reads")
    original = compare.resolve_row
    resolved = []

    def capture(*args):
        resolved.append(original(*args))
        return resolved[-1]

    monkeypatch.setattr(compare, "resolve_row", capture)
    async with api() as client:
        body = corrected_request(group_request(method="trim_mean"), "as")
        signal = await result(client, body)
        fitted = await result(client, fit_request(body, "minerals", signal))
    assert len(resolved) == 2
    rows = [resolved[1], synthetic_reference()]
    actor = Account(provider="dev", subject="synthetic-author", tier="team", synthetic=True)
    settings = DisplaySettings(
        active_id="groupA",
        x_limits=[700, 1250],
        peak_match={
            "rule": "endpoint-chord/1",
            "interval": [945, 1055],
            "anchor_id": "groupA",
            "participants": ["groupA", "synthetic_reference"],
        },
    ).model_dump()
    started = export.utc_now()
    proof = export.render(rows, 4, actor, settings, ALL_FORMATS, True)
    archive = export.bundle(rows, proof, actor, started, export.utc_now())
    folder = tmp_path / "offline"
    folder.mkdir()
    with archive, zipfile.ZipFile(archive) as z:
        doc = check_files(z)
        assert len(doc.nodes) == 35 and len(doc.nodes[-2].parents) == 33
        assert doc.nodes[-1].kind == "reference" and doc.nodes[-1].axis.repeated_adjacent == 2
        assert doc.nodes[-2].fit.interval_indices == [20, 120]
        assert doc.display.rows[0].scale == 1 and doc.display.rows[1].scale > 1
        for name in ("metadata.json", "spectra.csv"):
            (folder / name).write_bytes(z.read(name))
        original_svg = z.read("figure.svg")
        original_png = z.read("figure.png")
    shutil.copy(export.RENDERER, folder / "comparison.py")
    assert sorted(p.name for p in folder.iterdir()) == [
        "comparison.py",
        "metadata.json",
        "spectra.csv",
    ]
    replay = run_local(folder)
    assert replay.returncode == 0 and "PASS" in replay.stdout, replay.stdout
    figures = folder / "rebuilt"
    assert {p.name for p in figures.iterdir()} == {o.filename for o in doc.outputs}
    assert original_svg == (figures / "figure.svg").read_bytes()
    assert original_png == (figures / "figure.png").read_bytes()
    with (folder / "spectra.csv").open(newline="") as f:
        records = [r for r in csv.DictReader(f) if r["node_id"] == "groupA"]
    assert len(records) == 681 and sum(bool(r["fit_y"]) for r in records) == 101
    for i, sample in enumerate(records):
        assert (float(sample["fit_y"]) if sample["fit_y"] else None) == fitted["fit_y"][i]
    changed = copy.deepcopy(doc.model_dump())
    changed["display"]["order"].reverse()
    (folder / "metadata.json").write_text(json.dumps(changed))
    fail = run_local(folder)
    assert fail.returncode != 0 and "FAIL" in fail.stdout


@pytest.mark.asyncio
async def test_independent_columns_and_graph_detect_changed_values_and_metadata(
    api,
    enforce_reads,
    tmp_path,
):
    async with api() as client:
        first = point_request()
        first = fit_request(first, "minerals", await result(client, first))
        payload, _ = await resolved_export(client, [first, point_request(index=3, row_id="r2")])
        _, data = await reviewed_download(client, payload)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        doc = json.loads(z.read("metadata.json"))
        source = z.read("spectra.csv")
    samples = list(csv.DictReader(io.StringIO(source.decode("utf-8"))))
    record = next(r for r in samples if r["fit_y"])
    csv_path = tmp_path / "spectra.csv"
    json_path = tmp_path / "metadata.json"
    csv_path.write_bytes(source)
    json_path.write_text(json.dumps(doc))
    drawing.read_bundle(tmp_path)
    for column in (
        "x",
        "y",
        "input_y",
        "fit_y",
        "residual",
        "scale",
        "offset",
        "plot_y",
        "plot_fit_y",
    ):
        original = record[column]
        record[column] = str(float(original) + 1)
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(samples)
        changed = copy.deepcopy(doc)
        raw = stream.getvalue().encode()
        # A recomputed file checksum must not mask a changed ordinate.
        changed["csv"]["sha256"] = hashlib.sha256(raw).hexdigest()
        csv_path.write_bytes(raw)
        json_path.write_text(json.dumps(changed))
        with pytest.raises(ValueError):
            drawing.read_bundle(tmp_path)
        record[column] = original
    csv_path.write_bytes(source)
    edits = [
        lambda m: m.pop("account"),
        lambda m: m["csv"].pop("columns"),
        lambda m: m.update(schema_version="unsupported"),
        lambda m: m["display"]["rows"][0].update(offset=17),
        lambda m: m["display"]["rows"].reverse(),
        lambda m: m["display"].update(active_id="absent"),
        lambda m: m["nodes"][0].update(id="renamed"),
        lambda m: m["nodes"][0].update(parents=["r2"]),
        lambda m: m["nodes"][0]["selection"].clear(),
        lambda m: m["outputs"][0].update(filename="unknown.svg"),
        lambda m: m["nodes"][0]["fit"].update(interval_indices=[0, 1]),
        lambda m: m["display"]["axes"]["x"].update(direction="decreasing"),
        lambda m: m["account"].update(subject="changed"),
    ]
    for edit in edits:
        changed = copy.deepcopy(doc)
        edit(changed)
        json_path.write_text(json.dumps(changed))
        with pytest.raises((ValueError, KeyError)):
            drawing.read_bundle(tmp_path)


@pytest.mark.parametrize(
    "removed",
    [("preview_sha256",), ("font_metrics",), ("preview_sha256", "font_metrics")],
)
def test_proof_and_graph_digests_are_checked_without_the_optional_looking_fields(
    tmp_path, removed
):
    folder = export_reference(tmp_path, "png", "svg")
    drawing.read_bundle(folder)
    doc = json.loads((folder / "metadata.json").read_text())
    if "preview_sha256" in removed:
        del doc["configuration"]["preview_sha256"]
    if "font_metrics" in removed:
        del doc["display"]["page"]["font_metrics"]
    doc["account"]["subject"] = "synthetic-other"
    (folder / "metadata.json").write_text(json.dumps(doc))
    with pytest.raises((ValueError, KeyError)):
        drawing.read_bundle(folder)


def test_columns_without_a_digest_of_their_own_are_bound_to_the_document(tmp_path):
    row = synthetic_reference()
    n = len(row.x)
    # Binary fractions, so that a consistent change of several steps is exact.
    y = [i % 5 / 4 for i in range(n)]
    steps = {"input_y": 3.0, "despiked_y": 3.0, "after_background": 2.0}
    columns = {name: [v + shift for v in y] for name, shift in steps.items()}
    columns.update(background_scaled=[1.0] * n, baseline=[2.0] * n)
    node = row.node.model_copy(update={"input_sha256_le_f64": array_sha256(columns["input_y"])})
    row = dataclasses.replace(
        row, node=node, y=y, columns=columns, wavelength=[250.0 + i for i in range(n)]
    )
    folder = export_reference(tmp_path, "svg", row=row)
    drawing.read_bundle(folder)
    source = (folder / "spectra.csv").read_bytes()
    doc = json.loads((folder / "metadata.json").read_text())
    edits = {
        "blank channels filled": [(i, "channel", "99") for i in range(n)],
        "one channel filled": [(3, "channel", "99")],
        "one secondary coordinate": [(3, "wavelength_nm", "300")],
        "secondary coordinates removed": [(i, "wavelength_nm", "") for i in range(n)],
        "background and baseline traded": [
            (3, "background_scaled", "2"),
            (3, "after_background", str(columns["after_background"][3] - 1)),
            (3, "baseline", "1"),
        ],
        "despiking and background traded": [
            (3, "despiked_y", str(columns["despiked_y"][3] + 1)),
            (3, "background_scaled", "2"),
        ],
    }
    for name, changes in edits.items():
        samples = list(csv.DictReader(io.StringIO(source.decode("utf-8"))))
        for index, column, value in changes:
            assert samples[index][column] != value
            samples[index][column] = value
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(samples)
        raw = stream.getvalue().encode()
        doc["csv"]["sha256"] = hashlib.sha256(raw).hexdigest()
        (folder / "spectra.csv").write_bytes(raw)
        (folder / "metadata.json").write_text(json.dumps(doc))
        with pytest.raises(ValueError):
            drawing.read_bundle(folder)
            pytest.fail(f"accepted: {name}", pytrace=False)


@pytest.mark.parametrize(
    "settings",
    [
        {"x_limits": [700.0000001, 1250.0]},
        {"x_limits": [700.0, 1249.9999999]},
        {"options": {"y_axis": {"minimum": 0.1000000001}}},
        {"options": {"y_axis": {"maximum": 0.2499999999}}},
    ],
    ids=["left", "right", "bottom", "top"],
)
def test_svg_rebuilds_with_a_sample_just_outside_an_axis_edge(tmp_path, capsys, settings):
    drawing.rebuild(export_reference(tmp_path, "svg", **settings))
    assert "Verified SVG coordinates" in capsys.readouterr().out
