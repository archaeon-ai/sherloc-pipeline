"""Compare approved laboratory rows with samples without treating them as scans."""

import csv
import io
import re
import zipfile
from unittest.mock import Mock
from xml.etree import ElementTree

import pytest

from sherloc_pipeline.models.comparison import Comparison
from sherloc_pipeline.services.comparison import array_sha256
from sherloc_pipeline.visualization import comparison as drawing
from sherloc_pipeline.web.routes import compare, references
from tests.unit.web.test_compare import (
    EXPORT,
    PRIVATE,
    ROW,
    api as api,
    database as database,
    enforce_reads as enforce_reads,
    point_request,
    resolved_export,
    reviewed_download,
)
from tests.unit.web.test_compare_fit import fit_request
from tests.unit.web.test_compare_library import PATH, catalog, query
from tests.unit.web.test_compare_processing import (
    BASE,
    MODZ,
    background as background,
    corrected_request,
    result,
)
from tests.unit.web.test_compare_groups import group_request
from tests.unit.web.test_compare_rebuild import store_group
from tests.unit.web.test_interactive_contract import fit_body


@pytest.fixture
def native_worker(monkeypatch):
    """Keep the verified reader, with scheduling tested at the reference endpoint."""
    worker = Mock(side_effect=lambda work, args, deadline: work(*args))
    monkeypatch.setattr(references, "run_process", worker)
    return worker


def selection(data, index=0, *, level="supplied", region="R1"):
    recipe = {"region": region, "level": level, "despike_method": "none"}
    if level == "base":
        recipe["baseline"] = BASE
    return {
        "row_id": f"lab{index}",
        "revision": 1,
        "source": {
            "kind": "reference",
            "release_id": data.policy.release_id,
            "trace_revision_id": data.ids[index],
        },
        "recipe": recipe,
    }


@pytest.mark.asyncio
async def test_case_a_keeps_native_coordinates_roles_and_credits(
    api, database, request, native_worker
):
    data = catalog(
        database,
        {},
        {
            "trace": {
                "column_role": "measurement",
                "citation_text": "Another synthetic source",
                "sample_form": "Crystal",
                "y_unit": None,
                "excitation_value": 249.0,
            }
        },
    )
    request.getfixturevalue("enforce_reads")
    async with api() as client:
        data.attach(client._transport.app)
        listed = (await client.get(PATH, params=query(data))).json()
        assert len(listed["items"]) == 2 and native_worker.call_count == 0
        requests = [corrected_request(point_request(9010, 0))]
        for i, meta in enumerate(listed["items"]):
            requests.append({**selection(data, i), "expected_source_digest": meta["source_digest"]})
        payload, rows = await resolved_export(client, requests)
        assert native_worker.call_count == 2
        proof, raw = await reviewed_download(client, payload)
        assert native_worker.call_count == 2
    assert rows[0]["level"] == "base"
    assert [r["reference"]["column_role"] for r in rows[1:]] == ["source_mean", "measurement"]
    assert all(r["path"] == ["As supplied"] for r in rows[1:])
    assert all(r["wavelength"] == [] and r["channel_indices"] == [] for r in rows[1:])
    assert rows[2]["y_unit"] == "unknown" and rows[2]["provenance"]["excitation_nm"] is None
    assert rows[2]["reference"]["excitation_value"] == 249
    assert proof["display"]["axes"]["y"]["label"] == "Intensity (source units, offset)"
    assert "Excitation differs or is unstated." in proof["warnings"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        doc = Comparison.model_validate_json(z.read("metadata.json"))
        assert b"private sibling" not in z.read("metadata.json")
        assert b"locator" not in z.read("metadata.json")
        records = list(csv.DictReader(io.StringIO(z.read("spectra.csv").decode())))
    assert doc.notes.publications == ["Synthetic publication", "Another synthetic source"]
    for item, source in zip(doc.nodes[1:], rows[1:], strict=True):
        assert item.kind == "reference" and item.level == "supplied" and item.axis.region is None
        assert item.axis.repeated_adjacent == 1 and item.source["reference"] == source["reference"]
        assert item.axis.x_sha256_le_f64 == array_sha256(source["x"])
        assert item.axis.x_sha256_le_f64 != item.source["reference"]["axis_sha256"]
        assert item.source["reference"]["evidence"]["citation_export"]
        samples = [s for s in records if s["node_id"] == item.id]
        assert [float(s["x"]) for s in samples] == [700, 800, 900, 900, 1000, 1100, 1200]
        assert [float(s["y"]) for s in samples] == source["y"]
        assert all(
            not s["wavelength_nm"] and not s["channel"] and not s["baseline"] for s in samples
        )


@pytest.mark.asyncio
async def test_case_c_never_uses_reference_as_a_member_or_refits_its_data(
    api, database, background, request, native_worker
):
    store_group(database)
    data = catalog(
        database,
        {"x": [650, 940, 970, 1000, 1020, 1060, 1250], "y": [0.1, 0.1, 0.4, 1, 0.6, 0.1, 0.05]},
    )
    request.getfixturevalue("enforce_reads")
    async with api() as client:
        data.attach(client._transport.app)
        body = corrected_request(group_request(method="trim_mean"), "as")
        original = await result(client, body)
        fitted = fit_request(body, "minerals", original)
        export, results = await resolved_export(client, [fitted, selection(data)])
        export["display"].update(
            x_limits=[700, 1250],
            peak_match={
                "rule": "endpoint-chord/1",
                "anchor_id": "groupA",
                "participants": ["groupA", "lab0"],
                "interval": [940, 1060],
            },
        )
        _, bundle = await reviewed_download(client, export)
    with zipfile.ZipFile(io.BytesIO(bundle)) as z:
        doc = Comparison.model_validate_json(z.read("metadata.json"))
        records = list(csv.DictReader(io.StringIO(z.read("spectra.csv").decode())))
    group, lab = doc.nodes[-2:]
    assert lab.id not in group.parents and len(group.parents) == 33
    assert group.selection["n_used"] == 32 and results[0]["y"] == original["y"]
    assert group.fit.status == "applied" and lab.fit is None and not lab.parents
    assert group.fit.interval_indices == [20, 120]
    assert doc.display.rows[0].scale == 1 and doc.display.rows[
        1
    ].measurement.height == pytest.approx(0.9)
    assert sum(bool(r["fit_y"]) for r in records) == 101
    for i, s in enumerate(r for r in records if r["node_id"] == "groupA"):
        expected = results[0]["fit_y"][i]
        assert (float(s["fit_y"]) if s["fit_y"] else None) == expected
        assert float(s["y"]) == original["y"][i]
    assert all(not s["fit_y"] and not s["baseline"] for s in records if s["node_id"] == "lab0")


@pytest.mark.asyncio
async def test_lab_baseline_requires_an_explicit_basis_and_uses_the_unmodified_interactive_step(
    api,
    database,
    native_worker,
    monkeypatch,
):
    evidence = {
        "normalization_basis": "Synthetic unit response",
        "normalization_evidence": "Synthetic source record",
        "baseline_removed": False,
        "baseline_evidence": "Synthetic starting signal",
        "strictly_increasing": True,
    }
    signal = {"x": [700, 800, 850, 900, 950, 1000, 1100], "y": [1, 1.6, 2.0, 8.3, 3.0, 2.0, 1.5]}
    data = catalog(
        database,
        {**signal, "approval": evidence},
        {
            **signal,
            "approval": evidence,
            "trace": {"source_processing_state": "baseline_corrected"},
        },
        {"approval": {**evidence, "strictly_increasing": False}},
        {**signal, "approval": {**evidence, "normalization_evidence": None}},
    )
    async with api() as client:
        app = client._transport.app
        data.attach(app)
        listed = (await client.get(PATH, params=query(data))).json()["items"]
        assert listed[0]["baseline_defaults"]["method"] == "aspls"
        blocked = Mock(side_effect=AssertionError("Unexpected scan operation"))
        monkeypatch.setattr(compare, "read_scan_detail", blocked)
        monkeypatch.setattr(compare, "fit_row", blocked)
        monkeypatch.setattr(compare, "resolve_point", blocked)
        monkeypatch.setattr(compare, "resolve_group", blocked)
        stored = await result(client, selection(data))
        norm = await result(client, selection(data, level="norm"))
        baseline = await result(client, selection(data, level="base"))
        assert norm["y"] == stored["y"] == signal["y"]
        assert norm["path"] == ["norm"] and baseline["path"] == ["norm", "base"]
        assert baseline["native_digest"] == norm["native_digest"] == stored["native_digest"]
        assert (
            baseline["steps"][0]["results"]["normalization_basis"]
            == evidence["normalization_basis"]
        )
        response = await client.post(
            "/api/process/baseline",
            json={
                "wavenumber": signal["x"],
                "intensity": signal["y"],
                "params": BASE,
            },
        )
        assert response.status_code == 200
        assert baseline["y"] == response.json()["corrected"]
        for i in [1, 2, 3]:
            assert (
                await client.post(ROW, json=selection(data, i, level="base"))
            ).status_code == 422
        assert (await client.post(ROW, json=selection(data, 1, level="norm"))).status_code == 422
        assert native_worker.call_count == 1
        blocked.assert_not_called()


@pytest.mark.asyncio
async def test_references_never_reach_instrument_cleaning_background_or_fit(
    api, database, native_worker, monkeypatch
):
    data = catalog(database)
    async with api() as client:
        data.attach(client._transport.app)
        monkeypatch.setattr(
            compare, "interactive_steps", Mock(side_effect=AssertionError("Unexpected processing"))
        )
        sample = point_request()
        sample["recipe"]["level"] = "supplied"
        assert (await client.post(ROW, json=sample)).status_code == 422
        for change in (
            {"despike_method": "ml"},
            {"despike_method": "modz", "despike_params": MODZ},
            {
                "level": "bkg_base",
                "background": {"bg_type": "as", "scale": "auto"},
                "baseline": BASE,
            },
            {"fitting": fit_body("minerals")["params"]["fitting"]},
            {"level": "norm"},
            {"level": "base", "baseline": BASE},
            {"region": "R123"},
        ):
            body = selection(data)
            body["recipe"].update(change)
            assert (await client.post(ROW, json=body)).status_code == 422
        group = group_request()
        group["source"]["members"][0] = selection(data)["source"]
        assert (await client.post(ROW, json=group)).status_code == 422
        native_worker.assert_not_called()
        assert (await result(client, selection(data)))["level"] == "supplied"


@pytest.mark.asyncio
async def test_luminescence_wavelengths_never_supply_a_synthetic_raman_axis(
    api, database, native_worker
):
    data = catalog(
        database,
        {
            "trace": {"x_unit": "nm", "x_quantity": "wavelength", "modality": "fluorescence"},
            "x": [270, 295, 300, 300, 300, 306, 353],
        },
    )
    async with api() as client:
        data.attach(client._transport.app)
        assert (await client.post(ROW, json=selection(data))).status_code == 422
        export, rows = await resolved_export(client, [selection(data, region="R123")])
        assert rows[0]["axis"]["unit"] == "nm" and rows[0]["axis"]["repeated_adjacent"] == 2
        assert rows[0]["wavenumber"] == [] and rows[0]["wavelength"] == rows[0]["x"]
        _, raw = await reviewed_download(client, export)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        records = list(csv.DictReader(io.StringIO(z.read("spectra.csv").decode())))
    assert all(not s["raman_shift_cm_1"] and s["wavelength_nm"] == s["x"] for s in records)


@pytest.mark.asyncio
async def test_permission_changes_after_proof_never_omit_one_row(api, database, native_worker):
    data = catalog(database)
    key = (data.policy.release_id, data.ids[0])
    async with api() as client:
        data.attach(client._transport.app)
        body, _ = await resolved_export(client, [point_request(), selection(data)])
        proof = (await client.post(EXPORT, json=body)).json()
        download = {**body, "mode": "download", "expected_proof_digest": proof["proof_digest"]}
        original = data.permissions[key]
        data.permissions[key] = original.model_copy(update={"processing_field": "Changed evidence"})
        assert (await client.post(EXPORT, json=download)).status_code == 409
        for flag in ("numeric_export", "citation_export"):
            data.permissions[key] = original.model_copy(update={flag: False})
            denied = await client.post(EXPORT, json=download)
            assert denied.status_code == 404 and denied.headers["Cache-Control"] == PRIVATE
            assert denied.headers["content-type"].startswith("application/json")
        assert native_worker.call_count == 1
        data.permissions[key] = original
        assert (await client.post(EXPORT, json=download)).status_code == 200


@pytest.mark.asyncio
async def test_references_cannot_bypass_the_disabled_or_public_gate(api, database, native_worker):
    data = catalog(database)
    for enabled, mode in [(False, "internal"), (True, "public")]:
        async with api(enabled, mode=mode) as client:
            data.attach(client._transport.app)
            assert (await client.post(ROW, json=selection(data))).status_code == 404
    async with api() as client:
        assert (await client.post(ROW, json=selection(data))).status_code == 404
    native_worker.assert_not_called()


@pytest.mark.asyncio
async def test_other_native_intensity_unit_is_preserved_in_the_key_and_graph(
    api, database, native_worker
):
    data = catalog(database, {"trace": {"y_unit": "Photons per channel"}})
    async with api() as client:
        data.attach(client._transport.app)
        body, rows = await resolved_export(client, [selection(data)])
        proof, archive = await reviewed_download(client, body)
    assert rows[0]["y_unit"] == "other"
    assert "Photons per channel" in proof["display"]["legend"]["lines"][0][0]["text"]
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        doc = Comparison.model_validate_json(z.read("metadata.json"))
        assert doc.nodes[0].source["reference"]["y_unit"] == "Photons per channel"
        assert b"Photons per channel" not in z.read("spectra.csv")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "units,differ",
    [
        (["Photons per channel"], False),
        (["Photons per channel", "Photons per channel"], False),
        (["Photons per channel", "counts"], True),
        (["Photons per channel", "Photons per second"], True),
    ],
)
async def test_stated_intensity_units_are_compared_as_stated(
    api, database, native_worker, units, differ
):
    data = catalog(database, *[{"trace": {"y_unit": unit}} for unit in units])
    async with api() as client:
        data.attach(client._transport.app)
        body, _ = await resolved_export(client, [selection(data, i) for i in range(len(units))])
        proof = (await client.post(EXPORT, json=body)).json()
    assert ("Intensity units differ or are unstated." in proof["warnings"]) is differ


@pytest.mark.asyncio
async def test_a_descending_axis_is_one_drawn_segment(api, database, native_worker, tmp_path):
    data = catalog(
        database,
        {"x": [900, 800, 800, 700], "y": [1, 4, 3, 2]},
        {"x": [700, 800, 700, 800], "y": [1, 4, 2, 3]},
    )
    async with api() as client:
        data.attach(client._transport.app)
        body, rows = await resolved_export(client, [selection(data)])
        _, raw = await reviewed_download(client, body)
        sweeps = await result(client, selection(data, 1))
    axis = rows[0]["axis"]
    assert rows[0]["x"] == [900, 800, 800, 700] and rows[0]["y"] == [1, 4, 3, 2]
    assert axis["break_before"] == [] and axis["median_spacing"] == 100
    assert sweeps["axis"]["break_before"] == [2]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in ("metadata.json", "spectra.csv"):
            (tmp_path / name).write_bytes(z.read(name))
        svg = ElementTree.fromstring(z.read("figure.svg"))
    path = svg.find(".//*[@id='lab0-signal']/{http://www.w3.org/2000/svg}path")
    assert re.findall("[ML]", path.get("d")) == ["M", "L", "L", "L"]
    # The offline reader accepts the same axis.
    _, curves = drawing.read_bundle(tmp_path)
    assert curves["lab0"]["break_before"] == []


@pytest.mark.asyncio
async def test_32_overlapping_reference_sweeps_reach_a_proof(api, database, native_worker):
    data = catalog(database, *[{"x": [700, 800, 700, 800], "y": [1, 4, 2, 3]}] * 32)
    async with api() as client:
        data.attach(client._transport.app)
        body, rows = await resolved_export(client, [selection(data, i) for i in range(32)])
        body["display"]["options"] = {"legend_position": "off"}  # 32 rows fit no key
        proof = await client.post(EXPORT, json=body)
    assert all(r["axis"]["break_before"] == [2] for r in rows)
    assert proof.status_code == 200, proof.text
    assert "No common coverage" not in proof.json()["warnings"]
