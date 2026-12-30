"""Verify analytical levels and exported columns against the interactive routes."""

import csv
import hashlib
import io
import zipfile
import zlib
from unittest.mock import Mock

import numpy as np
import pytest

from sherloc_pipeline.core.calibration import calculate_loupe_wavelength_wavenumber
from sherloc_pipeline.database.connection import get_session_factory
from sherloc_pipeline.database.models import CosmicRayMaskORM, ScanPointORM, SpectrumORM
from sherloc_pipeline.models.comparison import Comparison
from sherloc_pipeline.services.comparison_processing import SINGLE_POINT_WARNING
from sherloc_pipeline.web.routes import processing, spectra
from tests.unit.web.synthetic_scans import synthetic_id
from tests.unit.web.test_compare import (
    EXPORT,
    ROW,
    SCAN,
    api as api,
    database as database,
    enforce_reads as enforce_reads,
    point_request,
    resolved_export,
    reviewed_download,
    check_svg_vertices,
)
from tests.unit.web.test_compare_averages import average_request

BASE = {"method": "aspls", "lam": 1e6, "max_iter": 10}
MODZ = {"window_size": 7, "zscore_threshold": 6, "max_iterations": 1, "sulfate_guard": True}


@pytest.fixture
def background(fake_config, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "data" / "background"
    folder.mkdir(parents=True)
    paths = {}
    config = {}
    for kind, amplitude in (("as", 12.0), ("fs", 30.0)):
        path = folder / ("synthetic_" + kind + ".csv")
        path.write_text(f"shift,signal\n600,{amplitude}\n2000,5\n4000,10\n")
        paths[kind] = path
        config[kind] = {
            "file": path.name,
            "columns": {"raman_shift": "shift", "intensity": "signal"},
        }
    fake_config.preprocessing["background_subtraction"] = {
        "backgrounds": config,
        "pulses_per_point": 600,
    }
    return paths


def corrected_request(body, bg_type=None, scale="auto", roi=None, modz=False):
    recipe = body["recipe"]
    recipe.update(level="base", baseline={**BASE})
    if roi:
        recipe["baseline"]["wavenumber_range"] = roi
    if bg_type:
        recipe.update(level="bkg_base", background={"bg_type": bg_type, "scale": scale})
    if modz:
        recipe.update(despike_method="modz", despike_params=MODZ)
    return body


async def result(client, body):
    response = await client.post(ROW, json=body)
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.asyncio
@pytest.mark.parametrize("roi", [None, [700.0, 1200.0]])
async def test_base_without_background_uses_full_or_frozen_zoom(
    api, monkeypatch, enforce_reads, roi
):
    def forbidden(*a, **k):
        pytest.fail("A baseline-only row must not read a background")

    monkeypatch.setattr(processing, "_load_background_standalone", forbidden)
    async with api() as client:
        original = await result(client, point_request())
        body = corrected_request(point_request(), roi=roi)
        applied = await result(client, body)
        expected = await client.post(
            "/api/process/baseline",
            json={
                "intensity": original["y"],
                "wavenumber": original["wavenumber"],
                "params": body["recipe"]["baseline"],
            },
        )
        assert applied["source_digest"] == original["source_digest"]
        assert applied["result_digest"] != original["result_digest"]
        assert applied["y"] == expected.json()["corrected"]
        assert applied["level"] == "base" and applied["fit"] is None
        assert [s["operation"] for s in applied["steps"]] == ["laser_normalization", "baseline"]
        assert applied["steps"][-1]["parameters"].get("wavenumber_range") == roi
        if roi:
            assert "700–1200" in applied["path"][-1]
            for x, a, b in zip(applied["x"], applied["y"], original["y"], strict=True):
                if not roi[0] <= x <= roi[1]:
                    assert a == b


@pytest.mark.asyncio
@pytest.mark.parametrize(("kind", "scale", "expected"), [("as", "auto", 0.5), ("fs", 0.75, 0.75)])
async def test_modz_then_background_then_baseline_once_with_every_export_column(
    api, background, kind, scale, expected, monkeypatch, enforce_reads
):
    spy = Mock(wraps=processing.despike_r1_spectrum)
    monkeypatch.setattr(processing, "despike_r1_spectrum", spy)

    def forbidden(*a, **k):
        pytest.fail("The source loader must not apply modz")

    monkeypatch.setattr(spectra, "_apply_modz_to_served_r1", forbidden)
    async with api() as client:
        prepared = await result(client, point_request())
        recipe = corrected_request(point_request(), kind, scale, modz=True)
        body, rows = await resolved_export(client, [recipe])
        assert spy.call_count == 1
        row = rows[0]
        assert row["path"] == ["norm", "modz", "bkg", "base"]
        assert row["warnings"] == [SINGLE_POINT_WARNING]
        assert row["steps"][2]["parameters"]["scale_used"] == expected
        raw = {"wavenumber": row["wavenumber"], "intensity": prepared["y"]}
        despiked = (await client.post("/api/process/despike", json={**raw, "params": MODZ})).json()[
            "despiked"
        ]
        bg = (
            await client.post(
                "/api/process/background",
                json={
                    **raw,
                    "intensity": despiked,
                    "scan_ppp": 300,
                    "bg_type": kind,
                    "scale": scale,
                },
            )
        ).json()
        bl = (
            await client.post(
                "/api/process/baseline",
                json={
                    **raw,
                    "intensity": bg["subtracted"],
                    "params": BASE,
                },
            )
        ).json()
        assert row["y"] == bl["corrected"]
        body["display"].update(keep_own_settings=["r1"], x_limits=[700.0, 1200.0])
        _, archive = await reviewed_download(client, body)
        assert spy.call_count == 4  # row, Workbench comparison, proof, download
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        metadata = Comparison.model_validate_json(bundle.read("metadata.json"))
        records = list(csv.DictReader(io.StringIO(bundle.read("spectra.csv").decode())))
        check_svg_vertices(bundle.read("figure.svg"), metadata, records)
    assert metadata.display.rows[0].keep_own_settings
    assert metadata.display.axes.x.limits == [700.0, 1200.0]
    asset, signal = metadata.nodes
    assert asset.kind == "background" and not asset.parents
    assert (
        asset.source["asset"]["sha256"] == hashlib.sha256(background[kind].read_bytes()).hexdigest()
    )
    assert signal.parents == [asset.id]
    assert signal.steps[2].inputs == ["despiked_y", asset.id]
    assert signal.steps[3].inputs == ["after_background"]
    for col, values in {
        "input_y": prepared["y"],
        "despiked_y": despiked,
        "background_scaled": bg["background_scaled"],
        "after_background": bg["subtracted"],
        "baseline": bl["baseline"],
        "y": bl["corrected"],
    }.items():
        assert [float(r[col]) for r in records if r["node_id"] == signal.id] == values
    assert not any(
        r["channel"] or r["wavelength_nm"] or r["plot_y"]
        for r in records
        if r["node_id"] == asset.id
    )
    assert all(r["fit_y"] == r["plot_fit_y"] == "" for r in records)


@pytest.mark.asyncio
async def test_missing_shots_and_background_fallback_are_explicit(api, background, fake_config):
    fake_config.preprocessing["background_subtraction"]["pulses_per_point"] = 0
    async with api() as client:
        row = await result(client, corrected_request(average_request(sol=9010), "as"))
    step = row["steps"][-2]["parameters"]
    assert step["scan_ppp"] == step["background_ppp"] == 900
    assert step["scan_ppp_fallback"] and step["background_ppp_fallback"]
    assert step["scale_used"] == 1
    assert any("900" in message for message in row["warnings"])


def mask(session, index, region, channels):
    session.add(
        CosmicRayMaskORM(
            id=synthetic_id(9000, index, region, "mask"),
            spectrum_id=synthetic_id(9000, index, region),
            method="ml_synthetic",
            model_sha256="b" * 64,
            tau=0.5,
            channel_indices=channels,
            n_flagged=len(channels),
        )
    )


@pytest.mark.asyncio
async def test_ml_toggle_precedes_normalization_and_preserves_acquisition_identity(api, database):
    with get_session_factory(database).begin() as session:
        mask(session, 0, "R1", [160])
    async with api() as client:
        raw = await result(client, point_request())
        request = point_request(method="ml")
        request["expected_native_digest"] = raw["native_digest"]
        cleaned = await result(client, request)
        old = (await client.get(f"/api/spectra/{SCAN}/point/0?despike_method=ml")).json()
        assert cleaned["y"] == old["intensity"] != raw["y"]
        assert cleaned["path"] == ["ML", "norm"]
        assert cleaned["source_digest"] != raw["source_digest"]
        assert cleaned["native_digest"] == raw["native_digest"]
        request["expected_native_digest"] = "0" * 64
        assert (await client.post(ROW, json=request)).status_code == 409


@pytest.mark.asyncio
async def test_r123_incomplete_masks_disable_the_entire_selection_and_keep_both_axes(api, database):
    with get_session_factory(database).begin() as session:
        for idx in (0, 1):
            for region in ("R1", "R2", "R3"):
                if (idx, region) != (1, "R3"):
                    mask(session, idx, region, [160] if region == "R1" else [])
    body = average_request([0, 1], method="mean", cleaning="ml")
    body["recipe"]["region"] = "R123"
    async with api() as client:
        joined = await result(client, body)
        unmodified = await result(
            client, {**body, "recipe": {**body["recipe"], "despike_method": "none"}}
        )
        assert joined["y"] == unmodified["y"]
        assert joined["x"] == joined["wavelength"] != joined["wavenumber"]
        assert joined["axis"]["unit"] == "nm"
        assert joined["selection"]["ml_covered"] == 0
        assert joined["steps"][0]["results"]["missing_regions"] == ["R3"]
        assert "ML" not in joined["path"]
        assert any("R3" in warning for warning in joined["warnings"])
        assert len(joined["x"]) == 2148
        body["recipe"].update(level="base", baseline=BASE)
        corrected = await result(client, body)
        baseline = await client.post(
            "/api/process/baseline",
            json={
                "wavenumber": joined["wavenumber"],
                "intensity": joined["y"],
                "params": BASE,
            },
        )
        assert corrected["y"] == baseline.json()["corrected"]
        export, _ = await resolved_export(client, [body])
        proof, archive = await reviewed_download(client, export)
        assert proof["display"]["axes"]["x"]["unit"] == "nm"
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        metadata = Comparison.model_validate_json(bundle.read("metadata.json"))
        for parent in metadata.nodes[:-1]:
            assert not any(m["applied"] for m in parent.steps[0].results["contributors"])
        assert all(
            r["x"] == r["wavelength_nm"]
            for r in csv.DictReader(io.StringIO(bundle.read("spectra.csv").decode()))
        )


@pytest.mark.asyncio
async def test_unequal_axes_and_duplicate_coordinates_do_not_silently_regrid(api, database):
    wavelength, _ = calculate_loupe_wavelength_wavenumber(2148)
    with get_session_factory(database).begin() as session:
        for idx in (0, 1):
            sp = session.get(SpectrumORM, synthetic_id(9000, idx, "R1"))
            native = wavelength.copy()
            if idx == 0:
                native[104] = native[103]
            sp.wavelengths = zlib.compress(native.astype("f4").tobytes())
            sp.wavelength_source = "stored"
    async with api() as client:
        assert (await client.post(ROW, json=average_request([0, 1]))).status_code == 422
        raw = await result(client, point_request())
        assert raw["axis"]["repeated_adjacent"] == 1
        response = await client.post(ROW, json=corrected_request(point_request()))
        assert response.status_code == 422 and "monotonically" in response.text


@pytest.mark.asyncio
async def test_incompatible_steps_and_stale_assets_cannot_be_exported(api, background):
    async with api() as client:
        body = point_request()
        for bad in [
            {"region": "R123", "despike_method": "modz", "despike_params": MODZ},
            {
                "region": "R123",
                "level": "base",
                "baseline": {**BASE, "wavenumber_range": [700.0, 1100.0]},
            },
            {"despike_method": "modz"},
            {"despike_params": MODZ},
            {"level": "base", "baseline": {**BASE, "max_iter": 99}},
            {"level": "base", "baseline": {**BASE, "array": [1, 2]}},
            {"level": "bkg_base", "baseline": BASE, "background": {"bg_type": "as", "scale": -1}},
            {"level": "bkg_base", "baseline": BASE},
        ]:
            response = await client.post(ROW, json={**body, "recipe": {**body["recipe"], **bad}})
            assert response.status_code == 422
        export, _ = await resolved_export(client, [corrected_request(point_request(), "as")])
        background["as"].write_text("shift,signal\n600,400\n4000,40\n")
        assert (await client.post(EXPORT, json=export)).status_code == 409
        background["as"].unlink()
        unavailable = await client.post(EXPORT, json=export)
        assert unavailable.status_code == 503
        assert str(background["as"].parent) not in unavailable.text


@pytest.mark.asyncio
async def test_live_despike_uses_one_aggregate_and_preserves_missing_laser_evidence(
    api, database, monkeypatch
):
    with get_session_factory(database).begin() as session:
        session.get(ScanPointORM, synthetic_id(9000, 1)).photodiode_mean = None
    captured = []
    real = processing.despike_r1_spectrum

    def observe(series, *args, **kwargs):
        captured.append(series.to_numpy().copy())
        return real(series, *args, **kwargs)

    monkeypatch.setattr(processing, "despike_r1_spectrum", observe)
    async with api() as client:
        before = await result(client, average_request())
        after = await result(client, corrected_request(average_request(), modz=True))
    assert len(captured) == 1
    np.testing.assert_array_equal(captured[0], before["y"])
    assert after["path"] == ["Mixed · LN 11/12", "Trimmed mean", "modz", "base"]
    assert after["level"] == "base" and after["steps"][0]["status"] == "partial"
    assert after["selection"]["laser_normalized"] == 11


@pytest.mark.asyncio
async def test_resetting_zoom_keeps_the_applied_range_in_the_printed_key(api):
    async with api() as client:
        selected = corrected_request(average_request(), roi=[696.343, 1799.442])
        export, _ = await resolved_export(client, [selected])
        with_range = await client.post(EXPORT, json=export)
        assert with_range.status_code == 200, with_range.text
        display = with_range.json()["display"]
        assert display["axes"]["x"]["limits"][0] < 696.343
        assert "\nbase 696.343–1799.44 cm⁻¹" in display["legend"]["lines"][0][0]["text"]
        export["display"]["x_limits"] = [800, 1200]
        cropped = (await client.post(EXPORT, json=export)).json()
        assert "\nbase" not in cropped["display"]["legend"]["lines"][0][0]["text"]
