"""The comparison carries only the interactive fit on its actual native support."""

import copy
import csv
import io
import zipfile
import zlib
from types import SimpleNamespace
from unittest.mock import Mock
from xml.etree import ElementTree

import numpy as np
import pytest

from sherloc_pipeline.config import load_config
from sherloc_pipeline.database.connection import get_session_factory
from sherloc_pipeline.database.models import ScanORM, SpectrumORM
from sherloc_pipeline.models.comparison import Comparison
from sherloc_pipeline.web.routes import processing
from tests.unit.services.test_hydration_rising_baseline import X, _spectra
from tests.unit.web.synthetic_scans import synthetic_id
from tests.unit.web.test_compare import (
    ROW,
    EXPORT,
    api as api,
    database as database,
    enforce_reads as enforce_reads,
    point_request,
    reviewed_download,
    resolved_export,
)
from tests.unit.web.test_compare_groups import group_request
from tests.unit.web.test_compare_processing import (
    background as background,
    corrected_request,
    result,
)
from tests.unit.web.test_interactive_contract import fit_body


def fit_request(body, domain, signal):
    return {
        **body,
        "expected_source_digest": signal["source_digest"],
        "expected_input_digest": signal["result_digest"],
        "recipe": {**body["recipe"], "fitting": fit_body(domain)["params"]["fitting"]},
    }


def store_axis(sp, x, y):
    wavelengths = 1 / (1 / 248.5794 - x / 1e7)
    sp.wavelengths = zlib.compress(wavelengths.astype("f4").tobytes())
    sp.wavelength_source = "stored"
    sp.intensities = zlib.compress(y.astype("f4").tobytes())


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["minerals", "organics", "hydration", "fluorescence"])
async def test_same_request_and_supported_samples_as_workbench(
    domain, api, monkeypatch, enforce_reads
):
    body = point_request()
    if domain == "fluorescence":
        body["recipe"]["region"] = "R123"
    else:
        corrected_request(body)
    original = processing.InteractiveSteps.fit
    seen = []

    def inspect(steps, request):
        seen.append(request.model_dump(exclude_none=True))
        return original(steps, request)

    monkeypatch.setattr(processing.InteractiveSteps, "fit", inspect)
    async with api() as client:
        uncorrected = await result(client, point_request())
        signal = await result(client, body)
        fitted = await result(client, fit_request(body, domain, signal))
        expected = {
            "wavenumber": signal["x"],
            "intensity": signal["y"],
            "params": fit_body(domain)["params"],
        }
        if domain == "hydration":
            expected["unbaselined_intensity"] = uncorrected["y"]
        assert seen == [expected]
        posted = await client.post("/api/process/fit", json=expected)
        assert posted.status_code == 200
        wb = posted.json()
    fit = fitted["fit"]
    assert fitted["y"] == signal["y"] and fitted["x"] == signal["x"]
    assert fit["provenance"]["config_hash"] == wb["provenance"]["config_hash"]
    assert fit["provenance"]["wavenumber_unit"] == ("nm" if domain == "fluorescence" else "cm-1")
    assert fit["provenance"]["input_result_digest"] == signal["result_digest"]
    if fit["status"] != "applied":
        assert fit["status"] in ("empty", "refused", "skipped")
        assert "fit_y" not in fitted
        return
    assert fit["peaks"] == wb["peaks"]
    low, high = expected["params"]["fitting"]["wavenumber_range"]
    for i, x in enumerate(signal["x"]):
        if low <= x <= high:
            assert fitted["residual"][i] == wb["residual"][i]
            y = wb["corrected"][i] - wb["residual"][i]
            if domain == "hydration":
                assert fitted["fit_line"][i] == wb["baseline"][i]
                y += wb["baseline"][i]
            assert fitted["fit_y"][i] == y
        else:
            assert fitted["fit_y"][i] is None and fitted["residual"][i] is None


@pytest.mark.asyncio
async def test_three_processed_scans_have_exactly_101_supported_model_samples(
    database, api, background, request
):
    # Store an invented near-5 cm-1 sampling with both edge channels just
    # inside the fit interval, including after float32 wavelength storage.
    x = 950.0 + (np.arange(681) - 70) * 4.9999
    with get_session_factory(database).begin() as db:
        for sol in (9000, 9001, 9002):
            scan = db.get(ScanORM, synthetic_id(sol))
            scan.n_channels = len(x)
            for p in scan.scan_points:
                signal = (
                    0.3
                    + np.exp(-4 * np.log(2) * ((x - 1015) / 38) ** 2)
                    + 0.02 * np.sin(x / 7 + p.point_index)
                )
                sp = db.get(SpectrumORM, synthetic_id(sol, p.point_index, "R1"))
                store_axis(sp, x, scan.shots_per_point * signal)
    request.getfixturevalue("enforce_reads")
    async with api() as client:
        body = corrected_request(group_request(method="trim_mean"), "as")
        signal = await result(client, body)
        export, rows = await resolved_export(client, [fit_request(body, "minerals", signal)])
        row = rows[0]
        workbench = (
            await client.post(
                "/api/process/fit",
                json={
                    "wavenumber": signal["wavenumber"],
                    "intensity": signal["y"],
                    "params": fit_body("minerals")["params"],
                },
            )
        ).json()
        fit = row["fit"]
        assert fit["status"] == "applied"
        assert fit["interval_indices"] == [20, 120]
        assert fit["n_peaks"] == workbench["n_peaks"] >= 1
        assert fit["provenance"]["params_used"]["baseline"] is None
        _, data = await reviewed_download(client, export)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        meta = Comparison.model_validate_json(z.read("metadata.json"))
        samples = [
            s
            for s in csv.DictReader(io.StringIO(z.read("spectra.csv").decode()))
            if s["trace_order"]
        ]
        svg = ElementTree.fromstring(z.read("figure.svg"))
    assert len(samples) == 681 and sum(bool(s["fit_y"]) for s in samples) == 101
    assert svg.find(".//*[@id='groupA-fit']/{*}path") is not None
    assert meta.nodes[-1].fit.request == fit_body("minerals")["params"]
    for i, s in enumerate(samples):
        assert float(s["y"]) == signal["y"][i]
        if 20 <= i <= 120:
            value = workbench["corrected"][i] - workbench["residual"][i]
            assert row["fit_y"][i] == float(s["fit_y"]) == float(s["plot_fit_y"]) == value
            assert float(s["residual"]) == workbench["residual"][i]
        else:
            assert not s["fit_y"] and not s["residual"] and not s["plot_fit_y"]


@pytest.mark.asyncio
async def test_hydration_refusal_exports_no_bands_or_model_even_when_route_fitted_them(
    api, database, fake_config
):
    shipped = load_config()
    fake_config.fitting = copy.deepcopy(shipped.fitting)
    fake_config.preprocessing = copy.deepcopy(shipped.preprocessing)
    with get_session_factory(database).begin() as session:
        sp = session.get(SpectrumORM, synthetic_id(9000, 1, "R1"))
        store_axis(sp, X, _spectra()["1"])
    async with api() as client:
        body = corrected_request(point_request(index=1))
        signal = await result(client, body)
        payload, rows = await resolved_export(client, [fit_request(body, "hydration", signal)])
        refused = rows[0]
        assert refused["fit"]["status"] == "refused"
        assert refused["fit"]["provenance"]["rising_baseline_status"] == "flagged"
        assert refused["fit"]["provenance"]["unbaselined_column"] == "input_y"
        assert refused["fit"]["n_peaks"] == 0 and not refused["fit"]["peaks"]
        assert refused["path"] == signal["path"]
        assert "fit_y" not in refused and refused["y"] == signal["y"]
        _, data = await reviewed_download(client, payload)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        doc = Comparison.model_validate_json(z.read("metadata.json"))
        assert doc.nodes[-1].fit.status == "refused"
        assert not doc.nodes[-1].fit.hydration_batch_check["bands"]
        samples = list(csv.DictReader(io.StringIO(z.read("spectra.csv").decode())))
        assert all(
            r["fit_y"] == r["plot_fit_y"] == r["residual"] == r["fit_line"] == "" for r in samples
        )
        assert b"r1-fit" not in z.read("figure.svg")


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["off", "not_computed", None])
async def test_only_a_positive_hydration_flag_blocks_the_model(
    api, monkeypatch, background, status
):
    check = processing.hydration_batch_check

    def diagnostic(*a, **kw):
        if status is None:
            return None
        report = check(*a, **kw)
        report.rising_baseline.status = status
        return report

    monkeypatch.setattr(processing, "hydration_batch_check", diagnostic)
    seen = []
    original = processing.InteractiveSteps.fit

    def observe(steps, body):
        seen.append(body)
        return original(steps, body)

    monkeypatch.setattr(processing.InteractiveSteps, "fit", observe)
    async with api() as client:
        body = corrected_request(point_request(), "as", modz=True)
        signal = await result(client, body)
        export, _ = await resolved_export(client, [fit_request(body, "hydration", signal)])
        _, archive = await reviewed_download(client, export)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        row = Comparison.model_validate_json(z.read("metadata.json")).nodes[-1]
        samples = [
            s
            for s in csv.DictReader(io.StringIO(z.read("spectra.csv").decode()))
            if s["trace_order"]
        ]
    assert row.fit.status == "applied"
    assert row.fit.provenance["rising_baseline_status"] == status
    assert row.fit.provenance["unbaselined_column"] == "after_background"
    assert seen[0].params.baseline is None
    assert seen[0].unbaselined_intensity == [float(s["after_background"]) for s in samples]
    assert seen[0].intensity == [float(s["y"]) for s in samples]
    assert any(s["fit_line"] for s in samples)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("warning", "rss", "status"),
    [
        ("fit_failed", np.inf, "failed"),
        ("no_peaks_detected", np.inf, "empty"),
        ("negative_spike_channels_masked:1", 2.0, "applied"),
    ],
)
async def test_empty_list_dispositions_and_true_zero_samples(
    api, monkeypatch, warning, rss, status
):
    def fit(x, y, cfg):
        model = np.zeros_like(x)
        model[70] = 0 if np.isinf(rss) else 1.2
        return SimpleNamespace(peaks=[], r2=0.7, rss=rss, warnings=[warning]), model

    monkeypatch.setattr(processing, "fit_spectrum", fit)
    async with api() as client:
        body = point_request()
        signal = await result(client, body)
        export, rows = await resolved_export(client, [fit_request(body, "minerals", signal)])
        row = rows[0]
        assert row["fit"]["status"] == status and row["fit"]["n_peaks"] == 0
        assert row["fit"]["provenance"]["warnings"] == [warning]
        if status == "applied":
            assert row["fit_y"][70] == pytest.approx(1.2)
            assert row["fit_y"][69] == 0.0 and row["fit_y"][0] is None
        else:
            assert "fit_y" not in row
        if status == "failed":
            assert (await client.post(EXPORT, json=export)).status_code == 422


@pytest.mark.asyncio
async def test_fit_does_not_accept_a_changed_input_or_a_cross_domain_recipe(
    api, background, monkeypatch
):
    async with api() as client:
        body = corrected_request(point_request(), "as")
        signal = await result(client, body)
        fitting = fit_request(body, "minerals", signal)
        spy = Mock(side_effect=ValueError("Synthetic failure"))
        monkeypatch.setattr(processing, "fit_spectrum", spy)
        failed = await client.post(ROW, json=fitting)
        assert failed.status_code == 503 and "Synthetic failure" not in failed.text
        assert (
            await client.post(ROW, json=fit_request(body, "fluorescence", signal))
        ).status_code == 422
        for invalid in (
            {"max_peaks": 11},
            {"min_snr": 0.5},
            {"wavenumber_range": [900, 800]},
            {"fit_y": [1]},
        ):
            recipe = copy.deepcopy(fitting)
            recipe["recipe"]["fitting"].update(invalid)
            assert (await client.post(ROW, json=recipe)).status_code == 422
        background["as"].write_text("shift,signal\n700,100\n4200,90\n")
        assert (await client.post(ROW, json=fitting)).status_code == 409
        # Without the digest of the processed signal the change could not be noticed.
        without = {k: v for k, v in fitting.items() if k != "expected_input_digest"}
        for unbound in (without, {**without, "expected_input_digest": None}):
            assert (await client.post(ROW, json=unbound)).status_code == 422
        assert spy.call_count == 1
