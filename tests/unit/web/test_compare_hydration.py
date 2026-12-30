"""A hydration screen belongs to the R1 spectrum selected for a single point."""

import copy

import numpy as np
import pytest

from sherloc_pipeline.config import load_config
from sherloc_pipeline.core.hydration_mask import MASK_METHOD, NOT_MEASURED_METHOD
from sherloc_pipeline.database.connection import get_session_factory
from sherloc_pipeline.database.models import CosmicRayMaskORM, SpectrumORM
from sherloc_pipeline.web.routes import processing
from tests.unit.services.test_hydration_rising_baseline import X, _spectra
from tests.unit.web.synthetic_scans import synthetic_id
from tests.unit.web.test_compare import (
    ROW, SCAN, api as api, database as database, enforce_reads as enforce_reads, point_request,
)
from tests.unit.web.test_compare_fit import fit_request, store_axis
from tests.unit.web.test_compare_processing import (
    MODZ, background as background, corrected_request, result,
)


def add_mask(session, point, channels, method=MASK_METHOD, source=None):
    parent = source or synthetic_id(9000, point, "R1")
    row = CosmicRayMaskORM(
        id=synthetic_id(9000, parent, method), spectrum_id=parent, method=method,
        model_sha256="a" * 64, tau=5.0, channel_indices=channels, n_flagged=len(channels),
    )
    session.add(row)
    return row


@pytest.fixture
def screened(database, fake_config):
    fake_config.fitting = copy.deepcopy(load_config().fitting)
    with get_session_factory(database).begin() as session:
        add_mask(session, 0, [401, 402])
        add_mask(session, 0, [410], "ml_example")
        add_mask(session, 0, [409], NOT_MEASURED_METHOD)
        add_mask(session, 1, [])
        add_mask(session, 3, [419])
    return database


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["none", "ml", "modz"])
async def test_mask_tracks_the_point_through_every_level(
    method, api, screened, background, enforce_reads, monkeypatch
):
    original = processing.InteractiveSteps.fit
    requests = []

    def observe(steps, body):
        requests.append(body)
        return original(steps, body)

    monkeypatch.setattr(processing.InteractiveSteps, "fit", observe)
    async with api() as client:
        for level in ("norm", "base", "bkg_base"):
            body = point_request(method=method)
            if method == "modz":
                body["recipe"]["despike_params"] = MODZ
            if level != "norm":
                corrected_request(body, "as" if level == "bkg_base" else None)
            signal = await result(client, body)
            request = fit_request(body, "hydration", signal)
            row = await result(client, request)
            assert row["y"] == signal["y"] == requests[-1].intensity
            assert requests[-1].hydration_masked_positions == [349, 350]
            assert row["fit"]["hydration_batch_check"]["screening_note"].endswith("2 channels excluded.")
            assert "hydration_masked_positions" not in row["fit"]["request"]["fitting"]
        forged = copy.deepcopy(request)
        forged["recipe"]["fitting"]["hydration_masked_positions"] = []
        assert (await client.post(ROW, json=forged)).status_code == 422


@pytest.mark.asyncio
async def test_nonempty_empty_and_absent_are_distinct(api, screened, enforce_reads):
    async with api() as client:
        for i, expected in [(0, [349, 350]), (1, []), (2, None), (3, [367])]:
            point = (await client.get(f"/api/spectra/{SCAN}/point/{i}?region=R1")).json()
            assert point["hydration_masked_positions"] == expected
            body = point_request(index=i)
            signal = await result(client, body)
            request = fit_request(body, "hydration", signal)
            row = await result(client, request)
            posted = await client.post("/api/process/fit", json={
                "wavenumber": point["wavenumber"], "intensity": point["intensity"],
                "hydration_masked_positions": expected,
                "params": {"fitting": request["recipe"]["fitting"]},
            })
            check = row["fit"]["hydration_batch_check"]
            assert check == posted.json()["hydration_batch_check"]
            assert ("not screened" in check["screening_note"]) == (expected is None)
            assert check["bands"]
            for band in check["bands"]:
                assert (band["fitted_channels"] is None) == (expected is None)
                assert (band["height_over_error"] is None) == (expected is None)


@pytest.mark.asyncio
async def test_screened_point_keeps_the_workbench_fit_when_the_batch_would_not_assess(
    api, screened, fake_config
):
    fake_config.preprocessing = copy.deepcopy(load_config().preprocessing)
    with get_session_factory(screened).begin() as session:
        store_axis(session.get(SpectrumORM, synthetic_id(9000, 1, "R1")), X, _spectra()["1"])
    async with api() as client:
        body = point_request(index=1)
        signal = await result(client, body)
        request = fit_request(body, "hydration", signal)
        fitted = await result(client, request)
        posted = await client.post("/api/process/fit", json={
            "wavenumber": signal["x"], "intensity": signal["y"], "hydration_masked_positions": [],
            "params": {"fitting": request["recipe"]["fitting"]},
        })
    fit, wb = fitted["fit"], posted.json()
    assert fit["peaks"] == wb["peaks"] and fit["n_peaks"] > 0
    check = fit["hydration_batch_check"]
    assert check == wb["hydration_batch_check"]
    assert check["outcome"] == "not_assessed" and check["rising_baseline"]["status"] == "flagged"
    assert all(not b["kept"] for b in check["bands"])


@pytest.mark.asyncio
@pytest.mark.parametrize("cover_window", [False, True])
async def test_screening_leaves_the_version_one_interval_and_native_signal_intact(
    api, screened, cover_window
):
    body = point_request(index=2)
    async with api() as client:
        signal = await result(client, body)
        x = np.array(signal["x"])
        support = np.flatnonzero((x >= 2800) & (x <= 3900))
        omitted = support if cover_window else support[[0, len(support) // 2, -1]]
        channels = [signal["channel_indices"][i] for i in omitted]
        with get_session_factory(screened).begin() as session:
            add_mask(session, 2, channels)
        request = fit_request(body, "hydration", signal)
        row = await result(client, request)
        assert await result(client, body) == signal
        posted = await client.post("/api/process/fit", json={
            "wavenumber": signal["x"], "intensity": signal["y"],
            "hydration_masked_positions": omitted.tolist(),
            "params": {"fitting": request["recipe"]["fitting"]},
        })
    fit, wb = row["fit"], posted.json()
    assert fit["interval_indices"] == [support[0], support[-1]]
    assert row["y"] == signal["y"]
    assert fit["peaks"] == wb["peaks"]
    assert fit["r_squared"] == wb["r_squared"]
    assert fit["hydration_batch_check"] == wb["hydration_batch_check"]
    if cover_window:
        assert fit["status"] == "empty"
        assert fit["hydration_batch_check"]["outcome"] == "not_measured"
        assert not {"fit_y", "residual", "fit_line"}.intersection(row)
        assert any("O-H not measured" in message for message in row["warnings"])
        assert not any("No peaks" in message for message in row["warnings"])
    else:
        assert fit["status"] == "applied" and fit["peaks"]
        for name in ("fit_y", "residual", "fit_line"):
            assert [i for i, v in enumerate(row[name]) if v is not None] == support.tolist()
        for i in support:
            assert row["fit_line"][i] == wb["baseline"][i]
            assert row["residual"][i] == wb["residual"][i]
            assert row["fit_y"][i] == wb["corrected"][i] - wb["residual"][i] + wb["baseline"][i]
