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
    assert check["summary"] in fitted["warnings"]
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


@pytest.mark.asyncio
@pytest.mark.parametrize("case_variant", [False, True])
async def test_mask_record_names_only_the_actual_source_and_detector_channels(api, screened, case_variant):
    import hashlib
    import json
    import zlib

    from sherloc_pipeline.services.reference_import import digest

    # The axis query sorts this additional row first. Identify the source
    # independently by which intensity vector reached the comparison.
    with get_session_factory(screened).begin() as session:
        first = session.get(SpectrumORM, synthetic_id(9000, 0, "R1"))
        # Spectrum keys are strings. Distinct rows can have the same UUID
        # when parsed without regard to the case of the stored characters.
        second_id = first.id.upper() if case_variant else "00000000-0000-4000-8000-000000000002"
        other = SpectrumORM(
            id=second_id, scan_point_id=first.scan_point_id,
            region="R1", spectrum_type=first.spectrum_type, processing_level="derived",
            intensities=zlib.compress(np.full(2148, 40, dtype="<f4").tobytes()),
        )
        session.add(other)
        session.flush()
        add_mask(session, 0, [414], source=other.id)
        session.flush()
        sources = {}
        for sp in (first, other):
            stored = session.query(CosmicRayMaskORM).filter_by(
                spectrum_id=sp.id, method=MASK_METHOD,
            ).one().to_pydantic()
            sources[sp.processing_level] = (
                hashlib.sha256(zlib.decompress(sp.intensities)).hexdigest(), stored,
            )
    async with api() as client:
        body = point_request()
        signal = await result(client, body)
        row = await result(client, fit_request(body, "hydration", signal))
    level = "derived" if np.ptp(signal["y"]) == 0 else "dark_subtracted"
    fingerprint, mask = sources[level]
    record = row["fit"]["provenance"]["hydration_mask"]
    assert record == {
        "method": MASK_METHOD, "settings_sha256": "a" * 64, "channel_indices": mask.channel_indices,
        "row_sha256": digest(mask.model_dump(mode="json", exclude_none=True)),
        "source_spectrum": {
            "point_index": 0, "region": "R1", "spectrum_type": "dark_subtracted",
            "processing_level": level, "intensity_sha256": fingerprint,
        },
    }
    assert all(str(k) not in json.dumps(record) for k in (mask.id, mask.spectrum_id, SCAN))
    assert row["provenance"] == signal["provenance"]
    assert f"{mask.n_flagged} channel" in row["fit"]["hydration_batch_check"]["screening_note"]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["identity", "settings", "channels", "empty", "deleted"])
async def test_changing_only_the_mask_invalidates_a_reviewed_result(api, screened, change):
    from tests.unit.web.test_compare import EXPORT, resolved_export

    async with api() as client:
        body = point_request()
        signal = await result(client, body)
        request = fit_request(body, "hydration", signal)
        export, rows = await resolved_export(client, [request])
        with get_session_factory(screened).begin() as session:
            mask = session.query(CosmicRayMaskORM).filter_by(
                spectrum_id=synthetic_id(9000, 0, "R1"), method=MASK_METHOD,
            ).one()
            if change == "identity":
                mask.id = synthetic_id(9000, "replacement")
            elif change == "settings":
                mask.model_sha256 = "b" * 64
            elif change == "deleted":
                session.delete(mask)
            else:
                mask.channel_indices = [] if change == "empty" else [411, 412]
                mask.n_flagged = len(mask.channel_indices)
        updated = await result(client, request)
        assert signal == await result(client, body)
        for key in ("native_digest", "source_digest", "signal_digest", "x", "y"):
            assert updated[key] == rows[0][key] == signal[key]
        assert updated["result_digest"] != rows[0]["result_digest"]
        if change in ("identity", "settings"):
            assert updated["fit_y"] == rows[0]["fit_y"]
        if change == "empty":
            assert updated["fit"]["provenance"]["hydration_mask"]["channel_indices"] == []
        if change == "deleted":
            assert "hydration_mask" not in updated["fit"]["provenance"]
        stale = await client.post(EXPORT, json=export)
    assert stale.status_code == 409
    assert stale.json()["detail"] == "Result changed. Refresh the selection."


@pytest.mark.asyncio
async def test_disabled_screening_and_other_domains_have_no_mask_evidence(
    api, screened, fake_config, monkeypatch
):
    fake_config.fitting["hydration_mask"]["enabled"] = False
    body = point_request()
    async with api() as client:
        signal = await result(client, body)
        disabled = await result(client, fit_request(body, "hydration", signal))
        assert "hydration_mask" not in disabled["fit"]["provenance"]
        assert "not screened" in disabled["fit"]["hydration_batch_check"]["screening_note"]
        fake_config.fitting["hydration_mask"]["enabled"] = True
        original = processing.InteractiveSteps.fit

        def verify_domain(steps, body):
            assert body.hydration_masked_positions is None
            return original(steps, body)

        monkeypatch.setattr(processing.InteractiveSteps, "fit", verify_domain)
        for domain in ("minerals", "organics"):
            row = await result(client, fit_request(body, domain, signal))
            assert "hydration_mask" not in row["fit"]["provenance"]


@pytest.mark.asyncio
async def test_screened_range_outside_axis_has_no_interval(api, screened):
    async with api() as client:
        body = point_request()
        signal = await result(client, body)
        request = fit_request(body, "hydration", signal)
        upper = max(signal["x"])
        request["recipe"]["fitting"]["wavenumber_range"] = [upper + 1, upper + 100]
        response = await result(client, request)
    fit = response["fit"]
    assert fit["status"] == "empty" and fit["interval_indices"] is None
    assert fit["hydration_batch_check"]["outcome"] == "not_measured"
    assert not {"fit_line", "fit_y", "residual"}.intersection(response)


@pytest.mark.asyncio
async def test_averages_never_inherit_a_contributors_hydration_mask(api, screened):
    from tests.unit.web.test_compare_averages import average_request
    from tests.unit.web.test_compare_groups import group_request

    selections = [
        average_request(), average_request([0]), average_request([0, 1, 2], method="median"),
        group_request(), group_request(option="scan_averages"),
    ]
    async with api() as client:
        originals = []
        for body in selections:
            signal = await result(client, body)
            request = fit_request(body, "hydration", signal)
            answer = await client.post(ROW, json=request)
            assert answer.status_code == 200
            fit = answer.json()["fit"]
            assert "hydration_mask" not in fit["provenance"]
            assert fit["hydration_batch_check"]["screening_note"] == (
                "O-H bands are not screened for cosmic rays."
            )
            originals.append((request, answer.content))
        with get_session_factory(screened).begin() as session:
            session.query(CosmicRayMaskORM).filter_by(method=MASK_METHOD).delete()
        for request, content in originals:
            assert (await client.post(ROW, json=request)).content == content


@pytest.mark.asyncio
async def test_mask_and_signal_are_read_in_the_same_snapshot(api, screened):
    import sqlite3
    from contextlib import closing
    from sqlalchemy import event

    body = point_request()
    async with api() as client:
        signal = await result(client, body)
        request = fit_request(body, "hydration", signal)
        prior = await result(client, request)
        changed = []

        @event.listens_for(screened, "after_cursor_execute")
        def replace_mask(conn, cursor, sql, params, context, many):
            if changed or "FROM spectra" not in sql or "spectra.intensities" not in sql:
                return
            # A separate writer commits after the spectrum read and before
            # the mask read. Only the next request should see the new mask.
            with closing(sqlite3.connect(screened.url.database)) as writer:
                with writer:
                    changed.append(writer.execute(
                        "UPDATE cosmic_ray_masks SET channel_indices='[423]', n_flagged=1 "
                        "WHERE spectrum_id=? AND method=?", (synthetic_id(9000, 0, "R1"), MASK_METHOD),
                    ).rowcount)

        try:
            concurrent = await result(client, request)
        finally:
            event.remove(screened, "after_cursor_execute", replace_mask)
        refreshed = await result(client, request)
    assert changed == [1]
    assert concurrent == prior
    assert refreshed["fit"]["provenance"]["hydration_mask"]["channel_indices"] == [423]
    assert refreshed["result_digest"] != prior["result_digest"]


@pytest.mark.asyncio
async def test_out_of_window_channel_refuses_the_fit_with_the_workbench_reason(api, screened):
    with get_session_factory(screened).begin() as session:
        add_mask(session, 2, [60])
    async with api() as client:
        body = point_request(index=2)
        signal = await result(client, body)
        request = fit_request(body, "hydration", signal)
        invalid = await client.post(ROW, json=request)
        workbench = await client.post("/api/process/fit", json={
            "wavenumber": signal["x"], "intensity": signal["y"],
            "hydration_masked_positions": [8],
            "params": {"fitting": request["recipe"]["fitting"]},
        })
    assert invalid.status_code == 422 and workbench.status_code == 400
    assert invalid.json()["detail"] == workbench.json()["detail"]
    assert "screening window" in invalid.json()["detail"]


@pytest.mark.asyncio
async def test_absent_mask_table_leaves_the_fit_unscreened(api, screened):
    with screened.begin() as conn:
        conn.exec_driver_sql("DROP TABLE cosmic_ray_masks")
    async with api() as client:
        body = point_request()
        signal = await result(client, body)
        fit = (await result(client, fit_request(body, "hydration", signal)))["fit"]
    assert "hydration_mask" not in fit["provenance"]
    assert "not screened" in fit["hydration_batch_check"]["screening_note"]


@pytest.mark.asyncio
async def test_public_normalized_product_cannot_use_a_mask_on_another_representation(api, screened):
    import zlib
    from sherloc_pipeline.core.calibration import calculate_loupe_wavelength_wavenumber
    from sherloc_pipeline.database.models import ScanORM

    wave, _ = calculate_loupe_wavelength_wavenumber(2148)
    with get_session_factory(screened).begin() as session:
        session.get(ScanORM, SCAN).data_source = "pds4"
        parent = session.get(SpectrumORM, synthetic_id(9000, 0, "R1"))
        session.add(SpectrumORM(
            id=synthetic_id(9000, 0, "normalized"), scan_point_id=parent.scan_point_id,
            region="R1", spectrum_type="laser_normalized", processing_level="laser_normalized",
            intensities=parent.intensities, wavelengths=zlib.compress(wave.astype("f4").tobytes()),
            wavelength_source="pds_embedded",
        ))
    async with api(mode="public") as client:
        body = point_request()
        signal = await result(client, body)
        row = await result(client, fit_request(body, "hydration", signal))
        assert "hydration_mask" not in row["fit"]["provenance"]
        assert "not screened" in row["fit"]["hydration_batch_check"]["screening_note"]
        assert (await client.post(ROW, json=point_request(sol=9001))).status_code == 403


@pytest.mark.asyncio
async def test_screened_point_never_returns_an_unlabeled_fit_if_the_batch_check_fails(
    api, screened, fake_config
):
    # An invalid storage floor leaves the numerical fit available, but
    # prevents the batch check from evaluating the fitted components.
    fake_config.fitting["store_min_snr"] = -1
    async with api() as client:
        for i in (0, 1, 2):
            body = point_request(index=i)
            signal = await result(client, body)
            answer = await client.post(ROW, json=fit_request(body, "hydration", signal))
            if i == 2:  # Existing behavior on the unscreened path.
                assert answer.status_code == 200
                assert answer.json()["fit"]["hydration_batch_check"] is None
            else:
                assert answer.status_code == 422
                assert answer.json()["detail"] == "O-H batch decision unavailable for this screened fit."


@pytest.mark.asyncio
@pytest.mark.parametrize("remove", [False, True])
async def test_changed_mask_invalidates_export_even_when_the_new_fit_fails(api, screened, remove):
    from tests.unit.web.test_compare import EXPORT, resolved_export

    async with api() as client:
        body = point_request(index=2)
        signal = await result(client, body)
        channels = [c for c, x in zip(signal["channel_indices"], signal["x"]) if 2800 <= x <= 3900]
        with get_session_factory(screened).begin() as session:
            record = add_mask(session, 2, channels)
            key = record.id

        # No fit is attempted until the channels become available. The
        # chosen upper width is then below the optimizer's starting width.
        request = fit_request(body, "hydration", signal)
        request["recipe"]["fitting"]["fwhm_bounds"] = [12, 25]
        export, rows = await resolved_export(client, [request])
        assert rows[0]["fit"]["status"] == "empty"
        with get_session_factory(screened).begin() as session:
            record = session.get(CosmicRayMaskORM, key)
            if remove:
                session.delete(record)
            else:
                record.channel_indices, record.n_flagged = [], 0
        refreshed, rows = await resolved_export(client, [request])
        assert rows[0]["fit"]["status"] == "failed"
        assert (await client.post(EXPORT, json=refreshed)).status_code == 422
        stale = await client.post(EXPORT, json=export)
        assert stale.status_code == 409
        assert stale.json()["detail"] == "Result changed. Refresh the selection."


@pytest.mark.asyncio
@pytest.mark.parametrize("channels", [[60], [402, 401]], ids=["outside the window", "unreadable"])
@pytest.mark.parametrize("order", ["fit", "fit, signal", "signal, fit", "minerals, fit"])
async def test_refused_replacement_mask_asks_for_a_refresh_at_proof_and_download(
    api, screened, channels, order,
):
    from tests.unit.web.test_compare import EXPORT, resolved_export

    async with api() as client:
        body = point_request()
        signal = await result(client, body)
        kinds = {
            "fit": fit_request(body, "hydration", signal), "signal": body,
            "minerals": fit_request(body, "minerals", signal),
        }
        requests = [{**copy.deepcopy(kinds[k]), "row_id": k} for k in order.split(", ")]
        export, _ = await resolved_export(client, requests)
        proof = await client.post(EXPORT, json=export)
        assert proof.status_code == 200
        with get_session_factory(screened).begin() as session:
            mask = session.query(CosmicRayMaskORM).filter_by(
                spectrum_id=synthetic_id(9000, 0, "R1"), method=MASK_METHOD,
            ).one()
            mask.channel_indices, mask.n_flagged = channels, len(channels)
        # Refreshing the row names the reason. The export only says to refresh.
        assert (await client.post(ROW, json=kinds["fit"])).status_code == 422
        download = {**export, "mode": "download", "expected_proof_digest": proof.json()["proof_digest"]}
        for request in (export, download):
            stale = await client.post(EXPORT, json=request)
            assert stale.status_code == 409
            assert stale.json()["detail"] == "Result changed. Refresh the selection."


@pytest.mark.asyncio
async def test_failed_export_still_requires_a_retry_outside_point_hydration(api, screened):
    from tests.unit.web.test_compare import EXPORT, resolved_export
    from tests.unit.web.test_compare_averages import average_request

    async with api() as client:
        for body, domain in [(point_request(), "minerals"), (average_request([2]), "hydration")]:
            signal = await result(client, body)
            request = fit_request(body, domain, signal)
            request["recipe"]["fitting"]["fwhm_bounds"] = [12, 25]
            export, rows = await resolved_export(client, [request])
            assert rows[0]["fit"]["status"] == "failed"
            export["rows"][0]["result_digest"] = signal["result_digest"]
            response = await client.post(EXPORT, json=export)
            assert response.status_code == 422
            assert response.json()["detail"] == "Retry or cancel the failed fit before export."
