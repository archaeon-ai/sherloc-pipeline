"""Who may download a comparison, how often, and what a disabled or failing one answers."""

import asyncio
import io
import threading
import time
import zipfile
import zlib
from unittest.mock import Mock

import numpy as np
import pytest

from sherloc_pipeline.core.calibration import calculate_loupe_wavelength_wavenumber
from sherloc_pipeline.database.connection import get_session_factory
from sherloc_pipeline.database.models import ScanORM, SpectrumORM
from sherloc_pipeline.models.comparison import Account
from sherloc_pipeline.services import comparison_export
from sherloc_pipeline.web.app import PUBLIC_PROCESS_RATE_LIMIT
from sherloc_pipeline.web.routes import compare
from tests.unit.web.synthetic_scans import synthetic_id
from tests.unit.web.test_compare import (
    DETAIL,
    EXPORT,
    PRIVATE,
    ROW,
    SCAN,
    api as api,
    database as database,
    enforce_reads as enforce_reads,
    point_request,
    resolved_export,
    reviewed_download,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("auth", ["dev", "auth0"])
async def test_disabled_answers_404_before_sign_in_and_before_reading_a_body(api, auth):
    async def chunks():
        for _ in range(3):
            yield b"x" * 200 * 1024

    async with api(enabled=False, auth=auth) as client:
        for response in (
            await client.get(DETAIL),
            await client.post(ROW, content=b"{not json"),
            await client.post(EXPORT, content=chunks()),
        ):
            assert response.status_code == 404
            assert response.headers["Cache-Control"] == PRIVATE


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["internal", "public"])
async def test_disabled_answers_404_before_size_method_and_origin_checks(api, mode):
    preflight = {"Origin": "https://example.com", "Access-Control-Request-Method": "POST"}
    async with api(enabled=False, mode=mode) as client:
        for response in (
            await client.post(EXPORT, content=b"x" * (256 * 1024 + 1)),
            await client.head(EXPORT),
            await client.put(EXPORT),
            await client.options(EXPORT, headers=preflight),
        ):
            assert response.status_code == 404
            assert response.headers["Cache-Control"] == PRIVATE


@pytest.fixture
def archive_scan(database):
    """Give one invented scan the form of an archive product, visible in public mode."""
    wavelength, _ = calculate_loupe_wavelength_wavenumber(2148)
    axis = zlib.compress(np.asarray(wavelength, dtype="f4").tobytes())
    with get_session_factory(database).begin() as session:
        scan = session.get(ScanORM, SCAN)
        scan.data_source = "pds4"
        scan.parent_scan_id = synthetic_id(9001)
        scan.processing_error = "withheld processing note"
        for index in (0, 4):
            spectrum = session.get(SpectrumORM, synthetic_id(9000, index, "R1"))
            spectrum.spectrum_type = spectrum.processing_level = "laser_normalized"
            spectrum.wavelength_source = "pds_embedded"
            spectrum.wavelengths = axis


@pytest.mark.asyncio
async def test_public_download_holds_no_withheld_field(api, archive_scan, enforce_reads):
    async with api(mode="public") as client:
        body, _ = await resolved_export(client, [point_request(), point_request(index=4, row_id="r2")])
        proof, archive = await reviewed_download(client, body)
    assert proof["account"]["tier"] == "public"
    with zipfile.ZipFile(io.BytesIO(archive)) as files:
        content = b"".join(files.read(name) for name in files.namelist())
    for withheld in (b"withheld processing note", synthetic_id(9001).encode()):
        assert withheld not in content


@pytest.mark.asyncio
async def test_public_limit_counts_every_row_of_an_export(api, archive_scan):
    async with api(mode="public") as client:
        body, _ = await resolved_export(client, [point_request(), point_request(index=4, row_id="r2")])
        # Two row requests are spent. Leave room for one more, not for two.
        for _ in range(PUBLIC_PROCESS_RATE_LIMIT - 3):
            await client.post(ROW, json={**point_request(), "source": {
                "kind": "point", "id": synthetic_id(9999), "point_index": 0}})
        refused = await client.post(EXPORT, json=body)
        assert refused.status_code == 429
        assert int(refused.headers["Retry-After"]) >= 1
        assert (await client.post(ROW, json=point_request())).status_code == 200
        assert (await client.post(ROW, json=point_request())).status_code == 429


@pytest.mark.asyncio
async def test_processing_and_comparison_share_one_public_budget(api, archive_scan):
    async with api(mode="public") as client:
        for _ in range(PUBLIC_PROCESS_RATE_LIMIT - 1):
            assert (await client.post("/api/process/no-such-step")).status_code != 429
        assert (await client.post(ROW, json=point_request())).status_code == 200
        assert (await client.post(ROW, json=point_request())).status_code == 429
        assert (await client.post("/api/process/no-such-step")).status_code == 429


@pytest.mark.asyncio
async def test_unreadable_stored_samples_give_no_processing_error(api, archive_scan, database):
    async with api(mode="public") as client:
        body, _ = await resolved_export(client, [point_request()])
        with get_session_factory(database).begin() as session:
            session.get(SpectrumORM, synthetic_id(9000, 0, "R1")).wavelengths = b"corrupt"
        average = {**point_request(), "source": {
            "kind": "scan", "id": SCAN, "average": {"method": "mean"}}}
        for response in (
            await client.post(ROW, json=point_request()),
            await client.post(ROW, json=average),
            await client.post(EXPORT, json=body),
        ):
            assert response.status_code == 422
            assert response.json()["detail"] == "Invalid native samples or metadata for this selection"


@pytest.mark.asyncio
async def test_a_proof_of_one_account_does_not_release_a_download_to_another(api, monkeypatch):
    async with api() as client:
        body, _ = await resolved_export(client, [point_request()])
        proof = (await client.post(EXPORT, json=body)).json()
        body.update(mode="download", expected_proof_digest=proof["proof_digest"])
        monkeypatch.setattr(
            compare,
            "verified_account",
            lambda request, claims: Account(
                provider="dev", subject="another-account", tier="team", synthetic=True
            ),
        )
        response = await client.post(EXPORT, json=body)
        assert response.status_code == 409
        assert "account changed" in response.text


@pytest.mark.asyncio
async def test_a_failed_figure_leaves_the_renderer_free(api, monkeypatch):
    def fail(*args, **kwargs):
        raise comparison_export.RenderUnavailable("Figure renderer unavailable")

    async with api() as client:
        body, _ = await resolved_export(client, [point_request()])
        with monkeypatch.context() as patch:
            patch.setattr(comparison_export, "render", fail)
            for _ in range(2):
                assert (await client.post(EXPORT, json=body)).status_code == 503
        assert (await client.post(EXPORT, json=body)).status_code == 200


@pytest.mark.asyncio
async def test_one_figure_at_a_time(api, monkeypatch):
    started, release = threading.Event(), threading.Event()
    render = comparison_export.render

    def held(*args, **kwargs):
        started.set()
        assert release.wait(30)
        return render(*args, **kwargs)

    async with api() as client:
        body, _ = await resolved_export(client, [point_request()])
        with monkeypatch.context() as patch:
            patch.setattr(comparison_export, "render", held)
            first = asyncio.create_task(client.post(EXPORT, json=body))
            try:
                assert await asyncio.to_thread(started.wait, 30)
                busy = await client.post(EXPORT, json=body)
            finally:
                release.set()
            assert (await first).status_code == 200
        assert busy.status_code == 429
        assert busy.headers["Retry-After"] == "2"
        assert (await client.post(EXPORT, json=body)).status_code == 200


def slow_rows(monkeypatch, seconds):
    resolve = compare.resolve_row

    def slow(*args):
        time.sleep(seconds)
        return resolve(*args)

    monkeypatch.setattr(compare, "resolve_row", slow)


@pytest.mark.asyncio
async def test_rows_that_together_pass_the_deadline_end_the_job(api, monkeypatch):
    async with api() as client:
        body, _ = await resolved_export(client, [point_request(), point_request(index=3, row_id="b")])
        with monkeypatch.context() as patch:
            slow_rows(patch, 0.6)
            patch.setattr(comparison_export, "RENDER_SECONDS", 1.0)
            renderer = Mock(side_effect=AssertionError("No time was left to draw"))
            patch.setattr(comparison_export, "run_renderer", renderer)
            late = await client.post(EXPORT, json=body)
        assert late.status_code == 503
        assert late.json()["detail"] == "Rendering exceeded 60 seconds"
        renderer.assert_not_called()
        assert (await client.post(EXPORT, json=body)).status_code == 200


@pytest.mark.asyncio
async def test_the_renderer_gets_only_the_time_that_is_left(api, monkeypatch):
    waits = []
    attach = comparison_export.RenderJob.attach

    def watch(job, child):
        if child is not None:
            communicate = child.communicate

            def timed(*args, timeout=None):
                waits.append(timeout)
                return communicate(*args, timeout=timeout)

            child.communicate = timed
        attach(job, child)

    async with api() as client:
        body, _ = await resolved_export(client, [point_request()])
        slow_rows(monkeypatch, 0.5)
        monkeypatch.setattr(comparison_export.RenderJob, "attach", watch)
        assert (await client.post(EXPORT, json=body)).status_code == 200
    assert len(waits) == 1 and 0 < waits[0] <= comparison_export.RENDER_SECONDS - 0.5


@pytest.mark.asyncio
async def test_a_job_past_its_deadline_builds_no_archive(api, monkeypatch):
    render = comparison_export.render

    def slow(*args):
        proof = render(*args)
        monkeypatch.setattr(comparison_export.time, "monotonic", lambda: 1e12)
        return proof

    async with api() as client:
        body, _ = await resolved_export(client, [point_request()])
        with monkeypatch.context() as patch:
            patch.setattr(comparison_export, "render", slow)
            build = Mock(side_effect=AssertionError("No time was left to build"))
            patch.setattr(comparison_export, "bundle", build)
            late = await client.post(EXPORT, json=body)
        assert late.status_code == 503
        build.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["proof", "download"])
async def test_a_deadline_that_passes_in_the_last_step_answers_no_result(api, monkeypatch, mode):
    # The last step of a proof writes the metadata, that of a download the last figure.
    owner, step = {
        "proof": (comparison_export, "record"),
        "download": (zipfile.ZipFile, "writestr"),
    }[mode]
    run = getattr(owner, step)
    async with api() as client:
        body, _ = await resolved_export(client, [point_request()])
        if mode == "download":
            proof = (await client.post(EXPORT, json=body)).json()
            body |= {"mode": mode, "expected_proof_digest": proof["proof_digest"]}
        with monkeypatch.context() as patch:

            def last(*args):
                result = run(*args)
                if mode == "proof" or args[1].startswith("figure."):
                    patch.setattr(comparison_export.RenderJob, "seconds_left", lambda job: -1)
                return result

            patch.setattr(owner, step, last)
            late = await client.post(EXPORT, json=body)
        assert late.status_code == 503
        assert late.json()["detail"] == "Rendering exceeded 60 seconds"
        assert (await client.post(EXPORT, json=body)).status_code == 200
