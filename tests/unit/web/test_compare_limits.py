"""Who may download a comparison, how often, and what a disabled or failing one answers."""

import io
import zipfile
import zlib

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
