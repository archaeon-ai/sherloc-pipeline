"""Read-only selection and replay of synthetic spectra in the authorized tier."""

import json
import sqlite3
from contextlib import asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError
from sqlalchemy import event

from sherloc_pipeline.database.connection import create_all_tables, get_engine, get_session_factory
from sherloc_pipeline.database.models import ScanORM, ScanPointORM
from sherloc_pipeline.models.feature_policy import FeaturePolicy
from sherloc_pipeline.web.app import create_app
from sherloc_pipeline.web.auth import _reset_validator_for_tests
from tests.unit.web.synthetic_scans import add_synthetic_scans, synthetic_id

SCAN = synthetic_id(9000)
DETAIL = f"/api/compare/scans/{SCAN}"
PRIVATE = "private, no-store"


@pytest.fixture
def database(tmp_path):
    engine = get_engine(tmp_path / "synthetic.db")
    create_all_tables(engine)
    with get_session_factory(engine).begin() as session:
        add_synthetic_scans(session)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def api(database, fake_config, monkeypatch):
    @asynccontextmanager
    async def open_client(enabled=True, mode="internal", auth="dev"):
        monkeypatch.setenv("SHERLOC_AUTH_MODE", auth)
        monkeypatch.setenv("SHERLOC_ACCESS_MODE", mode)
        monkeypatch.delenv("PHASE_TIER", raising=False)
        if enabled is None:
            monkeypatch.delenv("SHERLOC_FEATURE_POLICY", raising=False)
        else:
            monkeypatch.setenv(
                "SHERLOC_FEATURE_POLICY", json.dumps({"comparison_enabled": enabled})
            )
        _reset_validator_for_tests()
        app = create_app(engine=database, config=fake_config, access_mode=mode)
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
                yield ac
        finally:
            app.state.job_queue.shutdown()
            app.state.map_executor.shutdown(wait=False)
            _reset_validator_for_tests()

    return open_client


@pytest.fixture
def enforce_reads(database, monkeypatch):
    """Fail on any database mutation, even one rolled back on response."""

    def forbidden(*args, **kwargs):
        pytest.fail("Comparison must not resolve display coordinates or probe images")

    for path in ("core.coordinates", "web.routes.scans", "web.routes.map"):
        monkeypatch.setattr(f"sherloc_pipeline.{path}.resolve_display_coordinates", forbidden)
    monkeypatch.setattr("sherloc_pipeline.web.routes.scans.select_served_aci", forbidden)
    writes = []

    def authorize(action, *args):
        if action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE):
            writes.append(action)
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    @event.listens_for(database, "checkout")
    def guard(conn, record, proxy):
        conn.set_authorizer(authorize)

    yield
    assert not writes
    with database.connect() as conn:
        assert conn.exec_driver_sql("PRAGMA query_only").scalar() == 0


def test_policy_is_strict_and_off_by_default():
    assert FeaturePolicy().comparison_enabled is False
    assert "comparison_enabled" not in FeaturePolicy().model_dump()
    for value in (1, "true", None):
        with pytest.raises(ValidationError):
            FeaturePolicy(comparison_enabled=value)


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [None, False])
async def test_missing_and_disabled_capabilities_leave_existing_config_intact(api, enabled):
    async with api(enabled) as client:
        config = (await client.get("/api/config")).json()
        assert config["capabilities"] == {"references": False}
        assert not any(
            p.startswith("/api/compare")
            for p in (await client.get("/openapi.json")).json()["paths"]
        )
        response = await client.get(DETAIL)
        assert response.status_code == 404
        assert response.headers["Cache-Control"] == PRIVATE


@pytest.mark.asyncio
async def test_selection_reads_real_ordered_indices_no_image_io(api, enforce_reads):
    async with api() as client:
        assert (await client.get("/api/config")).json()["capabilities"]["comparison"] is True
        response = await client.get(f"/api/compare/scans/{synthetic_id(9012)}")
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == PRIVATE
        result = response.json()
        assert result["n_points"] == 7
        assert [p["point_index"] for p in result["points"]] == [0, 1, 3, 4, 5, 6, 7]
        assert result["scan"]["ml_mask_count"] == 0
        assert "colorized_aci_available" not in result["scan"]
        assert "processing_error" not in result["scan"]
        assert "x_aci_pixel" not in result["points"][0]
        assert (await client.get(f"/api/compare/scans/{synthetic_id(9999)}")).status_code == 404


@pytest.mark.asyncio
async def test_ambiguous_point_index_is_never_resolved_by_first_match(database, api):
    with get_session_factory(database).begin() as session:
        session.get(ScanPointORM, synthetic_id(9000, 1)).point_index = 0
    async with api() as client:
        assert (await client.get(DETAIL)).status_code == 422


@pytest.mark.asyncio
async def test_scan_access_and_session_required(api, database):
    async with api(mode="public") as client:
        response = await client.get(DETAIL)
        assert response.status_code == 403
        assert "Synthetic" not in response.text
        assert response.headers["Cache-Control"] == PRIVATE
    with get_session_factory(database).begin() as session:
        scan = session.get(ScanORM, SCAN)
        scan.data_source = "pds4"
        scan.parent_scan_id = synthetic_id(9001)
        scan.source_scan_ids = [synthetic_id(9002)]
        scan.processing_error = "unavailable asset"
    async with api(mode="public") as client:
        response = await client.get(DETAIL)
        assert response.status_code == 200
        assert response.json()["scan"]["source_scan_ids"] is None
        assert response.json()["scan"]["parent_scan_id"] is None
        assert "unavailable asset" not in response.text
    async with api(auth="auth0") as client:
        response = await client.get(DETAIL)
        assert response.status_code == 401
        assert response.headers["Cache-Control"] == PRIVATE


def point_request(sol=9000, index=0, method="none", row_id="r1"):
    return {
        "row_id": row_id,
        "revision": 1,
        "source": {"kind": "point", "id": synthetic_id(sol), "point_index": index},
        "recipe": {"region": "R1", "despike_method": method, "level": "norm"},
    }


ROW = "/api/compare/row"


@pytest.mark.asyncio
@pytest.mark.parametrize("index,channels", [(0, [160]), (4, []), (7, None)])
async def test_identical_to_workbench_with_stored_masks(api, database, index, channels, request):
    from sherloc_pipeline.database.models import CosmicRayMaskORM

    with get_session_factory(database).begin() as session:
        session.add(
            CosmicRayMaskORM(
                id=synthetic_id(9000, "mask"),
                spectrum_id=synthetic_id(9000, index if channels is not None else 0, "R1"),
                method="ml_synthetic",
                model_sha256="a" * 64,
                tau=0.3,
                channel_indices=channels or [],
                n_flagged=len(channels or []),
            )
        )
    request.getfixturevalue("enforce_reads")
    async with api() as client:
        detail = (await client.get(DETAIL)).json()
        assert detail["scan"]["ml_mask_count"] == 1
        workbench = (
            await client.get(f"/api/spectra/{SCAN}/point/{index}?despike_method=ml")
        ).json()
        response = await client.post(ROW, json=point_request(9000, index, "ml"))
        assert response.status_code == 200, response.text
        assert response.headers["Cache-Control"] == PRIVATE
        result = response.json()
        assert result["x"] == workbench["wavenumber"]
        assert result["y"] == workbench["intensity"]
        assert result["channel_indices"] == workbench["channel_indices"]
        assert result["wavelength"] == workbench["wavelength"]
        assert result["provenance"] == workbench["provenance"]
        assert result["source_digest"] == workbench["provenance"]["source_digest"]
        assert result["selection"]["contributor_indices"] == [index]
        assert result["path"] == (["ML", "norm"] if channels is not None else ["norm"])
        assert bool(result["warnings"]) == (channels is None)
        assert result["steps"][0]["results"]["n_masked_channels"] == len(channels or [])
        laser = result["steps"][-1]["results"]
        assert laser["max_photodiode"] == 1033
        assert laser["factors"][str(index)] == 1033 / (1000 + 3 * index)


@pytest.mark.asyncio
async def test_unavailable_normalization_is_not_labeled_norm(api, database):
    with get_session_factory(database).begin() as session:
        session.get(ScanPointORM, synthetic_id(9000, 0)).photodiode_mean = None
    async with api() as client:
        result = (await client.post(ROW, json=point_request())).json()
        assert result["level"] == "dark"
        assert result["path"] == ["Dark · LN unavailable"]
        assert result["steps"][-1]["results"]["missing_indices"] == [0]


@pytest.mark.asyncio
async def test_point_request_limits_identity_and_recipe(api, enforce_reads):
    async with api() as client:
        body = point_request(9012, 7)
        response = await client.post(ROW, json=body)
        assert response.status_code == 200
        result = response.json()
        assert result["label"].endswith("p7")
        assert (await client.post(ROW, json=point_request(9012, 2))).status_code == 404
        assert (await client.post(ROW, json=point_request(9012, -1))).status_code == 422
        for change in [
            {"row_id": "=SUM(1)"},
            {"revision": True},
            {"source": {**body["source"], "point_index": "0"}},
            {"account": {"subject": "example"}},
            {"y": [5.0]},
            {"recipe": {**body["recipe"], "baseline": {}}},
        ]:
            assert (await client.post(ROW, json={**body, **change})).status_code == 422
        body["expected_source_digest"] = "0" * 64
        assert (await client.post(ROW, json=body)).status_code == 409
        body["expected_source_digest"] = result["source_digest"]
        body.update(row_id="another", revision=2)
        again = (await client.post(ROW, json=body)).json()
        assert again["result_digest"] == result["result_digest"]
        assert again["revision"] == 2

        async def chunks():
            yield b" " * (256 * 1024)
            yield b"{}"

        response = await client.post(ROW, content=chunks())
        assert response.status_code == 413
        assert response.headers["Cache-Control"] == PRIVATE

    async with api(enabled=False) as client:
        assert (await client.post(ROW, json=body)).status_code == 404
    async with api(mode="public") as client:
        assert (await client.post(ROW, json=body)).status_code == 403
