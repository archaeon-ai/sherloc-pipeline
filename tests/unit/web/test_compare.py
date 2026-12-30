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


EXPORT = "/api/compare/export"


async def resolved_export(client, requests):
    results = []
    rows = []
    for body in requests:
        response = await client.post(ROW, json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        results.append(result)
        rows.append(
            {
                "request": {**body, "expected_source_digest": result["source_digest"]},
                "result_digest": result["result_digest"],
            }
        )
    return {
        "revision": 3,
        "mode": "proof",
        "display": {"active_id": rows[0]["request"]["row_id"]},
        "rows": rows,
        "outputs": [{"format": "svg"}],
    }, results


async def reviewed_download(client, body):
    review = await client.post(EXPORT, json=body)
    assert review.status_code == 200, review.text
    assert review.headers["Cache-Control"] == PRIVATE
    proof = review.json()
    response = await client.post(
        EXPORT,
        json={
            **body,
            "mode": "download",
            "expected_proof_digest": proof["proof_digest"],
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == PRIVATE
    assert response.headers["Content-Type"] == "application/zip"
    assert "attachment" in response.headers["Content-Disposition"]
    return proof, response.content


def check_svg_vertices(svg, metadata, samples):
    """Compare all samples in view after mapping data to physical printer points."""
    import re
    from xml.etree import ElementTree

    import numpy as np

    figure = ElementTree.fromstring(svg)
    display = metadata.display
    page = display.page
    lft, bottom, right, top = page.margins_lbrt_mm
    width, height = page.width_mm - lft - right, page.height_mm - bottom - top
    x0, x1 = display.axes.x.limits
    y0, y1 = display.axes.y.limits
    assert figure.find(".//{*}image") is None
    assert figure.find(".//{*}text") is not None
    for key in display.order:
        path = figure.find(f".//*[@id='{key}-signal']/{{*}}path")
        assert path is not None and path.get("clip-path")
        xy = np.asarray(
            re.findall(r"[ML]\s*([-+.e0-9]+)\s+([-+.e0-9]+)", path.attrib["d"]), dtype=float
        )
        x, y = np.array(
            [(float(s["x"]), float(s["plot_y"])) for s in samples if s["node_id"] == key]
        ).T
        frame = np.array([lft, top, width, height]) * 72 / 25.4
        inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        expected = np.column_stack(
            (
                frame[0] + (x[inside] - x0) * frame[2] / (x1 - x0),
                frame[1] + (y1 - y[inside]) * frame[3] / (y1 - y0),
            )
        )
        visible = (
            (xy[:, 0] >= frame[0] - 1e-6)
            & (xy[:, 0] <= frame[0] + frame[2] + 1e-6)
            & (xy[:, 1] >= frame[1] - 1e-6)
            & (xy[:, 1] <= frame[1] + frame[3] + 1e-6)
        )
        assert inside.sum() > 0
        np.testing.assert_allclose(xy[visible], expected, rtol=0, atol=1e-6)


@pytest.mark.asyncio
async def test_two_points_download_replays_every_native_vertex_and_account(api, enforce_reads):
    import base64
    import csv
    import hashlib
    import io
    import zipfile
    from datetime import datetime

    from sherloc_pipeline.models.comparison import CSV_FIELDS, FORMAT, Comparison

    async with api() as client:
        body, results = await resolved_export(
            client, [point_request(), point_request(index=4, row_id="r2")]
        )
        proof, content = await reviewed_download(client, body)
    with zipfile.ZipFile(io.BytesIO(content)) as bundle:
        assert set(bundle.namelist()) == {"metadata.json", "spectra.csv", "figure.svg"}
        svg = bundle.read("figure.svg")
        assert base64.b64decode(proof["preview_svg"]) == svg
        csv_data = bundle.read("spectra.csv")
        metadata = Comparison.model_validate_json(bundle.read("metadata.json"))
    assert metadata.display.model_dump() == proof["display"]
    assert (
        metadata.account.model_dump()
        == proof["account"]
        == {
            "provider": "dev",
            "subject": "localhost-dev",
            "tier": "team",
            "synthetic": True,
        }
    )
    assert b"localhost-dev" not in svg
    assert "Synthetic" in svg.decode()
    assert metadata.schema_version == FORMAT and metadata.notes.synthetic
    assert (
        datetime.fromisoformat(metadata.analysis_started_utc)
        <= datetime.fromisoformat(metadata.analysis_completed_utc)
        <= datetime.fromisoformat(metadata.created_utc)
    )
    assert metadata.csv.sha256 == hashlib.sha256(csv_data).hexdigest()
    assert csv_data.count(b"\r\n") == metadata.csv.rows + 1
    samples = list(csv.DictReader(io.StringIO(csv_data.decode())))
    assert list(samples[0]) == CSV_FIELDS
    assert len(samples) == metadata.csv.rows == sum(len(row["x"]) for row in results)
    for i, (n, style, result) in enumerate(
        zip(metadata.nodes, metadata.display.rows, results, strict=True)
    ):
        assert n.id == result["row_id"] == style.id
        assert n.source["identity"] == {
            "scan_name": "synthetic_detail_1",
            "sol": 9000,
            "point_index": 4 * i,
        }
        assert n.source["provenance"] == result["provenance"]
        assert not n.parents and n.level == "norm" and n.fit is None
        assert [s.model_dump() for s in n.steps] == result["steps"]
        assert style.color == ("#0072B2", "#D55E00")[i]
        assert style.offset > 0 if i == 0 else style.offset == 0
        records = [s for s in samples if s["node_id"] == n.id]
        for j, sample in enumerate(records):
            assert sample["schema_version"] == FORMAT
            assert int(sample["index"]) == j
            assert int(sample["channel"]) == result["channel_indices"][j]
            assert float(sample["x"]) == float(sample["raman_shift_cm_1"]) == result["x"][j]
            assert float(sample["wavelength_nm"]) == result["wavelength"][j]
            assert float(sample["input_y"]) == float(sample["y"]) == result["y"][j]
            assert float(sample["plot_y"]) == result["y"][j] + style.offset
            assert sample["fit_y"] == sample["baseline"] == sample["plot_fit_y"] == ""
    check_svg_vertices(svg, metadata, samples)


@pytest.mark.asyncio
async def test_export_rechecks_every_source_and_rejects_duplicates(api, database):
    async with api() as client:
        body, _ = await resolved_export(
            client, [point_request(), point_request(index=4, row_id="r2")]
        )
        for change in [
            {"rows": [body["rows"][0]] * 2},
            {"display": {"active_id": "unknown"}},
            {"subject": "example"},
            {"mode": "download"},
            {"rows": []},
        ]:
            assert (await client.post(EXPORT, json={**body, **change})).status_code == 422
        fingerprint = body["rows"][0]["result_digest"]
        body["rows"][0]["result_digest"] = "a" * 64
        assert (await client.post(EXPORT, json=body)).status_code == 409
        body["rows"][0]["result_digest"] = fingerprint
        proof = await client.post(EXPORT, json=body)
        assert proof.status_code == 200
        body.update(mode="download", expected_proof_digest=proof.json()["proof_digest"])
        assert (await client.post(EXPORT, json={**body, "revision": 4})).status_code == 409
        with get_session_factory(database).begin() as session:
            session.get(ScanPointORM, synthetic_id(9000, 4)).photodiode_mean = 600
        changed = await client.post(EXPORT, json=body)
        assert changed.status_code == 409
        assert changed.headers["Cache-Control"] == PRIVATE
        assert "Source changed" in changed.text
    async with api(mode="public") as client:
        assert (await client.post(EXPORT, json=body)).status_code == 403
    async with api(auth="auth0") as client:
        assert (await client.post(EXPORT, json=body)).status_code == 401
    async with api(enabled=False) as client:
        assert (await client.post(EXPORT, json=body)).status_code == 404


@pytest.mark.asyncio
async def test_ten_points_retain_their_styles_when_moved(api, enforce_reads):
    import csv
    import io
    import zipfile

    from sherloc_pipeline.models.comparison import Comparison

    async with api() as client:
        requests = [
            point_request(sol, index, row_id=f"r{i}")
            for i, (sol, index) in enumerate(
                (sol, point) for sol in (9000, 9010) for point in (0, 2, 4, 6, 9)
            )
        ]
        body, _ = await resolved_export(client, requests)
        body["rows"].reverse()
        slots = {f"r{i}": i for i in range(10)}
        body["display"]["palette_slots"] = {**slots, "r9": 0}
        assert (await client.post(EXPORT, json=body)).status_code == 422
        body["display"]["palette_slots"] = slots
        proof, archive = await reviewed_download(client, body)
        assert proof["display"]["order"] == [f"r{i}" for i in reversed(range(10))]
        for i, style in enumerate(reversed(proof["display"]["rows"])):
            assert style["palette_slot"] == i
            assert style["color"] == ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000"][i % 5]
            assert style["line"] == ("solid" if i < 5 else "longdash")
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            metadata = Comparison.model_validate_json(bundle.read("metadata.json"))
            samples = list(csv.DictReader(io.StringIO(bundle.read("spectra.csv").decode())))
            check_svg_vertices(bundle.read("figure.svg"), metadata, samples)
