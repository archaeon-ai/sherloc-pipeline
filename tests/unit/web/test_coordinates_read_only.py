"""Resolving scan coordinates never writes to the database.

``GET /api/scans/{id}/points``, ``GET /api/map/layers/{id}`` and
``POST /api/map/fit`` compute the coordinates on every request. These tests use
a database file, because the failures they guard against (a read-only file, two
requests at once) do not exist on the in-memory database of the other tests.
"""

import asyncio
import hashlib
import io
import sqlite3
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from sherloc_pipeline.core.coordinates import resolve_display_coordinates
from sherloc_pipeline.database.connection import (
    get_engine,
    get_session_factory,
    open_database_readonly,
)
from sherloc_pipeline.database.models import MapDisplayCoordinateORM, ScanPointORM
from sherloc_pipeline.web import r2_reader
from sherloc_pipeline.web.app import create_app
from tests.unit.web.conftest import SCAN_UUID, variant_reader

POINTS = ("GET", f"/api/scans/{SCAN_UUID}/points", None)
LAYERS = ("GET", f"/api/map/layers/{SCAN_UUID}", None)
FIT = ("POST", "/api/map/fit", {"scan_id": SCAN_UUID, "domains": ["minerals"]})
ROUTES = pytest.mark.parametrize("call", [POINTS, LAYERS, FIT], ids=["points", "layers", "fit"])


@pytest.fixture()
def database(scanner_workspace_scan, force_r2_mode, monkeypatch, tmp_path):
    """The Loupe scan of ``scanner_workspace_scan`` in a file, with a colorized variant."""
    monkeypatch.setenv("SHERLOC_AUTH_MODE", "dev")
    monkeypatch.setenv("SHERLOC_ACCESS_MODE", "internal")
    for module in ("map", "scans"):
        routes = f"sherloc_pipeline.web.routes.{module}"
        monkeypatch.setattr(f"{routes}.get_working_file", variant_reader)
        monkeypatch.setattr(f"{routes}.colorized_variant_exists", lambda locator: True)
    path = tmp_path / "scans.db"
    source = scanner_workspace_scan.raw_connection()
    target = sqlite3.connect(path)
    source.driver_connection.backup(target)
    target.close()
    source.close()
    return path


async def _request(engine, config, *calls):
    """Send ``calls`` at once; return the responses after any fit job has ended."""
    app = create_app(engine=engine, config=config)
    app.state.event_loop = asyncio.get_running_loop()
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            return await asyncio.gather(
                *(client.request(method, url, json=body) for method, url, body in calls)
            )
    finally:
        await asyncio.to_thread(app.state.map_executor.shutdown, wait=True)
        engine.dispose()


@ROUTES
@pytest.mark.asyncio
async def test_a_read_only_database_is_enough(database, fake_config, call):
    (resp,) = await _request(open_database_readonly(database), fake_config, call)
    assert resp.status_code in (200, 202), resp.text


@pytest.mark.parametrize("calls", [(POINTS, POINTS), (POINTS, LAYERS)], ids=["same", "both"])
@pytest.mark.asyncio
async def test_two_first_opens_at_once_both_succeed(database, fake_config, calls):
    responses = await _request(get_engine(database), fake_config, *calls)
    assert [resp.status_code for resp in responses] == [200, 200]


@ROUTES
@pytest.mark.asyncio
async def test_the_database_file_is_unchanged(database, fake_config, call):
    # The first connection switches the file to WAL mode; let that happen before.
    engine = get_engine(database)
    engine.connect().close()
    engine.dispose()
    before = hashlib.sha256(database.read_bytes()).hexdigest()

    (resp,) = await _request(get_engine(database), fake_config, call)

    assert resp.status_code in (200, 202), resp.text
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before
    assert not database.with_name("scans.db-wal").exists()


@pytest.mark.asyncio
async def test_rows_stored_by_an_earlier_version_are_not_served(database, fake_config):
    engine = get_engine(database)
    with get_session_factory(engine)() as session:
        for point in session.query(ScanPointORM).filter_by(scan_id=SCAN_UUID):
            for colorized in (False, True):
                session.add(
                    MapDisplayCoordinateORM(
                        scan_point_id=point.id,
                        colorized=colorized,
                        aci_x=1.0,
                        aci_y=2.0,
                        transform_method="scanner_calibration",
                        computed_at=datetime.now(timezone.utc),
                    )
                )
        session.commit()

    points, layers = await _request(engine, fake_config, POINTS, LAYERS)

    first = points.json()["points"][0]
    assert (first["x_aci_pixel"], first["y_aci_pixel"]) == pytest.approx((809.0, 664.0))
    assert first["x_aci_pixel_colorized"] not in (None, 1.0)
    first = layers.json()["point_set"]["points"][0]
    assert (first["x"], first["y"]) == pytest.approx((809.0, 664.0))
    assert layers.json()["point_set_colorized"]["points"][0]["x"] != 1.0


def test_changing_a_result_does_not_change_the_next_one(scanner_workspace_scan):
    """The files are kept in memory; what one caller does to its result stays its own."""
    client = MagicMock()
    client.get_object.side_effect = lambda Bucket, Key: {
        "Body": io.BytesIO(variant_reader(Key, Key.rsplit("/", 1)[-1]))
    }
    r2_reader.set_r2_client_for_tests(client, "team")
    try:
        with get_session_factory(scanner_workspace_scan)() as session:
            def resolve():
                return resolve_display_coordinates(
                    session, SCAN_UUID, workspace_reader=r2_reader.get_working_file
                )

            first = resolve()
            expected = [(c.point_index, c.aci_x, c.aci_y) for c in first]
            first[0].aci_x = -1.0
            first.pop()
            assert [(c.point_index, c.aci_x, c.aci_y) for c in resolve()] == expected
        assert client.get_object.call_count == 2  # spatial.csv and loupe.csv, once each
    finally:
        r2_reader.reset_r2_client_for_tests()
