"""The Workbench's stored-bands route and hydration fit work on a database at the public
tier's revision.

The public service may run on a database held at ``b7e4f3a9c1d2`` (DEPLOYMENT_CONTRACT.md,
``SHERLOC_ALEMBIC_TARGET``). Its ``fitted_peaks`` table has none of the columns added after
that revision: ``cr_mask_review`` (4f638701cf7c), ``kept_by``, ``aicc_gain`` and ``step_p``
(a4d795f0a25e) and ``fwhm_at_cap`` (dba3f925e841). The schema here is the one the migrations
build at that revision, checked column for column.
"""

import copy
import sqlite3

import pytest
import pytest_asyncio
from alembic import command
from httpx import ASGITransport, AsyncClient
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from sherloc_pipeline.database.connection import _alembic_config
from sherloc_pipeline.database.models import FittedPeakORM
from sherloc_pipeline.config import load_config
from tests.unit.services.test_hydration_rising_baseline import X, _spectra
from tests.unit.web.conftest import SCAN_UUID, SPECTRUM_UUID

PUBLIC_REVISION = "b7e4f3a9c1d2"
LATER_COLUMNS = ("cr_mask_review", "kept_by", "aicc_gain", "step_p", "fwhm_at_cap")
URL = f"/api/scans/{SCAN_UUID}/points/0/stored-bands"


@pytest.fixture(scope="module")
def public_fitted_peaks_columns(tmp_path_factory):
    """The fitted_peaks columns that `alembic upgrade b7e4f3a9c1d2` builds."""
    path = tmp_path_factory.mktemp("public-revision") / "phase_pds.db"
    patch = pytest.MonkeyPatch()
    patch.setenv("PHASE_DATABASE_PATH", str(path))
    try:
        command.upgrade(_alembic_config(), PUBLIC_REVISION)
    finally:
        patch.undo()
    conn = sqlite3.connect(path)
    try:
        return {row[1] for row in conn.execute("PRAGMA table_info(fitted_peaks)")}
    finally:
        conn.close()


@pytest.fixture()
def public_engine(test_engine, public_fitted_peaks_columns):
    with Session(test_engine) as session:
        session.add(FittedPeakORM(
            id="00000000-0000-0000-0000-00000000e001", spectrum_id=SPECTRUM_UUID,
            fit_modality="hydration", center_cm1=3420.0, amplitude=12.5, fwhm_cm1=280.0,
            area=3700.0, snr=4.1, fit_quality=0.61, mineral_assignment="OH_str"))
        session.commit()
    with test_engine.begin() as conn:
        for column in LATER_COLUMNS:
            conn.exec_driver_sql(f"ALTER TABLE fitted_peaks DROP COLUMN {column}")
        conn.exec_driver_sql("UPDATE scans SET data_source = 'pds4'")
    columns = {c["name"] for c in inspect(test_engine).get_columns("fitted_peaks")}
    assert columns == public_fitted_peaks_columns
    return test_engine


@pytest_asyncio.fixture()
async def public_client(public_engine, monkeypatch):
    from sherloc_pipeline.web.app import create_app
    from sherloc_pipeline.web.auth import _reset_validator_for_tests

    monkeypatch.setenv("SHERLOC_AUTH_MODE", "dev")
    monkeypatch.setenv("SHERLOC_ACCESS_MODE", "public")
    for name in ("SHERLOC_AUTH0_DOMAIN", "SHERLOC_CF_TEAM_DOMAIN", "SHERLOC_CF_AUDIENCE",
                 "SHERLOC_FEATURE_POLICY", "PHASE_TIER"):
        monkeypatch.delenv(name, raising=False)
    _reset_validator_for_tests()
    app = create_app(engine=public_engine, config=copy.deepcopy(load_config()), access_mode="public")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client
    _reset_validator_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [{}, {"domain": "hydration"}], ids=["all-domains", "linked-domain"])
async def test_stored_bands_on_the_public_schema(public_client, params):
    response = await public_client.get(URL, params=params)
    assert response.status_code == 200, response.text
    body = response.json()
    (band,) = body["bands"]
    assert (band["fit_modality"], band["center_cm1"], band["snr"]) == ("hydration", 3420.0, 4.1)
    assert all(band[column] is None for column in LATER_COLUMNS)
    assert body["unavailable_fields"] == list(LATER_COLUMNS)


@pytest.mark.asyncio
async def test_hydration_fit_on_the_public_schema(public_client):
    body = {"wavenumber": X.tolist(), "intensity": list(map(float, _spectra()["0"])),
            "params": {"fitting": {"domain": "hydration", "wavenumber_range": [2800, 3900],
                                   "fwhm_bounds": [50, 300], "max_peaks": 2, "min_snr": 2.0,
                                   "model_selection": "aicc"}}}
    response = await public_client.post("/api/process/fit", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["hydration_batch_check"] is not None
