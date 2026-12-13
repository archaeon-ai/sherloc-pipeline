"""GET /api/scans/{scan_id}/points/{idx}/stored-bands serves the stored Raman bands at one
point with their selection fields, and says that the store does not record assessment."""

import pytest
from sqlalchemy.orm import Session

from sherloc_pipeline.database.models import FittedPeakORM
from sherloc_pipeline.web.routes.stored_bands import STORED_BANDS_NOTE
from tests.unit.web.conftest import SCAN_UUID, SPECTRUM_UUID

URL = f"/api/scans/{SCAN_UUID}/points/0/stored-bands"


@pytest.fixture()
def stored(test_engine):
    with Session(test_engine) as session:
        session.add_all([
            FittedPeakORM(id="00000000-0000-0000-0000-00000000d001", spectrum_id=SPECTRUM_UUID,
                          fit_modality="hydration", center_cm1=3420.0, amplitude=12.5, fwhm_cm1=280.0,
                          area=3700.0, snr=2.4, fit_quality=0.61, mineral_assignment="OH_str",
                          kept_by="aicc", aicc_gain=3.2, step_p=0.04, fwhm_at_cap=True, cr_mask_review=False),
            FittedPeakORM(id="00000000-0000-0000-0000-00000000d002", spectrum_id=SPECTRUM_UUID,
                          fit_modality="minerals", center_cm1=1086.0, amplitude=40.0, fwhm_cm1=30.0,
                          snr=9.0, fit_quality=0.9, mineral_assignment="carbonate",
                          kept_by="both", aicc_gain=55.0, step_p=1e-6, fwhm_at_cap=False),
            FittedPeakORM(id="00000000-0000-0000-0000-00000000d003", spectrum_id=SPECTRUM_UUID,
                          fit_modality="fluorescence", center_nm=305.0, amplitude=900.0, snr=40.0),
        ])
        session.commit()


@pytest.mark.asyncio
async def test_serves_the_raman_rows_with_selection_fields(client, stored):
    response = await client.get(URL)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["point_index"] == 0 and body["display_min_snr"] == 3.0
    assert body["assessment_recorded"] is False and body["note"] == STORED_BANDS_NOTE
    assert body["unavailable_fields"] == []
    by_domain = {b["fit_modality"]: b for b in body["bands"]}
    assert set(by_domain) == {"hydration", "minerals"}  # fluorescence is not a Raman domain
    oh = by_domain["hydration"]
    assert (oh["kept_by"], oh["aicc_gain"], oh["step_p"], oh["fwhm_at_cap"], oh["cr_mask_review"]) == (
        "aicc", 3.2, 0.04, True, False)
    assert oh["shown"] is False  # stored at SNR 2.4, below the display threshold 3.0
    assert by_domain["minerals"]["shown"] is True


@pytest.mark.asyncio
async def test_domain_filter(client, stored):
    body = (await client.get(URL, params={"domain": "hydration"})).json()
    assert [b["fit_modality"] for b in body["bands"]] == ["hydration"]
    assert (await client.get(URL, params={"domain": "fluorescence"})).status_code == 400


@pytest.mark.asyncio
async def test_a_point_without_rows_returns_an_empty_list(client):
    body = (await client.get(f"/api/scans/{SCAN_UUID}/points/1/stored-bands")).json()
    assert body["bands"] == [] and body["assessment_recorded"] is False


@pytest.mark.asyncio
async def test_unknown_scan_or_point(client):
    assert (await client.get("/api/scans/00000000-0000-0000-0000-0000000000ff/points/0/stored-bands")).status_code == 404
    assert (await client.get(f"/api/scans/{SCAN_UUID}/points/999/stored-bands")).status_code == 404
