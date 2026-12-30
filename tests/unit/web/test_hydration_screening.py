"""The point endpoint and fit request share the same channel coordinates."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from sherloc_pipeline.config import load_config
from sherloc_pipeline.core.fitting import compute_r2, fit_hydration_spectrum
from sherloc_pipeline.core.hydration_mask import MASK_METHOD, NOT_MEASURED_METHOD
from sherloc_pipeline.database.connection import get_session_factory
from sherloc_pipeline.database.models import CosmicRayMaskORM
from sherloc_pipeline.models.interactive import FitRequest
from sherloc_pipeline.web.hydration_batch_check import hydration_batch_check
from sherloc_pipeline.web.routes.processing import interactive_steps
from tests.unit.services.test_hydration_mask import X, scan_rays, scan_tests
from tests.unit.web.synthetic_scans import synthetic_id
from tests.unit.web.test_compare import SCAN, api as api, database as database
from tests.unit.web.test_hydration_batch_check import PRESET, shipped_fit_client as shipped_fit_client


@pytest.mark.asyncio
async def test_point_hydration_rows_are_independent_of_despiking_and_averaging(api, database):
    with get_session_factory(database).begin() as session:
        for idx, method, channels in [
            (0, "ml_model", [120]), (0, MASK_METHOD, [401, 402]), (0, NOT_MEASURED_METHOD, [399, 400, 401]),
            (1, MASK_METHOD, []), (1, NOT_MEASURED_METHOD, []), (2, MASK_METHOD, [410]),
        ]:
            session.add(CosmicRayMaskORM(
                id=synthetic_id(9000, idx, method), spectrum_id=synthetic_id(9000, idx, "R1"),
                method=method, model_sha256="a"*64, tau=3, channel_indices=channels, n_flagged=len(channels),
            ))
    async with api() as client:
        async def point(i, region="R1", method="none"):
            response = await client.get(f"/api/spectra/{SCAN}/point/{i}?region={region}&despike_method={method}")
            assert response.status_code == 200, response.text
            return response.json()

        for method in ("none", "ml", "modz"):
            row = await point(0, method=method)
            assert row["hydration_masked_positions"] == [349, 350]
            assert row["hydration_not_measured_positions"] == [347, 348, 349]
            assert row["masked_channels"] == ([120] if method == "ml" else [])
        assert (await point(0, "R123"))["hydration_masked_positions"] == [401, 402]
        assert (await point(0, "R2"))["hydration_masked_positions"] is None
        assert (await point(1))["hydration_masked_positions"] == []
        assert (await point(1))["hydration_not_measured_positions"] == []
        assert (await point(2))["hydration_not_measured_positions"] is None
        assert (await point(3))["hydration_masked_positions"] is None
        avg = await client.get(f"/api/spectra/{SCAN}/average?region=R1")
        subset = await client.post(f"/api/spectra/{SCAN}/subset", json={"point_indices": [0, 1]})
        for response in (avg, subset):
            assert response.status_code == 200
            assert "hydration_masked_positions" not in response.json()


def _request(y, positions=None, x=X, **settings):
    return FitRequest(wavenumber=x.tolist(), intensity=y.tolist(), hydration_masked_positions=positions,
                      params={"fitting": {**PRESET, **settings}})


@pytest.mark.asyncio
async def test_masked_positions_must_be_valid_and_in_window(shipped_fit_client):
    base = _request(np.ones(X.size)).model_dump()
    for positions in ([-1], [len(X)], [300, 300], [301, 300], [300.5], ["300"], [True], [0]):
        response = await shipped_fit_client.post(
            "/api/process/fit", json={**base, "hydration_masked_positions": positions}
        )
        assert response.status_code == (400 if positions == [0] else 422)


def test_excluded_channels_cannot_seed_or_score_the_fit():
    steps = interactive_steps(load_config())
    y = scan_rays().arrays()["difference"][3].astype(float)
    inside = (X >= 2800) & (X <= 3900)
    rows = np.flatnonzero(inside)
    holes = [int(rows[0]), int(rows[70]), int(rows[-1])]
    use = np.ones(X.size, bool)
    use[holes] = False
    y[holes] = [1e5, -1e5, 1e6]
    result = steps.fit(_request(y, holes))
    response = result.response
    assert len(response.peaks) == 1
    r, model, line = fit_hydration_spectrum(X[use], y[use], result.settings, (2800, 3900))
    assert response.peaks[0].center_cm1 == r.peaks[0].m_cm1
    assert response.peaks[0].snr == r.peaks[0].snr
    assert response.hydration_batch_check.r2.value == r.r2
    assert response.r_squared == pytest.approx(compute_r2((y[use] - line)[inside[use]], model[inside[use]]))
    assert result.fit.indices == tuple(np.flatnonzero(inside & use))
    for values in (response.wavenumber, response.baseline, response.corrected, response.residual):
        assert len(values) == X.size
    assert np.array_equal(np.array(response.baseline)[use], line)
    assert np.ptp(np.diff(np.array(response.baseline)[inside]) / np.diff(X[inside])) < 1e-10
    assert np.allclose(np.array(response.corrected) + response.baseline, y)
    assert np.count_nonzero(np.array(response.baseline)[~inside]) == 0
    check = response.hydration_batch_check
    assert "3" in check.screening_note
    assert check.bands[0].kept and check.bands[0].height_over_error.passes
    quiet = y.copy()
    quiet[inside & use] = 0
    gate = steps.fit(_request(quiet, holes)).response.hydration_batch_check
    assert not gate.prefit_snr.passes and gate.prefit_snr.value == 0
    assert gate.outcome == "not_fitted"


def test_height_and_support_failures_are_listed_and_not_confused():
    steps = interactive_steps(load_config())
    spectra = scan_tests().arrays()["difference"].astype(float)
    raw = steps.fit(_request(spectra[2])).response
    assert raw.hydration_batch_check.outcome == "stored"
    assert "not screened for cosmic rays" in raw.hydration_batch_check.screening_note
    screened = steps.fit(_request(spectra[2], [])).response
    assert screened.peaks == raw.peaks
    check = screened.hydration_batch_check
    assert check.outcome == "no_band" and check.bands[0].fitted_channels.passes
    assert not check.bands[0].height_over_error.passes
    assert check.bands[0].height_over_error.threshold == 4
    assert not check.bands[0].kept and "standard error" in check.bands[0].reasons[0]
    c = int(np.argmin(abs(X - 3450)))
    lost = steps.fit(_request(spectra[0], list(range(c-2, c+3)))).response
    assert len(lost.peaks) == 1
    check = lost.hydration_batch_check
    assert check.outcome == "not_measured"
    assert f"O-H not measured at {lost.peaks[0].center_cm1:.1f} cm⁻¹" in check.summary
    assert not check.bands[0].kept
    gate = check.bands[0].fitted_channels
    assert gate.value == 2 and gate.threshold == 3 and not gate.passes
    assert "O-H not measured" in check.bands[0].reasons[0]
    cfg = copy.deepcopy(load_config())
    cfg.fitting["hydration_mask"]["enabled"] = False
    assert interactive_steps(cfg).fit(_request(spectra[2], [])).response == raw


def test_unmeasured_window_is_not_an_absence():
    steps = interactive_steps(load_config())
    y = scan_rays().arrays()["difference"][3].astype(float)
    rows = np.flatnonzero((X >= 2800) & (X <= 3900))
    for n in (0, 1, 9, 10):
        result = steps.fit(_request(y, rows[n:].tolist()))
        check = result.response.hydration_batch_check
        assert check is not None
        assert (check.outcome == "not_measured") == (n < 10)
        if n < 10:
            assert "O-H not measured" in check.summary and "2800–3900" in check.summary
            assert not check.prefit_snr.passes and not result.response.peaks
            assert result.fit.diagnostics["n_samples"] == n


def test_mixed_fit_reports_both_dispositions():
    y = scan_rays().arrays()["difference"][3].astype(float)
    y += 150 * np.exp(-4*np.log(2)*((X-3700) / 75)**2)
    peaks = [SimpleNamespace(m_cm1=m, fwhm=w, snr=12) for m, w in [(3400, 200), (3700, 75)]]
    check = hydration_batch_check(
        load_config(), X, y, y, SimpleNamespace(peaks=peaks, r2=0.9), use=abs(X - 3700) > 40,
        fit_range=(2800, 3900), fwhm_bounds=(50, 300), max_peaks=2,
    )
    assert [b.kept for b in check.bands] == [True, False]
    assert "3700.0" in check.summary and "1 of 2" in check.summary and check.outcome == "stored"


@pytest.mark.asyncio
async def test_legacy_store_without_mask_table_still_serves_the_point(api, database):
    CosmicRayMaskORM.__table__.drop(database)
    async with api() as client:
        response = await client.get(f"/api/spectra/{SCAN}/point/0")
        assert response.status_code == 200
        assert response.json()["hydration_masked_positions"] is None


def test_out_of_range_band_never_generates_a_missing_measurement():
    y = scan_rays().arrays()["difference"][3].astype(float)
    peak = SimpleNamespace(m_cm1=2930, fwhm=100, snr=12)
    check = hydration_batch_check(
        load_config(), X, y, y, SimpleNamespace(peaks=[peak], r2=0.9), use=abs(X - 2930) > 60,
        fit_range=(2800, 3900), fwhm_bounds=(50, 300), max_peaks=2,
    )
    assert check.outcome == "no_band" and not check.bands[0].kept
    assert "O-H not measured" not in str(check.bands[0].reasons)
