"""The Workbench hydration fit reports what the batch's hydration rules would do (warn and mark).

The parity test runs the batch (``FittingService.fit_hydration``) on a synthetic scan and
posts the same rows to the Workbench fit route: the route's outcome must match what the
batch recorded, and the fit must still be returned in full."""

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from sherloc_pipeline.config import load_config
from sherloc_pipeline.web.hydration_batch_check import STORE_NOTE, hydration_batch_check
from tests.unit.services.test_hydration_rising_baseline import (
    SCAN,
    SOL,
    TARGET,
    X,
    _run_fit,
    _service,
    _spectra,
    _summary,
    _write_scan,
)

PRESET = {"domain": "hydration", "wavenumber_range": [2800, 3900], "fwhm_bounds": [50, 300],
          "max_peaks": 2, "min_snr": 2.0, "model_selection": "aicc"}


@pytest_asyncio.fixture
async def shipped_fit_client():
    from sherloc_pipeline.web.routes import processing

    app = FastAPI()
    app.state.config = copy.deepcopy(load_config())
    app.include_router(processing.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://synthetic") as client:
        yield client


async def _post(client, y, *, unbaselined=None, fitting=None):
    body = {"wavenumber": X.tolist(), "intensity": list(map(float, y)),
            "params": {"fitting": fitting or PRESET}}
    if unbaselined is not None:
        body["unbaselined_intensity"] = list(map(float, unbaselined))
    response = await client.post("/api/process/fit", json=body)
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.asyncio
async def test_workbench_outcome_matches_the_batch_on_the_same_rows(tmp_path, shipped_fit_client):
    base = tmp_path / "results" / SOL / TARGET / SCAN
    _write_scan(base)
    _run_fit(_service(tmp_path), base)
    batch = _summary(base)
    peaks_csv = base / "hydration_fit" / f"{SOL}_{TARGET}_{SCAN}_R1_point0_hydration_peaks.csv"
    batch_centers = sorted(pd.read_csv(peaks_csv)["center_cm1"])
    assert bool(batch.loc[0, "oh_detected"]) and not bool(batch.loc[0, "rising_baseline_flagged"])
    assert bool(batch.loc[1, "rising_baseline_flagged"]) and not bool(batch.loc[1, "oh_assessed"])

    spectra = _spectra()
    flat = await _post(shipped_fit_client, spectra["0"])
    check = flat["hydration_batch_check"]
    assert check["outcome"] == "stored"
    assert check["rising_baseline"]["status"] == "not_flagged"
    assert check["rising_baseline"]["rise_rel"] == pytest.approx(batch.loc[0, "rise_rel"], rel=1e-6)  # the batch value went through a CSV
    kept = sorted(b["center_cm1"] for b in check["bands"] if b["kept"])
    assert kept == pytest.approx(batch_centers, abs=1e-3)  # likewise
    assert check["store_note"] == STORE_NOTE

    rising = await _post(shipped_fit_client, spectra["1"])
    check = rising["hydration_batch_check"]
    assert check["outcome"] == "not_assessed"
    assert check["rising_baseline"]["status"] == "flagged"
    assert check["rising_baseline"]["rise_rel"] == pytest.approx(batch.loc[1, "rise_rel"], rel=1e-6)  # the batch value went through a CSV
    assert check["rising_baseline"]["rise_noise"] == pytest.approx(batch.loc[1, "rise_noise"], rel=1e-6)  # the batch value went through a CSV
    assert not any(b["kept"] for b in check["bands"])
    # Warn and mark: the Workbench still returns the fit it found.
    assert rising["n_peaks"] >= 1 and len(check["bands"]) == rising["n_peaks"]


@pytest.mark.asyncio
async def test_rule_reads_the_row_before_the_workbench_baseline(shipped_fit_client):
    """A baseline-subtracted fit input hides the rise; the row sent before it does not."""
    rising = _spectra()["1"]
    line = np.polyval(np.polyfit(X, rising, 1), X)
    without = await _post(shipped_fit_client, rising - line)
    with_row = await _post(shipped_fit_client, rising - line, unbaselined=rising)
    assert without["hydration_batch_check"]["rising_baseline"]["status"] != "flagged"
    assert with_row["hydration_batch_check"]["rising_baseline"]["status"] == "flagged"


@pytest.mark.asyncio
async def test_unbaselined_row_must_match_the_axis(shipped_fit_client):
    body = {"wavenumber": X.tolist(), "intensity": _spectra()["0"].tolist(),
            "unbaselined_intensity": [1.0, 2.0], "params": {"fitting": PRESET}}
    response = await shipped_fit_client.post("/api/process/fit", json=body)
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_settings_that_differ_from_the_batch_are_listed(shipped_fit_client):
    result = await _post(shipped_fit_client, _spectra()["0"],
                         fitting={**PRESET, "wavenumber_range": [2700, 3900], "max_peaks": 3})
    differences = result["hydration_batch_check"]["setting_differences"]
    assert any(d.startswith("fit range 2700-3900") for d in differences)
    assert any(d.startswith("max peaks 3") for d in differences)
    assert not any(d.startswith("FWHM") for d in differences)


@pytest.mark.asyncio
async def test_other_domains_carry_no_hydration_check(shipped_fit_client):
    result = await _post(shipped_fit_client, _spectra()["0"],
                         fitting={"domain": "minerals", "wavenumber_range": [700, 1200]})
    assert result["hydration_batch_check"] is None


def _peak(center, snr, fwhm=120.0, sharp=True):
    return SimpleNamespace(m_cm1=center, snr=snr, fwhm=fwhm, pass_sharpness=sharp)


def _check(peaks, r2=0.9, y=None):
    cfg = copy.deepcopy(load_config())
    y = _spectra()["0"] if y is None else y
    return hydration_batch_check(cfg, X, y, y, SimpleNamespace(peaks=peaks, r2=r2),
                                 fit_range=[2800, 3900], fwhm_bounds=[50, 300], max_peaks=2)


def test_each_band_names_the_rules_it_fails():
    check = _check([_peak(3400.0, 5.0), _peak(2900.0, 5.0), _peak(3500.0, 1.5), _peak(3600.0, 5.0, sharp=False)])
    kept, center, snr, sharp = check.bands
    assert kept.kept and kept.reasons == []
    assert not center.kept and center.reasons == ["center outside 3000-3900 cm-1"]
    assert not snr.kept and snr.reasons == ["SNR below the storage floor 2"]
    assert not sharp.kept and sharp.reasons[0].startswith("fails the sharpness test")
    assert check.outcome == "stored" and "1 of 4" in check.summary


def test_low_r2_stores_no_band():
    check = _check([_peak(3400.0, 5.0)], r2=0.2)
    assert check.outcome == "no_band" and not check.r2.passes
    assert check.r2.threshold == 0.25
    assert not check.bands[0].kept


def test_low_prefit_snr_is_not_fitted():
    """Quiet inside the hydration window, noisy in the noise window: y_max / noise is far below 2."""
    rng = np.random.default_rng(5)
    y = 100.0 + np.where(X >= 2800.0, 0.2, 5.0) * rng.normal(0.0, 1.0, size=X.shape)
    check = _check([_peak(3400.0, 5.0)], y=y)
    assert check.prefit_snr.value < check.prefit_snr.threshold == 2.0
    assert check.outcome == "not_fitted" and not check.prefit_snr.passes
    assert not check.bands[0].kept


def test_rule_off_in_configuration():
    cfg = copy.deepcopy(load_config())
    cfg.fitting = {**cfg.fitting, "hydration_rising_baseline": {**cfg.fitting["hydration_rising_baseline"], "enabled": False}}
    y = _spectra()["1"]
    check = hydration_batch_check(cfg, X, y, y, SimpleNamespace(peaks=[_peak(3400.0, 5.0)], r2=0.9),
                                  fit_range=[2800, 3900], fwhm_bounds=[50, 300], max_peaks=2)
    assert check.rising_baseline.status == "off"
    assert check.outcome == "stored"
