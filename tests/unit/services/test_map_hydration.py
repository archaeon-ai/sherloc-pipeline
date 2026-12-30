"""Map hydration uses the batch point decision without batch file operations."""

import asyncio
import threading
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from sherloc_pipeline.core import fitting
from sherloc_pipeline.core.hydration_mask import MASK_METHOD, NOT_MEASURED_METHOD
from sherloc_pipeline.database.connection import get_session_factory
from sherloc_pipeline.database.models import CosmicRayMaskORM
from sherloc_pipeline.models.fitting import FitResult, PeakFit
from sherloc_pipeline.services import map_hydration
from sherloc_pipeline.services.map_fitting import (
    DomainResult, MapFitService, PointFitResult, _fit_raman_domain,
)
from sherloc_pipeline.web.schemas import MapJobFitPointDTO
from sherloc_pipeline.web.ws_map import make_fitting_callbacks
from tests.unit.services.test_hydration_mask import X, scan_tests
from tests.unit.web.synthetic_scans import synthetic_id
from tests.unit.web.test_compare import SCAN, database as database
from tests.unit.web.test_map_job_progress import _make_ctx


def _fit(y, masked=None, **settings):
    return _fit_raman_domain(X, y, {"fitting": settings}, "hydration", hydration_masked=masked)


def test_decision_without_a_results_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    y = scan_tests().arrays()["difference"].astype(float)
    screened = np.zeros(len(X), bool)
    assert _fit(y[2]).peaks and _fit(y[2]).screened is False
    low = _fit(y[2], screened)
    assert low.status == "below_threshold" and low.screened and not low.peaks
    off = _fit(y[2], screened, hydration_mask={"enabled": False})
    assert off.peaks == _fit(y[2]).peaks and not off.screened
    mask = abs(np.arange(X.size) - np.argmin(abs(X - 3450))) <= 2
    missing = _fit(y[0], mask)
    assert missing.status == "not_measured" and not missing.peaks
    assert "Too few fitted channels at 34" in missing.reason
    window = _fit(y[0], (X >= 2800) & (X <= 3900))
    assert window.status == "not_measured" and "2800–3900" in window.reason
    # Large absolute slope but not enough rise relative to the baseline.
    assert _fit(100 + 0.5 * X + y[1], screened).status == "measured"
    rising = _fit(0.15 * np.maximum(X - 900, 0) + y[1], screened)
    assert rising.status == "not_assessed" and "Rising baseline" in rising.reason
    assert not rising.peaks and not list(tmp_path.iterdir())


def test_gate_thresholds_and_weak_peak_status(monkeypatch):
    y = scan_tests().arrays()["difference"][1].astype(float)
    peak = PeakFit(3400.124, 35.378, 120.327, 51, 123.456, 2.9999, False, True, True)
    result = FitResult([peak], 0.25, 1, 100, [])
    monkeypatch.setattr(fitting, "fit_hydration_spectrum", lambda *a: (result, None, None))
    weak = _fit(y)
    assert weak.status == "below_threshold"
    assert weak.peaks == [dict(center_cm1=3400.12, snr=2.9999, fwhm_cm1=120.33, amplitude=35.38,
                               area=123.46, assignment="OH_stretch", r2=0.25)]
    peak.snr = 3
    assert _fit(y).status == "measured"
    assert not _fit(y, hydration_prefit_min_snr=1e8).peaks
    assert not _fit(y, hydration_r2_min=0.251).peaks
    assert not _fit(y, posthoc_filters={"r2_min": 0.25}).peaks
    assert not _fit(y, posthoc_filters={"hydration_center_range": [3500, 3900]}).peaks
    assert not _fit(y, hydration_center_range=[3500, 3900]).peaks
    assert not _fit(y, store_min_snr=3.01).peaks
    assert not _fit(y, reviewable_fwhm_min_cm1=121).peaks
    peak.pass_sharpness = False
    assert not _fit(y).peaks


def test_machine_replacement_is_on_normalized_r1_only():
    plane = np.arange(2148, dtype=np.float32) + 0.0734
    plane[54] = 5000.123
    r1 = (plane >= 0) & (np.arange(2148) >= 52) & (np.arange(2148) < 575)
    ml = SimpleNamespace(channel_indices=[52, 54, 575])
    oh = SimpleNamespace(channel_indices=[410])
    raw = plane.copy()
    axis, y, mask = map_hydration.map_hydration_input(plane, X, r1, 1.732, (ml, oh), {})
    normalized = np.array([float(f"{float(v)*1.732:.3f}") for v in plane[r1]])
    assert np.array_equal(axis, np.round(X, 3))
    assert np.flatnonzero(mask).tolist() == [410 - 52]
    assert y[0] == normalized[1] and y[2] == float(f"{normalized[[1,3]].mean():.3f}")
    assert np.array_equal(y[3:], normalized[3:])
    assert np.array_equal(plane, raw)
    for source in (plane, plane[r1]):
        x, unmasked, status = map_hydration.map_hydration_input(source, X, r1, 1.732, (None, None), {})
        assert np.array_equal(unmasked, normalized) and status is None
        x, pds, status = map_hydration.map_hydration_input(source, X, r1, None, (None, None), {})
        assert np.array_equal(X, x) and np.array_equal(pds, plane[r1]) and status is None
    with pytest.raises(ValueError, match="selected channels"):
        map_hydration.map_hydration_input(plane[r1][:-1], X, r1, 1, (ml, oh), {})


def test_map_uses_both_masks_of_the_selected_parent_and_the_scan_scale(database, monkeypatch):
    with get_session_factory(database).begin() as session:
        for age, (method, channels) in enumerate([
            ("ml_old", [100]), ("ml_new", [101]), (MASK_METHOD, [403]), (NOT_MEASURED_METHOD, [404]),
        ]):
            session.add(CosmicRayMaskORM(
                id=synthetic_id(9000, method), spectrum_id=synthetic_id(9000, 0, "R1"),
                method=method, model_sha256="a"*64, tau=3, channel_indices=channels, n_flagged=len(channels),
                created_at=datetime(2000, 1, 1) + timedelta(days=age),
            ))

    seen = {}
    decide = map_hydration.decide_hydration

    def capture(point, **kwargs):
        seen[point["point_idx"]] = point
        assert kwargs["fit_cfg_oh"]["max_peaks"] == 2
        return decide(point, **kwargs)

    monkeypatch.setattr(map_hydration, "decide_hydration", capture)
    fitted = []
    with get_session_factory(database)() as session:
        from sherloc_pipeline.services.map_fitting import _load_point_spectra

        arrays = _load_point_spectra(session, [synthetic_id(9000, i) for i in range(2)])
        MapFitService({}).run_map_fit(
            session, SCAN, ["hydration"], [0, 1], {}, fitted.append,
            lambda *a: None, lambda *a: None, threading.Event(),
        )
    assert set(seen) == {0, 1}
    assert [p.results["hydration"].screened for p in fitted] == [True, False]
    assert np.flatnonzero(seen[0]["hydration_masked"]).tolist() == [403 - 52]
    assert seen[1]["hydration_masked"] is None
    for i in (0, 1):
        raw = arrays[synthetic_id(9000, i)][52:575].astype(float)
        normalized = np.round(raw * (1033 / (1000 + 3 * i)), 3)
        if i == 0:
            normalized[49] = float(f"{normalized[[48, 50]].mean():.3f}")
        assert np.array_equal(seen[i]["y"], normalized)


@pytest.mark.asyncio
@pytest.mark.parametrize("screened", [True, False])
async def test_websocket_and_replay_carry_identical_hydration_details(screened):
    ctx = _make_ctx(n_points=1, loop=asyncio.get_running_loop())
    on_point, _, _ = make_fitting_callbacks(ctx)
    on_point(PointFitResult(2, 1, 3, {
        "hydration": DomainResult("not_assessed", reason="Rising baseline", screened=screened),
        "minerals": DomainResult("missing"),
    }))
    retained = MapJobFitPointDTO(**ctx.results_snapshot()[0][0]).model_dump()
    assert retained["results"] == ctx.message_buffer[-1]["results"] == {
        "hydration": {"status": "not_assessed", "reason": "Rising baseline", "screened": screened, "peaks": []},
        "minerals": {"status": "missing", "peaks": []},
    }


def test_absent_spectrum_and_failed_fit_are_not_non_detections(database, monkeypatch):
    from sherloc_pipeline.database.models import SpectrumORM

    def fail(*args, **kwargs):
        raise ValueError("unusable R1 axis")

    monkeypatch.setattr(map_hydration, "decide_hydration", fail)
    fitted = []
    with get_session_factory(database).begin() as session:
        session.delete(session.get(SpectrumORM, synthetic_id(9000, 0, "R1")))
        session.flush()
        MapFitService({}).run_map_fit(session, SCAN, ["hydration"], [0, 1], {}, fitted.append,
                                    lambda *a: None, lambda *a: None, threading.Event())
    absent, failed = (point.results["hydration"] for point in fitted)
    assert absent.status == failed.status == "not_assessed"
    assert absent.reason == "No R1 spectrum" and failed.reason == "O-H fit failed"
