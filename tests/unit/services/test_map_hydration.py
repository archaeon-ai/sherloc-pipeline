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
from tests.unit.services.test_map_fitting_pds import pds_scan as pds_scan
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


def test_interpolation_respects_the_machine_window_and_the_configured_method():
    r1 = np.zeros(2148, bool)
    r1[[51, 52, 53, 54, 55, 573, 574, 575]] = True
    x = np.arange(8, dtype=float)
    y = np.array([5, 99, 8, 60, 15.003, 22, 99, 90])
    ml = SimpleNamespace(channel_indices=[51, 52, 54, 574, 575])
    cfg = {"preprocessing": {"despike": {"interpolation_method": "nearest"}}}
    _, nearest, _ = map_hydration.map_hydration_input(y, x, r1, 1, (ml, None), cfg)
    assert nearest.tolist() == [5, 5, 8, 8, 15.003, 22, 22, 90]
    _, linear, _ = map_hydration.map_hydration_input(y, x, r1, 1, (ml, None), {})
    assert linear[3] == float(f"{(8 + 15.003)/2:.3f}")
    assert linear[[0, 1, 6, 7]].tolist() == [5, 6.5, 56, 90]


def test_no_machine_replacement_for_an_empty_mask(monkeypatch):
    def unexpected(*args):
        pytest.fail("no channel needs interpolation")

    monkeypatch.setattr(map_hydration, "apply_mask_replacement", unexpected)
    empty = SimpleNamespace(channel_indices=[])
    y = np.linspace(0, 10, len(X))
    _, signal, mask = map_hydration.map_hydration_input(y, X, np.ones(len(X), bool), 2, (empty, empty), {})
    np.testing.assert_allclose(signal, (2*y).round(3), atol=0.0005)
    assert mask is not None and not mask.any()


def test_hydration_only_uses_unbaselined_input_and_handles_missing_photodiode(database, monkeypatch):
    from sherloc_pipeline.database.models import ScanPointORM
    from sherloc_pipeline.services import map_fitting

    def unexpected(*args, **kwargs):
        pytest.fail("hydration does not use the interactive despike or baseline")

    monkeypatch.setattr(map_fitting, "_preprocess_r1_intensity", unexpected)
    monkeypatch.setattr(map_fitting, "build_weight_vector_from_windows", unexpected)
    cfg = {"preprocessing": {"laser_normalization": {"allow_missing_photodiode": True},
                             "baseline": {"iters": 6}}, "fitting": {"hydration_max_peaks": 1}}
    inputs, results, logs = [], [], []
    decide = map_hydration.decide_hydration

    def record(point, **settings):
        inputs.append((point, settings))
        return decide(point, **settings)

    monkeypatch.setattr(map_hydration, "decide_hydration", record)
    with get_session_factory(database).begin() as session:
        pid = synthetic_id(9000, 1)
        session.get(ScanPointORM, pid).photodiode_mean = None
        session.flush()
        raw = map_fitting._load_point_spectra(session, [pid])[pid]
        summary = MapFitService(cfg).run_map_fit(
            session, SCAN, ["hydration"], [1], {}, results.append, lambda *a: None,
            lambda i, text: logs.append(text), threading.Event(),
        )
    point, settings = inputs[0]
    assert point["point_idx"] == 1 and point["hydration_masked"] is None
    assert np.array_equal(point["y"], raw[52:575].astype(float).round(3))
    assert settings["fit_cfg_oh"]["max_peaks"] == 1
    assert settings["rising_baseline"].baseline.iters == 6
    assert results[0].results["hydration"].screened is False
    assert summary.laser_norm_not_applied == [1]
    assert any("O-H fitted before baseline subtraction" in line for line in logs)


def test_other_map_domains_keep_their_preprocessing_and_filters(database, monkeypatch):
    from sherloc_pipeline.services import map_fitting

    def no_masks(*args):
        pytest.fail("a non-hydration request read the hydration masks")

    def no_hydration(*args, **kwargs):
        pytest.fail("a non-hydration request used the O-H fit")

    monkeypatch.setattr(map_fitting, "stored_masks", no_masks)
    monkeypatch.setattr(map_fitting, "fit_map_hydration", no_hydration)
    prep, inputs, logs = [], [], []

    def preprocess(x, y, bl_params, bl_weights, *, despike_params, despike):
        prep.append((bl_params, bl_weights, despike_params, despike))
        if despike:
            raise ValueError("force the unmodified input fallback")
        return y + 11

    def fit(x, y, cfg, roi, negative_spike_sigma):
        inputs.append((y, roi, negative_spike_sigma))
        return FitResult([], 0, 0, 0, []), None

    monkeypatch.setattr(map_fitting, "_preprocess_r1_intensity", preprocess)
    monkeypatch.setattr(map_fitting, "fit_spectrum", fit)
    cfg = {"fitting": {"minerals_negative_spike_sigma": 7}, "preprocessing": {"baseline": {"iters": 7}}}
    with get_session_factory(database)() as session:
        pid = synthetic_id(9000, 0)
        raw = map_fitting._load_point_spectra(session, [pid])[pid]
        MapFitService(cfg).run_map_fit(
            session, SCAN, ["minerals", "organics"], [0], {}, lambda *a: None, lambda *a: None,
            lambda i, text: logs.append(text), threading.Event(),
        )
    assert [v[-1] for v in prep] == [False, True]
    assert all(p.iters == 7 and w.size == len(X) and d is not None for p, w, d, _ in prep)
    assert not any("O-H fitted" in line for line in logs)
    assert [row[-1] for row in inputs] == [7, None]
    assert [row[1] for row in inputs] == [(700, 1200), (1250, 1850)]
    assert np.array_equal(inputs[0][0], raw[52:575] * 1.033 + 11)
    assert np.array_equal(inputs[1][0], raw[52:575] * 1.033)


def test_mixed_point_keeps_strong_and_weak_bands_and_reports_the_gap(monkeypatch):
    from sherloc_pipeline.core.hydration import HydrationDecision

    weak = PeakFit(3550, 14, 50, 21, 45, 2.88, False, True, True)
    strong = PeakFit(3200, 80, 100, 42, 710, 15, True, True, True)
    decision = HydrationDecision({"oh_not_measured": "3698.1;3800.1"}, [410], [weak, strong],
                                 FitResult([weak, strong], 0.77777, 12, 71, []))
    monkeypatch.setattr(map_hydration, "decide_hydration", lambda *a, **kw: decision)
    result = _fit(np.zeros_like(X), np.zeros(len(X), bool))
    assert result.screened and result.status == "measured"
    assert result.reason == "Too few fitted channels at 3698.1, 3800.1 cm⁻¹"
    assert [p["center_cm1"] for p in result.peaks] == [3550, 3200]
    assert all(p["r2"] == 0.7778 for p in result.peaks)


def test_upstream_normalization_uses_embedded_axis_without_a_machine_lookup(pds_scan, monkeypatch):
    from sherloc_pipeline.services import map_fitting
    from tests.unit.services.test_map_fitting_pds import pds_wavelength

    session, scan = pds_scan
    captured = []
    prepare = map_fitting.map_hydration_input

    def capture(raw, x, r1, factor, masks, config):
        captured.append((raw.copy(), x.copy(), r1.copy(), factor, masks))
        return prepare(raw, x, r1, factor, masks, config)

    monkeypatch.setattr(map_fitting, "stored_masks", lambda *args: pytest.fail("unexpected R1 mask query"))
    monkeypatch.setattr(map_fitting, "map_hydration_input", capture)
    results = []
    MapFitService({}).run_map_fit(session, scan.id, ["hydration"], None, {}, results.append,
                                lambda *a: None, lambda *a: None, threading.Event())
    assert len(captured) == len(results) == 2
    for (_, _, r1, factor, masks), result in zip(captured, results):
        assert np.array_equal(r1, map_fitting.get_region_wavelength_mask(pds_wavelength(), "R1"))
        assert factor is None and masks == (None, None)
        assert result.results["hydration"].status == "measured"
        assert result.results["hydration"].screened is False


def test_failed_assessment_is_reported_in_the_map_log(database, monkeypatch):
    from sherloc_pipeline.services import map_fitting

    def broken(*args):
        raise ValueError("fit did not converge")

    logs, points = [], []
    monkeypatch.setattr(map_fitting, "_fit_raman_domain", broken)
    with get_session_factory(database)() as session:
        MapFitService({}).run_map_fit(
            session, SCAN, ["minerals", "hydration"], [0], {}, points.append,
            lambda *a: None, lambda i, text: logs.append(text), threading.Event(),
        )
    assert points[0].results["minerals"].status == "missing"
    assert points[0].results["hydration"].status == "not_assessed"
    assert any("O-H fit failed" in line for line in logs)


def test_rejected_neighbor_cannot_displace_a_kept_band(monkeypatch):
    y = scan_tests().arrays()["difference"][1].astype(float)
    sharp = PeakFit(3250, 120, 50, 21, 300, 11, True, True, True, pass_sharpness=False)
    kept = PeakFit(3450, 250, 120, 51, 400, 30, True, True, True)
    trial = FitResult([sharp, kept], 0.95, 1, 100, [])
    monkeypatch.setattr(fitting, "fit_hydration_spectrum", lambda *args: (trial, None, None))
    result = _fit(y)
    assert result.status == "measured" and [b["center_cm1"] for b in result.peaks] == [3450]


@pytest.mark.parametrize(("floor", "fallback"), [
    ("hydration_prefit_min_snr", "hydration_min_snr"), ("store_min_snr", "min_snr"),
])
def test_older_profile_uses_the_batch_threshold_fallback(floor, fallback):
    """Before the thresholds were split, one setting controlled both gates."""
    from sherloc_pipeline.config import load_config

    y = scan_tests().arrays()["difference"][1].astype(float)
    profile = load_config().fitting
    profile[fallback] = 1e6
    assert _fit(y, **profile).peaks
    del profile[floor]
    assert not _fit(y, **profile).peaks
    assert floor not in profile


@pytest.mark.parametrize("later_first", [False, True])
def test_map_reads_the_r1_row_that_carries_the_stored_masks(database, monkeypatch, later_first):
    """With two R1 rows at a point, the batch's masks and the map's O-H input belong to the same one."""
    from sherloc_pipeline.database.models import ScanORM, SpectrumORM
    from sherloc_pipeline.services import map_fitting
    from sherloc_pipeline.services.cr_masks import CRMaskService

    with get_session_factory(database).begin() as session:
        kept = session.get(SpectrumORM, synthetic_id(9000, 0, "R1"))
        values = np.frombuffer(map_fitting.zlib.decompress(kept.intensities), dtype=np.float32)
        doubled = map_fitting.zlib.compress((2 * values).astype(np.float32).tobytes())
        original = kept.intensities
        # The earliest row counts, whichever of the two the table returns first.
        kept.created_at = datetime(2001 if later_first else 2000, 1, 1)
        session.add(SpectrumORM(
            id="00000000-0000-4000-8000-000000000001", scan_point_id=kept.scan_point_id, region="R1",
            spectrum_type=kept.spectrum_type, processing_level="derived", intensities=doubled,
            created_at=datetime(2000 if later_first else 2001, 1, 1),
        ))
        session.flush()
        scan = session.get(ScanORM, SCAN)
        where = dict(sol=f"{scan.sol.sol_number:04d}", target=scan.target, scan=scan.scan_name)
        points = [synthetic_id(9000, i) for i in range(2)]
        others = {k: v.copy() for k, v in map_fitting._load_point_spectra(session, points).items()}
    for method, channels in (("ml_test", [101]), (MASK_METHOD, [403])):
        CRMaskService().persist_masks(**where, database_path=database.url.database, despike_metadata={
            "method": method, "model_sha256": "a" * 64, "tau": {"R1": 3}, "masks": {"0": {"R1": channels}},
        })

    seen, inputs = {}, {}
    decide, prepare = map_hydration.decide_hydration, map_fitting._preprocess_r1_intensity
    monkeypatch.setattr(map_hydration, "decide_hydration",
                        lambda point, **kw: seen.setdefault(point["point_idx"], point) and decide(point, **kw))

    def capture(x, y, *args, **kwargs):
        inputs[len(inputs)] = y.copy()
        return prepare(x, y, *args, **kwargs)

    monkeypatch.setattr(map_fitting, "_preprocess_r1_intensity", capture)
    fitted = []
    with get_session_factory(database)() as session:
        MapFitService({}).run_map_fit(session, SCAN, ["hydration", "minerals"], [0, 1], {}, fitted.append,
                                      lambda *a: None, lambda *a: None, threading.Event())
    assert fitted[0].results["hydration"].screened and not fitted[1].results["hydration"].screened
    assert np.flatnonzero(seen[0]["hydration_masked"]).tolist() == [403 - 52]
    raw = np.frombuffer(map_fitting.zlib.decompress(doubled if later_first else original), dtype=np.float32)
    expected = np.round(raw[52:575].astype(float) * (1033 / 1000), 3)
    expected[49] = float(f"{expected[[48, 50]].mean():.3f}")
    assert np.array_equal(seen[0]["y"], expected)
    # The other domains read the row they read before.
    assert np.array_equal(inputs[0], (others[points[0]] * (1033 / 1000))[52:575])


def test_a_failure_inside_the_optimizer_is_not_a_non_detection(monkeypatch):
    y = scan_tests().arrays()["difference"][1].astype(float)
    assert _fit(y).status == "measured"

    def fail(*args, **kwargs):
        raise RuntimeError("no convergence")

    monkeypatch.setattr(fitting, "least_squares", fail)
    for masked in (None, np.zeros(X.size, bool)):
        failed = _fit(y, masked)
        assert (failed.status, failed.reason, failed.peaks) == ("not_assessed", "O-H fit failed", [])
        assert failed.screened is (masked is not None)


def test_equal_timestamps_keep_the_machine_mask_on_its_row(database):
    """Two R1 rows stored at one instant: a rerun replaces the mask the point view applies, and the map agrees."""
    from sherloc_pipeline.config import load_config
    from sherloc_pipeline.database.models import ScanORM, SpectrumORM
    from sherloc_pipeline.services import map_fitting
    from sherloc_pipeline.services.cr_masks import CRMaskService
    from sherloc_pipeline.web.routes.spectra import load_point_spectrum

    with get_session_factory(database).begin() as session:
        kept = session.get(SpectrumORM, synthetic_id(9000, 0, "R1"))
        session.add(SpectrumORM(
            id="00000000-0000-4000-8000-000000000001", scan_point_id=kept.scan_point_id, region="R1",
            spectrum_type=kept.spectrum_type, processing_level="derived", intensities=kept.intensities,
            created_at=kept.created_at,
        ))
        scan = session.get(ScanORM, SCAN)
        where = dict(sol=f"{scan.sol.sol_number:04d}", target=scan.target, scan=scan.scan_name)
        session.add(CosmicRayMaskORM(id=synthetic_id(9000, "old"), spectrum_id=kept.id, method="ml_test",
                                     model_sha256="a" * 64, tau=3, channel_indices=[100], n_flagged=1))
    for method, channels in (("ml_test", [101]), (MASK_METHOD, [403])):
        CRMaskService().persist_masks(**where, database_path=database.url.database, despike_metadata={
            "method": method, "model_sha256": "a" * 64, "tau": {"R1": 3}, "masks": {"0": {"R1": channels}},
        })
    with get_session_factory(database)() as session:
        rows = session.query(CosmicRayMaskORM).filter_by(method="ml_test").all()
        assert [(r.spectrum_id, r.channel_indices) for r in rows] == [(synthetic_id(9000, 0, "R1"), [101])]
        view = load_point_spectrum(session, session.get(ScanORM, SCAN), 0, "R1", "dark_subtracted", "ml", load_config())
        assert view.masked_channels == [101]
        parents = {}
        map_fitting._load_point_spectra(session, [synthetic_id(9000, 0)], mask_parents=parents)
        carrier = session.query(CosmicRayMaskORM).filter_by(method=MASK_METHOD).one().spectrum_id
        assert parents[synthetic_id(9000, 0)][0].id == carrier
