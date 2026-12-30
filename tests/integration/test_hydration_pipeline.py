"""Exercise the fit on synthetic Loupe files, including persistence."""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from sherloc_pipeline.core.hydration_mask import MASK_METHOD, NOT_MEASURED_METHOD
from tests.synthetic_hydration import POINTS, run_pipeline


def test_hydration_from_loupe_files(tmp_path, stub_detector_factory):
    db, result = run_pipeline(tmp_path, stub_detector_factory())
    assert result.metadata["processing_status"] == "completed"
    root = Path(result.metadata["results_path"])
    rows = pd.read_csv(next(root.glob("*_hydration_summary.csv"))).set_index("point")
    assert len(rows) == POINTS
    assert rows.at[2, "oh_low_height"] > 3700
    assert 3400 < float(rows.at[3, "oh_not_measured"]) < 3500
    assert rows.at[4, "oh_not_measured"] == "window"
    assert not rows.at[5, "oh_assessed"] and rows.at[5, "rising_baseline_flagged"]
    assert np.isnan(rows.at[6, "oh_r2"])  # below the pre-fit threshold
    assert rows.at[7, "oh_r2"] < 0.25
    assert rows.at[8, "oh_r2"] > 0.9 and not rows.at[8, "oh_detected"]  # center below 3000
    assert rows.at[14, "oh_detected"] and float(rows.at[14, "oh_not_measured"]) > 3600

    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(DISTINCT photodiode_mean) FROM scan_points").fetchone()[0] == POINTS
        assert conn.execute("SELECT COUNT(DISTINCT fit_modality) FROM fitted_peaks").fetchone()[0] == 4
        peaks = conn.execute("""
            SELECT p.point_index, f.snr FROM fitted_peaks f
            JOIN spectra s ON s.id = f.spectrum_id JOIN scan_points p ON p.id = s.scan_point_id
            WHERE f.fit_modality = 'hydration' ORDER BY p.point_index
        """).fetchall()
        assert [point for point, _ in peaks] == [0, 1, 9, 12, 12, 13, 14, 15]
        assert peaks[0][1] >= 3 and 2 <= peaks[1][1] < 3
        counts = dict(conn.execute("SELECT method, COUNT(*) FROM cosmic_ray_masks GROUP BY method"))
        assert counts.pop(MASK_METHOD) == POINTS
        assert counts.pop(NOT_MEASURED_METHOD) == POINTS - 1
        assert sum(counts.values()) == 3 * POINTS

        _compare_workbench(conn, root, result.metadata["preprocessing"]["despike"]["hydration_mask"]["masks"])
        _compare_map(conn, db)


def _compare_workbench(conn, root, masks):
    """A user who submits the batch input should recover every stored band."""
    from sherloc_pipeline.config import load_config
    from sherloc_pipeline.models.interactive import FitRequest
    from sherloc_pipeline.web.routes.processing import interactive_steps

    config = load_config()
    steps = interactive_steps(config)
    settings = config.fitting
    request = {"fitting": {
        "domain": "hydration", "model_selection": "aicc", "min_snr": settings["hydration_min_snr"],
        "max_peaks": settings["hydration_max_peaks"], "wavenumber_range": settings["hydration_fit_range"],
        "fwhm_bounds": [settings["hydration_fwhm_min_cm1"], settings["hydration_fwhm_max_cm1"]],
    }}
    frame = pd.read_csv(next(root.glob("*_R1_normalized_despiked.csv")))
    for i in range(POINTS):
        response = steps.fit(FitRequest(
            wavenumber=frame.raman_shift.tolist(), intensity=frame[str(i)].tolist(), params=request,
            hydration_masked_positions=[ch - 52 for ch in masks[str(i)]["R1"]],
        )).response
        check = response.hydration_batch_check
        assert check and not check.setting_differences
        assert len(check.bands) == len(response.peaks)
        if i in (3, 4):
            assert check.outcome == "not_measured"
        if i == 5:
            assert check.outcome == "not_assessed"
        live = sorted(
            (peak.center_cm1, peak.fwhm_cm1, peak.snr, peak.amplitude)
            for peak, band in zip(response.peaks, check.bands) if band.kept
        )
        stored = _bands(conn, i)
        # The batch CSV writer and reader round the last binary digits.
        np.testing.assert_allclose(live, stored, atol=1e-12, rtol=1e-12, err_msg=f"point {i}")


def _bands(conn, i):
    return conn.execute("""
        SELECT f.center_cm1, f.fwhm_cm1, f.snr, f.amplitude FROM fitted_peaks f
        JOIN spectra s ON s.id = f.spectrum_id JOIN scan_points p ON p.id = s.scan_point_id
        WHERE f.fit_modality = 'hydration' AND p.point_index = ? ORDER BY f.center_cm1
    """, (i,)).fetchall()


def _compare_map(conn, db):
    import threading

    from sherloc_pipeline.config import load_config
    from sherloc_pipeline.database.connection import get_engine, get_session
    from sherloc_pipeline.services.map_fitting import MapFitService

    cfg = load_config()
    service = MapFitService({"fitting": cfg.fitting, "preprocessing": cfg.preprocessing})
    scan_id = conn.execute("SELECT id FROM scans").fetchone()[0]
    results = []
    engine = get_engine(db)
    with get_session(engine) as session:
        service.run_map_fit(session, scan_id, ["hydration"], None, {}, results.append,
                            lambda *a: None, lambda *a: None, threading.Event())
    engine.dispose()
    assert len(results) == POINTS
    for i, point in enumerate(results):
        outcome = point.results["hydration"]
        assert point.point_index == i and outcome.screened
        stored = _bands(conn, i)
        assert len(outcome.peaks) == len(stored)
        expected = "measured" if any(b[2] >= 3 for b in stored) else "below_threshold"
        assert outcome.status == {3: "not_measured", 4: "not_measured", 5: "not_assessed"}.get(i, expected)
        if i in (3, 4, 5, 14):
            assert outcome.reason
        for actual, (center, width, snr, _) in zip(sorted(outcome.peaks, key=lambda p: p["center_cm1"]), stored):
            assert abs(actual["center_cm1"] - center) <= 0.5
            assert abs(actual["fwhm_cm1"] / width - 1) <= 0.02
            assert abs(actual["snr"] / snr - 1) <= 0.02
