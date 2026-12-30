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
