"""Exercise the fit on synthetic Loupe files, including persistence."""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from sherloc_pipeline.core.hydration_mask import MASK_METHOD, NOT_MEASURED_METHOD
from tests.synthetic_hydration import POINTS, run_pipeline


def test_hydration_from_loupe_files(tmp_path, stub_detector_factory):
    from sherloc_pipeline.visualization.plotting import configure_matplotlib

    # The first fit overlay sets process-wide font sizes. Both runs must
    # start with the same settings, including for the preprocessing plots.
    configure_matplotlib()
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

    previous, off = run_pipeline(tmp_path / "off", stub_detector_factory(), enabled=False)
    assert off.metadata["processing_status"] == "completed"
    assert "hydration_mask" not in off.metadata["preprocessing"]["despike"]
    assert _other_domains(db) == _other_domains(previous)
    compare_files(tmp_path / "off" / "results", tmp_path / "results")


def _other_domains(path):
    with sqlite3.connect(path) as conn:
        spectra = conn.execute("""
            SELECT p.point_index, s.region, s.spectrum_type, s.intensities FROM spectra s
            JOIN scan_points p ON p.id = s.scan_point_id ORDER BY 1, 2, 3
        """).fetchall()
        peaks = conn.execute("""
            SELECT p.point_index, s.region, f.fit_modality, f.center_cm1, f.center_nm, f.amplitude,
                   f.fwhm_cm1, f.fwhm_nm, f.snr, f.area, f.fit_quality, f.mineral_assignment, f.cr_mask_review
            FROM fitted_peaks f JOIN spectra s ON s.id = f.spectrum_id JOIN scan_points p ON p.id = s.scan_point_id
            WHERE f.fit_modality != 'hydration' ORDER BY 1, 2, 3, 4, 5
        """).fetchall()
    return spectra, peaks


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


def _file_projection(path, data):
    """Drop only the O-H parts of mixed results, timestamps and the global peak number.

    The synthetic target and scan names contain no commas or quotes. Keep
    all other bytes, including number formatting and line endings.
    """
    import re

    if path.name == "cr_masks.json":
        # The hydration section is the last top-level key.
        prefix, sep, _ = data.partition(b',\n  "hydration_mask":')
        return prefix + b"\n}" if sep else data
    if path.name.endswith(("_accepted_peaks.csv.schema.json", "_accepted_peaks_master.csv.schema.json")):
        return re.sub(rb'("generated_at": ")[^"]+(")', rb'\1\2', data)
    if path.name == "spatial_debug.csv" or (path.suffix == ".csv" and b"peak_ID" in data.split(b"\n", 1)[0]):
        header, *rows = data.splitlines(keepends=True)
        columns = header.rstrip().split(b",")
        omit = {b"hydration_OH", b"hydration_oh_snr", b"peak_ID"}
        result = [header]
        for i, line in enumerate(rows, 1):
            body = line.rstrip(b"\r\n")
            cells = body.split(b",")
            assert len(cells) == len(columns)
            if b"peak_ID" in columns:
                assert cells[columns.index(b"peak_ID")] == f"f{i}".encode()
                if cells[columns.index(b"modality")] == b"hydration":
                    continue
            result.append(b",".join(cell for key, cell in zip(columns, cells) if key not in omit) + line[len(body):])
        return b"".join(result)
    return data


def compare_files(before, after):
    """Compare the union, so a lost output fails just like a changed one."""
    def names(folder):
        return {p.relative_to(folder) for p in folder.rglob("*") if p.is_file()}

    old, new = names(before), names(after)
    changes = {}
    for path in sorted(old | new):
        a = (before / path).read_bytes() if path in old else None
        b = (after / path).read_bytes() if path in new else None
        if a == b:
            continue
        if path.parent.name == "hydration_fit" or path.name.endswith("_R1_hydration_summary.csv"):
            why = "point hydration fit, selection, summary or provenance"
        elif path.parent.name == "spatial_overlays" and "_hydration_OH_" in path.name:
            why = "map of accepted O-H bands"
        elif path.parent.name == "averages_fit" and "_R1_label-OH_" in path.name:
            why = "average over points with accepted O-H"
        else:
            assert a is not None and b is not None, path
            assert _file_projection(path, a) == _file_projection(path, b), path
            if path.name == "cr_masks.json":
                why = "added hydration_mask section only"
            elif path.name == "spatial_debug.csv":
                why = "hydration_OH and hydration_oh_snr only"
            elif path.suffix == ".json":
                why = "generated_at timestamp only"
            else:
                why = "hydration rows and global peak_ID only"
        changes[str(path)] = ("new" if a is None else "removed" if b is None else "changed", why)
    assert any(p.endswith("/cr_masks.json") for p in changes)
    return len(old), len(new), len(old | new) - len(changes), changes
