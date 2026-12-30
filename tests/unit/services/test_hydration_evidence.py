"""What an O-H summary, run marker and stored channel intervals describe."""

import json

import numpy as np
import pytest

from sherloc_pipeline.core import fitting
from sherloc_pipeline.core.hydration import decide_hydration, hydration_settings
from sherloc_pipeline.core.hydration_mask import HydrationMaskConfig
from sherloc_pipeline.services.fitting import _attach_hydration_masks
from tests.unit.services.test_hydration_mask import FIRST, X, _config, _fit, _masks, scan_tests


def test_summary_and_marker(tmp_path):
    cfg = _config()
    masks, frame = _masks(scan_tests(), cfg)
    result, bands, summary = _fit(tmp_path, frame, cfg, masks)
    marker = json.loads(next((tmp_path / "hydration_fit").glob("*_fit_run.json")).read_text())
    digest = HydrationMaskConfig.from_config(cfg).digest()
    assert marker["input"]["hydration_mask"] == result.metadata["not_measured"]["model_sha256"] == digest
    assert marker["input"]["despiked"]
    assert result.metadata["not_measured"]["tau"] == {"R1": 3.0}
    missing = result.metadata["not_measured"]["masks"]
    assert np.isnan(summary.at[0, "oh_low_height"])
    assert abs(summary.at[0, "oh_not_measured"] - 3450) < 15
    assert abs(summary.at[2, "oh_low_height"] - 3780) < 20
    assert np.isnan(summary.at[2, "oh_not_measured"])
    assert missing["0"]["R1"] and not missing["2"]["R1"]
    assert 0 not in bands and 2 not in bands and 1 in bands
    assert not (tmp_path / "hydration_fit" / "0001_Made_scan_R1_point0_hydration_peaks.csv").exists()


def test_pre_fit_gate_cannot_see_the_excluded_ray(monkeypatch):
    cfg = _config()
    masks, frame = _masks(scan_tests(), cfg)
    settings = hydration_settings(X, cfg)
    masked = np.isin(np.arange(X.size) + FIRST, masks[4])
    assert masked.any()

    def unexpected(*args):
        pytest.fail("a masked ray passed the pre-fit gate")

    monkeypatch.setattr(fitting, "fit_hydration_spectrum", unexpected)
    decision = decide_hydration(dict(point_idx=4, y=frame[4].to_numpy(), hydration_masked=masked), **settings)
    assert decision.summary_row["oh_r2"] == "" and not decision.not_measured


def test_mask_row_count_and_channel_order():
    point = {"point_idx": 7}
    with pytest.raises(ValueError, match="R1 frame"):
        _attach_hydration_masks([point], {7: [402]}, X.size - 1, _config())
    channels = _attach_hydration_masks([point], {7: [402]}, X.size, _config())
    assert channels.size == X.size
    assert np.flatnonzero(point["hydration_masked"]).tolist() == [402 - FIRST]


def test_preprocessing_preserves_the_detector_input(tmp_path, preprocessing_service_with_stub, monkeypatch):
    from sherloc_pipeline.core import mask_application
    from sherloc_pipeline.core.data_ingestion import DataIngestion
    from sherloc_pipeline.services import preprocessing
    from sherloc_pipeline.services.pipeline import _run_hydration_masks
    from tests.synthetic_hydration import SCAN, SOL, TARGET, write_workspace

    root = tmp_path / "data"
    work = write_workspace(root)
    cfg = _config()
    io = DataIngestion(base_data_dir=root, results_dir=tmp_path / "results", sol=SOL, target=TARGET, scan=SCAN)
    frames = io.process_raw_spectra(work)
    before = frames["R1"].copy()
    raw_dark = io.load_active_dark_planes(work)["dark"]["R1"].copy()
    make = preprocessing._hydration_mask_metadata
    apply = mask_application.apply_masks_to_r1_frame
    sequence = []

    def trace(frame, dark, selected, config):
        assert frame.equals(before)
        np.testing.assert_array_equal(dark, raw_dark)
        sequence.append("mask")
        return make(frame, dark, selected, config)

    def replace(*args):
        sequence.append("replace")
        return apply(*args)

    monkeypatch.setattr(preprocessing, "_hydration_mask_metadata", trace)
    monkeypatch.setattr(mask_application, "apply_masks_to_r1_frame", replace)
    result = preprocessing_service_with_stub._run_ml_despike(
        ingestion=io, working_dir=work, normalized_spectra=frames, sol=SOL, target=TARGET, scan=SCAN,
        generate_plots=False, despike_example_point=0, config=cfg,
    )
    assert sequence == ["mask", "replace"]
    assert frames["R1"].equals(before) and not frames["R1_despiked"].equals(before)
    masks = result["hydration_mask"]
    assert masks["tau"] == {"R1": 5.0} and masks["holes_from"] == "laser_off_frames"
    assert masks["model_sha256"] == HydrationMaskConfig.from_config(cfg).digest()
    assert masks["method"] == "hydration_mask_v1"
    assert masks == json.loads(next(tmp_path.rglob("cr_masks.json")).read_text())["hydration_mask"]
    lookup = _run_hydration_masks({"preprocessing": {"despike": result}})
    assert lookup[3] and lookup[4] and lookup[10] and not lookup[0]
    assert all(2650 < X[ch - FIRST] < 4050 for channels in lookup.values() for ch in channels)
    assert _run_hydration_masks({}) is None


def test_mineral_input_is_the_original_normalized_branch(tmp_path):
    import pandas as pd
    from unittest.mock import patch

    from sherloc_pipeline.services.fitting import FittingService
    from sherloc_pipeline.services.runtime import RuntimeContext
    from tests.synthetic_hydration import SCAN, SOL, TARGET, write_workspace

    data = tmp_path / "data"
    write_workspace(data)
    results = tmp_path / "results"
    folder = results / TARGET / f"{SOL}_{SCAN}"
    folder.mkdir(parents=True)
    original = np.sin(X)
    for suffix, values in [("normalized_baselined", original), ("normalized_despiked_baselined", original + 1e3)]:
        pd.DataFrame({"raman_shift": X, "0": values}).to_csv(
            folder / f"{SOL}_{TARGET}_{SCAN}_R1_{suffix}.csv", index=False,
        )
    service = FittingService(context=RuntimeContext.bootstrap(data_dir=data, results_dir=results, config=_config()))

    with patch.object(service, "_run_parallel", wraps=service._run_parallel) as run:
        service.fit_minerals(SOL, TARGET, SCAN)
    inputs = run.call_args.args[1]
    np.testing.assert_allclose(inputs[0]["y"], original, atol=1e-12)


def test_disabled_mask_has_no_screening_provenance(tmp_path):
    scan = scan_tests()
    masks, frame = _masks(scan, _config())
    disabled = _config(hydration_mask={"enabled": False})
    assert _masks(scan, disabled)[0] is None
    result, _, summary = _fit(tmp_path, frame, disabled, masks)
    assert "not_measured" not in result.metadata and "oh_channels_masked" not in summary
    marker = json.loads(next((tmp_path / "hydration_fit").glob("*_fit_run.json")).read_text())
    assert marker["input"]["hydration_mask"] is None


def test_skipped_point_has_no_measurement_row(tmp_path):
    cfg = _config()
    masks, frame = _masks(scan_tests(), cfg)
    frame[3] = 30 + .15 * np.maximum(X - 900, 0) + np.cos(X)
    result, _, summary = _fit(tmp_path, frame, cfg, masks)
    assert summary.at[3, "rising_baseline_flagged"]
    assert result.metadata["points_not_assessed"] == 1
    assert result.metadata["not_measured"]["masks"]["3"]["R1"] is None
    assert not summary.at[0, "oh_detected"] and summary.at[0, "oh_n_accepted"] == 0
    assert summary.at[1, "oh_detected"] and summary.at[1, "oh_n_accepted"] == 1


def test_padding_outside_the_fit_range_does_not_count_as_a_fitted_gap():
    cfg = _config()
    y = scan_tests().arrays()["difference"][1].astype(float)
    masked = (X > 2650) & (X < 2750)
    point = {"point_idx": 9, "y": y, "hydration_masked": masked}
    answer = decide_hydration(point, **hydration_settings(X, cfg))
    assert masked.any() and answer.summary_row["oh_channels_masked"] == 0


def test_failed_fits_are_counted_as_not_assessed(tmp_path, monkeypatch):
    from sherloc_pipeline.core import fitting

    def fail(*args, **kwargs):
        raise RuntimeError("no convergence")

    cfg = _config()
    masks, frame = _masks(scan_tests(), cfg)
    monkeypatch.setattr(fitting, "least_squares", fail)
    result, _, summary = _fit(tmp_path, frame, cfg, masks)
    failed = summary.index[~summary["oh_assessed"].astype(bool)]
    assert len(failed) and not summary["rising_baseline_flagged"].any()
    assert summary.loc[failed, "oh_detected"].isna().all()
    assert result.metadata["points_not_assessed"] == len(failed)
    assert {p for p, m in result.metadata["not_measured"]["masks"].items() if m["R1"] is None} == set(map(str, failed))
    assert sum("O-H fit failed" in w for w in result.warnings) == len(failed)
