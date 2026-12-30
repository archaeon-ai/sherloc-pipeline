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
