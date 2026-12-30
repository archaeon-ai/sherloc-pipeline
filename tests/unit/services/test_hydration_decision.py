"""The file-free hydration decision and the point worker must agree exactly."""

from unittest.mock import patch

import numpy as np
import pytest

from sherloc_pipeline.config import load_config
from sherloc_pipeline.core.hydration import decide_hydration, hydration_settings
from sherloc_pipeline.core.hydration_mask import hydration_masks
from sherloc_pipeline.services.fitting import _fit_point_hydration
from tests.unit.services.test_hydration_mask import X, scan_tests


@pytest.mark.parametrize("index", [0, 1, 2, 3, 5, 6])
def test_worker_uses_the_shared_decision(tmp_path, index):
    cfg = load_config()
    kwargs = hydration_settings(X, cfg)
    data = scan_tests().arrays()
    masks = hydration_masks(X, data["difference"], data["dark"], kwargs["hydration_mask"])
    point = {"point_idx": index, "y": data["despiked"][index].astype(float), "hydration_masked": masks[index]}
    expected = decide_hydration(point, **kwargs)
    with patch("sherloc_pipeline.visualization.fitting_plots.plot_fit_overlay") as plot:
        result = _fit_point_hydration(
            point, **kwargs, sol="0001", target="Synthetic", scan="scan", out_dir=str(tmp_path),
            oh_plot=(2600, 4000), plot_mask_oh=(X >= 2600) & (X <= 4000),
        )
    assert expected.summary_row == result["summary_row"]
    assert expected.not_measured == result.get("not_measured")
    assert [(p.m_cm1, p.a, p.fwhm, p.snr) for p in expected.peaks] == [
        (p["center_cm1"], p["amplitude_a"], p["fwhm_cm1"], p["snr"]) for p in result["accepted_peaks"]
    ]
    assert plot.called == bool(expected.peaks)
    if expected.peaks:
        x, y, _, fit, model = plot.call_args.args[:5]
        assert np.array_equal(x, X)
        assert fit.r2 == expected.result.r2
        assert np.array_equal(np.isnan(y), masks[index] & kwargs["oh_mask"])
        assert np.array_equal(model[expected.use], expected.model)
        assert not model[~expected.use].any()
        assert np.array_equal(y[expected.use][kwargs["oh_mask"][expected.use]],
                              (point["y"][expected.use] - expected.line)[kwargs["oh_mask"][expected.use]])
