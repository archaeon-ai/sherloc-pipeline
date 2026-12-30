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


def test_settings_are_the_batch_values_and_respect_overrides():
    from types import SimpleNamespace

    x = np.array([2700, 2800, 3000, 3800, 3900, 3950])
    settings = hydration_settings(x, SimpleNamespace(fitting={}, preprocessing={}))
    assert settings["oh_roi"] == (2800, 3900)
    assert settings["oh_mask"].tolist() == [False, True, True, True, True, False]
    assert settings["n_edge"] == 5
    assert settings["prefit_min_snr"] == settings["fit_cfg_oh"]["min_snr"] == 3
    assert settings["r2_min"] == settings["fit_cfg_oh"]["r_squared_min"] == 0.25
    assert (settings["center_lo"], settings["center_hi"]) == (3000, 3900)
    assert settings["fit_cfg_oh"]["max_peaks"] == 2
    assert settings["fit_cfg_oh"]["fit_fwhm_min_initial_cm1"] == 50
    assert settings["fit_cfg_oh"]["filter_fwhm_min_cm1"] == 50
    assert settings["fit_cfg_oh"]["fwhm_max_cm1"] == 300
    overrides = dict(
        hydration_max_peaks=1, hydration_prefit_min_snr=2.1, hydration_min_snr=3.1, hydration_r2_min=0.4,
        hydration_fit_range=[3000, 3800], hydration_center_range=[3100, 3700], hydration_fwhm_min_cm1=60,
        hydration_fwhm_max_cm1=240, slit_pref_weight=0.7,
    )
    cfg = SimpleNamespace(fitting=overrides, preprocessing={})
    settings = hydration_settings(x, cfg)
    assert settings["oh_roi"] == (3000, 3800)
    assert settings["oh_mask"].tolist() == [False, False, True, True, False, False]
    assert settings["prefit_min_snr"] == 2.1
    assert settings["r2_min"] == 0.4
    assert (settings["center_lo"], settings["center_hi"]) == (3100, 3700)
    assert settings["fit_cfg_oh"] == {
        **overrides, "max_peaks": 1, "min_snr": 3.1, "r_squared_min": 0.4, "slit_pref_weight": 0,
        "fit_fwhm_min_initial_cm1": 60, "filter_fwhm_min_cm1": 60, "fwhm_max_cm1": 240,
    }
    assert cfg.fitting["slit_pref_weight"] == 0.7


def test_baseline_statistics_see_the_full_row():
    from sherloc_pipeline.core.rising_baseline import rising_baseline_stats

    settings = hydration_settings(X, load_config())
    for y in (np.zeros_like(X), np.maximum(0, X - 900) + np.cos(X) + 50):
        point = {"point_idx": 4, "y": y, "hydration_masked": (X > 2660) & (X < 3730)}
        rb = rising_baseline_stats(X, y, settings["rising_baseline"])
        result = decide_hydration(point, **settings)
        row = result.summary_row
        for field in ("b_lowA", "rise_rel", "rise_noise"):
            expected = getattr(rb, field)
            assert row[field] == (expected if expected is not None else "")
        assert row["rising_baseline_flagged"] == rb.flagged
        assert row["oh_assessed"] == (not rb.flagged)
        assert row["rising_baseline_note"] == ("skipped_rising_baseline" if rb.flagged else rb.note)
        skipped = decide_hydration(point, **settings, rising_baseline_skip="input_baselined").summary_row
        assert skipped["rising_baseline_note"] == "input_baselined" and skipped["oh_assessed"]


def test_fit_window_and_storage_boundaries(monkeypatch):
    from sherloc_pipeline.core import fitting
    from sherloc_pipeline.models.fitting import FitResult, PeakFit

    x = np.arange(1900., 4010., 10.)
    settings = hydration_settings(x, load_config())
    settings["rising_baseline"] = None
    inside = settings["oh_mask"]
    point = {"point_idx": 7, "y": np.zeros_like(x)}
    candidates = [PeakFit(c, 10., 50., 21., 40., 8., True, True, True, pass_sharpness=c!=3300)
                  for c in (2999.99, 3000, 3300, 3900, 3900.01)]
    calls = []

    def fit(x, y, cfg, roi, noise):
        calls.append((x, y))
        return FitResult(candidates, 0.25, 0., 1, []), y, y

    monkeypatch.setattr(fitting, "fit_hydration_spectrum", fit)
    decision = decide_hydration(point, **settings)
    assert [p.m_cm1 for p in decision.peaks] == [3000, 3900]
    assert "oh_assessed" not in decision.summary_row
    # Zero noise bypasses the pre-fit ratio. Exactly ten samples can reach the solver.
    for n in (9, 10):
        mask = inside.copy()
        mask[np.flatnonzero(inside)[:n]] = False
        decision = decide_hydration({**point, "hydration_masked": mask}, **settings)
        assert decision.summary_row["oh_channels_masked"] == int(inside.sum()) - n
        if n < 10:
            assert decision.not_measured == np.flatnonzero(inside).tolist()
            assert decision.summary_row["oh_not_measured"] == "window" and len(calls) == 1
        else:
            assert len(calls) == 2 and np.array_equal(calls[-1][0], x[~mask])
            assert decision.summary_row["oh_not_measured"] == "3000.0;3900.0"
            assert decision.summary_row["oh_low_height"] == ""
            expected = (abs(x - 3000) <= 25) | (abs(x - 3900) <= 25)
            assert decision.not_measured == np.flatnonzero(expected).tolist()


@pytest.mark.parametrize(("coverage", "expected"), [
    ("gap", []), ("full", [3200]), ("unscreened", [3200, 3650]),
])
def test_size_log_applies_both_checks_to_the_comparison_model(tmp_path, monkeypatch, coverage, expected):
    """Only the comparison model's own surviving rows can give a kept_by mark."""
    import json

    from sherloc_pipeline.core import fitting
    from sherloc_pipeline.models.fitting import FitResult, PeakFit

    kwargs = hydration_settings(X, load_config())
    y = 10 + np.sin(X) + 30 * np.exp(-4 * np.log(2) * ((X-3200)/130)**2)
    mask = dict(gap=abs(X - 3200) <= 23, full=np.zeros_like(X, bool), unscreened=None)[coverage]
    # The selected model has one wide line. The comparison fit uses a
    # narrower line at the same center, plus a component on noise alone.
    band = PeakFit(3200, 30, 130, 55, 4000, 30, True, True, True)
    rows = [dict(center_cm1=c, fwhm_cm1=w, snr=5, pass_sharpness=True, pass_r2=True)
            for c, w in [(3200, 50), (3650, 70)]]

    def fit(x, y, *args):
        selection = dict(ftest_size=2, ftest_peaks=rows, aicc_size=1)
        return FitResult([band], 0.9, 10, 100, [], selection=selection), y, np.zeros_like(y)

    monkeypatch.setattr(fitting, "fit_hydration_spectrum", fit)
    with patch("sherloc_pipeline.visualization.fitting_plots.plot_fit_overlay"):
        point = dict(point_idx=1, y=y, hydration_masked=mask)
        result = _fit_point_hydration(
            point, **kwargs, sol="0001", target="Synthetic", scan="scan", out_dir=str(tmp_path),
            oh_plot=(2600, 4000), plot_mask_oh=(X >= 2600) & (X <= 4000),
        )
    assert [p["center_cm1"] for p in result["accepted_peaks"]] == [3200]
    log = json.loads(next(tmp_path.glob("*_sizes.json")).read_text())
    assert log["aicc_size"] == 1 and log["ftest_size"] == 2
    assert [p["center_cm1"] for p in log["ftest_peaks"]] == expected


def _no_convergence(*args, **kwargs):
    raise RuntimeError("no convergence")


@pytest.mark.parametrize("masked", [None, np.zeros(X.size, bool)], ids=["unscreened", "screened"])
def test_a_failed_optimization_is_not_assessed(tmp_path, monkeypatch, masked):
    """No model was obtained, so the row must not say that no O-H band was found."""
    from sherloc_pipeline.core import fitting

    kwargs = hydration_settings(X, load_config())
    point = {"point_idx": 1, "y": scan_tests().arrays()["difference"][1].astype(float), "hydration_masked": masked}
    assert decide_hydration(point, **kwargs).summary_row["oh_detected"] is True
    monkeypatch.setattr(fitting, "least_squares", _no_convergence)
    summary = decide_hydration(point, **kwargs).summary_row
    assert summary["oh_assessed"] is False and summary["rising_baseline_flagged"] is False
    assert [summary[k] for k in ("oh_detected", "oh_r2", "oh_n_accepted")] == ["", "", ""]

    old = tmp_path / "0001_Synthetic_scan_R1_point1_hydration_peaks.csv"
    old.write_text("center_cm1\n3400\n")
    result = _fit_point_hydration(
        point, **kwargs, sol="0001", target="Synthetic", scan="scan", out_dir=str(tmp_path),
        oh_plot=(2600, 4000), plot_mask_oh=(X >= 2600) & (X <= 4000),
    )
    assert "not_measured" not in result and not result["accepted_peaks"] and not old.exists()
    assert result["warnings"] == ["Point 1: O-H not assessed. O-H fit failed."]


def test_a_fit_without_an_acceptable_model_is_assessed(monkeypatch):
    """Every size was fitted and set aside as merged or too weak: no band, not a failure."""
    from sherloc_pipeline.core import fitting

    kwargs = hydration_settings(X, load_config())
    assert kwargs["fit_cfg_oh"]["parsimony"]["reject_merged_candidates"]
    point = {"point_idx": 1, "y": scan_tests().arrays()["difference"][1].astype(float)}
    monkeypatch.setattr(fitting, "_merge_would_drop", lambda *args: True)
    decision = decide_hydration(point, **kwargs)
    assert decision.not_measured == [] and decision.summary_row["oh_assessed"] is True
    assert decision.summary_row["oh_detected"] is False
