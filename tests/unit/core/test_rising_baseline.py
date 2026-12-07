"""The two-part rising-baseline rule on synthetic R1 spectra."""

import numpy as np
import pandas as pd
import pytest

from sherloc_pipeline.config import load_config
from sherloc_pipeline.core import rising_baseline as rb
from sherloc_pipeline.core.baseline import BaselineParams

# A synthetic R1 axis with the instrument's range and channel count.
X = np.linspace(238.4, 4765.1, 523)
SIGMA = 10.0


def _noise(sigma=SIGMA, seed=7):
    return np.random.default_rng(seed).normal(0.0, sigma, size=X.shape)


def _oh_peak(amp=300.0):
    return amp * np.exp(-0.5 * ((X - 3400.0) / 120.0) ** 2)


def _ramp(slope_per_cm1):
    return slope_per_cm1 * np.clip(X - 750.0, 0.0, None)


def _stats(y, cfg=None):
    return rb.rising_baseline_stats(X, y, cfg or rb.RisingBaselineConfig())


def test_strong_rise_at_a_normal_level_is_flagged():
    r = _stats(100.0 + _ramp(0.2) + _oh_peak() + _noise())
    assert r.note == ""
    assert r.rise_rel > 0.923
    assert r.rise_noise > 2.0
    assert r.flagged


@pytest.mark.parametrize("sigma", [10.0, 0.5])
def test_gentle_rise_is_not_flagged_at_any_noise(sigma):
    """The gentle rise is small next to the baseline's level, however clean the spectrum."""
    r = _stats(100.0 + _ramp(0.005) + _oh_peak() + _noise(sigma))
    assert r.note == ""
    assert r.rise_rel < 0.923
    assert not r.flagged


def test_gentle_rise_at_low_noise_had_a_large_slope_statistic():
    """b_lowA is still reported; it no longer decides the flag."""
    r = _stats(100.0 + _ramp(0.005) + _oh_peak() + _noise(0.5))
    assert r.b_lowA > 2.7
    assert not r.flagged


def test_strong_rise_on_a_dark_point_is_not_flagged():
    """A steep relative rise whose size is within the noise is not flagged."""
    r = _stats(5.0 + _ramp(0.01) + _noise(20.0))
    assert r.note == ""
    assert r.rise_rel > 0.923
    assert r.rise_noise <= 2.0
    assert not r.flagged


def test_flat_spectrum_is_not_flagged():
    r = _stats(100.0 + _oh_peak() + _noise())
    assert r.note == ""
    assert abs(r.rise_rel) < 0.5
    assert not r.flagged


def test_hump_near_3200_with_rise_below_2800_is_flagged():
    """A broad hump in the hydration range whose low flank rises below 2800."""
    hump = 400.0 * np.exp(-0.5 * ((X - 3200.0) / 450.0) ** 2)
    r = _stats(100.0 + hump + _noise())
    assert r.note == ""
    assert r.flagged


def test_statistics_match_the_reference_formulas():
    """Baseline B: preprocessing's asPLS. Rise = mean B 2600-2800 - mean B 750-950."""
    from sherloc_pipeline.core.baseline import _baseline_aspls_with_weights, build_weight_vector_from_windows

    cfg = rb.RisingBaselineConfig()
    y = 100.0 + _ramp(0.05) + _oh_peak() + _noise(seed=3)
    w = build_weight_vector_from_windows(X, cfg.keep_windows, 1.0, cfg.keep_weight)
    _, base = _baseline_aspls_with_weights(pd.Series(y), cfg.baseline, w)
    B = base.to_numpy()
    d = np.diff(y[X >= 750.0])
    s = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    low = (X >= 750.0) & (X < 2800.0)
    rise = B[(X >= 2600.0) & (X < 2800.0)].mean() - B[(X >= 750.0) & (X <= 950.0)].mean()

    r = _stats(y, cfg)
    assert r.note == ""
    assert r.b_lowA == pytest.approx(np.polyfit(X[low] / 1000.0, B[low], 1)[0] / s, rel=1e-12)
    assert r.rise_rel == pytest.approx(rise / np.median(B[low]), rel=1e-12)
    assert r.rise_noise == pytest.approx(rise / s, rel=1e-12)


def test_both_parts_must_pass():
    y = 100.0 + _ramp(0.2) + _oh_peak() + _noise()
    r = _stats(y)
    assert r.flagged
    assert not _stats(y, rb.RisingBaselineConfig(rr_cut=r.rise_rel)).flagged
    assert not _stats(y, rb.RisingBaselineConfig(rise_noise_min=r.rise_noise)).flagged


def test_baseline_level_not_positive_gives_no_relative_rise_and_no_flag():
    r = _stats(-500.0 + _ramp(0.1) + _oh_peak() + _noise())
    assert r.rise_rel is None
    assert r.note == "baseline_level_not_positive"
    assert not r.flagged


def test_zero_noise_gives_no_statistic_and_no_flag():
    """Constant channel steps: MAD of the diffs is 0, so s = 0."""
    r = _stats(100.0 + 0.5 * X)
    assert (r.b_lowA, r.rise_rel, r.rise_noise) == (None, None, None)
    assert r.note == "noise_not_positive"
    assert not r.flagged


def test_non_finite_spectrum_gives_no_statistic_and_no_flag():
    y = 100.0 + _noise()
    y[200] = np.nan
    r = _stats(y)
    assert (r.b_lowA, r.rise_rel, r.rise_noise) == (None, None, None)
    assert r.note == "non_finite_spectrum"
    assert not r.flagged


def test_range_outside_the_axis_gives_no_statistic():
    cfg = rb.RisingBaselineConfig(range_cm1=(5000.0, 6000.0))
    r = _stats(100.0 + _noise(), cfg)
    assert r.b_lowA is None
    assert r.note == "range_too_few_channels"
    assert not r.flagged


def test_config_defaults():
    cfg = load_config()
    block = cfg.fitting["hydration_rising_baseline"]
    assert block["enabled"] is True
    assert float(block["rr_cut"]) == 0.923
    assert float(block["rise_noise_min"]) == 2.0
    assert [float(v) for v in block["range_cm1"]] == [750.0, 2800.0]
    assert [float(v) for v in block["start_window_cm1"]] == [750.0, 950.0]
    assert [float(v) for v in block["end_window_cm1"]] == [2600.0, 2800.0]
    assert float(block["noise_from_cm1"]) == 750.0

    c = rb.RisingBaselineConfig.from_config(cfg)
    assert c.enabled is True
    assert c.rr_cut == 0.923
    assert c.rise_noise_min == 2.0
    assert c.range_cm1 == (750.0, 2800.0)
    assert c.start_window_cm1 == (750.0, 950.0)
    assert c.end_window_cm1 == (2600.0, 2800.0)
    assert c.noise_from_cm1 == 750.0
    # The baseline is preprocessing's asPLS, with preprocessing's settings.
    bl = cfg.preprocessing["baseline"]
    assert c.baseline == BaselineParams(
        lam=float(bl["lam"]), asymmetric_coef=float(bl["asymmetric_coef"]),
        iters=int(bl["iters"]), diff_order=int(bl["diff_order"]), tol=float(bl["tol"]),
    )
    assert c.keep_windows == tuple(tuple(float(v) for v in w) for w in bl["keep_windows"])
    assert c.keep_weight == float(bl["keep_weight"])


def test_missing_block_defaults_on():
    cfg = load_config()
    cfg.fitting = {k: v for k, v in cfg.fitting.items() if k != "hydration_rising_baseline"}
    c = rb.RisingBaselineConfig.from_config(cfg)
    assert c.enabled is True
    assert (c.rr_cut, c.rise_noise_min) == (0.923, 2.0)


def test_switch_off_from_config():
    cfg = load_config()
    cfg.fitting = dict(cfg.fitting)
    cfg.fitting["hydration_rising_baseline"] = {"enabled": False}
    assert rb.RisingBaselineConfig.from_config(cfg).enabled is False
