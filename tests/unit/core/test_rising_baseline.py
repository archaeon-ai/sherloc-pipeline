"""The rising-baseline statistic b_lowA on synthetic R1 spectra."""

import numpy as np
import pytest

from sherloc_pipeline.config import load_config
from sherloc_pipeline.core.baseline import BaselineParams
from sherloc_pipeline.core.rising_baseline import RisingBaselineConfig, rising_baseline_slope

# A synthetic R1 axis with the instrument's range and channel count.
X = np.linspace(238.4, 4765.1, 523)
SIGMA = 10.0


def _noise(seed=7):
    return np.random.default_rng(seed).normal(0.0, SIGMA, size=X.shape)


def _oh_peak(amp=300.0):
    return amp * np.exp(-0.5 * ((X - 3400.0) / 120.0) ** 2)


def _flag(y, cfg=None):
    cfg = cfg or RisingBaselineConfig()
    b, note = rising_baseline_slope(X, y, cfg)
    return b, note, (b is not None and b > cfg.cut)


def test_strong_rise_is_flagged():
    y = 100.0 + 0.2 * np.clip(X - 750.0, 0.0, None) + _oh_peak() + _noise()
    b, note, flagged = _flag(y)
    assert note == ""
    assert b > 10.0
    assert flagged


def test_gentle_rise_is_not_flagged():
    y = 100.0 + 0.005 * np.clip(X - 750.0, 0.0, None) + _oh_peak() + _noise()
    b, note, flagged = _flag(y)
    assert note == ""
    assert 0.0 < b < 2.7
    assert not flagged


def test_flat_spectrum_is_not_flagged():
    y = 100.0 + _oh_peak() + _noise()
    b, note, flagged = _flag(y)
    assert note == ""
    assert abs(b) < 1.0
    assert not flagged


def test_hump_near_3200_with_rise_below_2800_is_flagged():
    """A broad hump in the hydration range that starts rising below 2800."""
    hump = 400.0 * np.exp(-0.5 * ((X - 3200.0) / 450.0) ** 2)
    y = 100.0 + hump + _noise()
    b, note, flagged = _flag(y)
    assert note == ""
    assert flagged


def test_statistic_matches_reference_formula():
    """b_lowA = polyfit(x/1000, B, 1)[0] / s over the range, s from diffs >= 750."""
    from sherloc_pipeline.core.baseline import _baseline_aspls_with_weights, build_weight_vector_from_windows
    import pandas as pd

    cfg = RisingBaselineConfig()
    y = 100.0 + 0.05 * np.clip(X - 750.0, 0.0, None) + _oh_peak() + _noise(3)
    w = build_weight_vector_from_windows(X, cfg.keep_windows, 1.0, cfg.keep_weight)
    _, base = _baseline_aspls_with_weights(pd.Series(y), cfg.baseline, w)
    B = base.to_numpy()
    d = np.diff(y[X >= 750.0])
    s = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    low = (X >= 750.0) & (X < 2800.0)
    expected = np.polyfit(X[low] / 1000.0, B[low], 1)[0] / s

    b, note = rising_baseline_slope(X, y, cfg)
    assert note == ""
    assert b == pytest.approx(expected, rel=1e-12)


def test_zero_noise_gives_no_statistic_and_no_flag():
    """Constant channel steps: MAD of the diffs is 0, so s = 0."""
    y = 100.0 + 0.5 * X
    b, note, flagged = _flag(y)
    assert b is None
    assert note == "noise_not_positive"
    assert not flagged


def test_non_finite_spectrum_gives_no_statistic_and_no_flag():
    y = 100.0 + _noise()
    y[200] = np.nan
    b, note, flagged = _flag(y)
    assert b is None
    assert note == "non_finite_spectrum"
    assert not flagged


def test_range_outside_the_axis_gives_no_statistic():
    cfg = RisingBaselineConfig(range_cm1=(5000.0, 6000.0))
    b, note, flagged = _flag(100.0 + _noise(), cfg)
    assert b is None
    assert note == "range_too_few_channels"
    assert not flagged


def test_config_defaults():
    cfg = load_config()
    block = cfg.fitting["hydration_rising_baseline"]
    assert block["enabled"] is True
    assert float(block["cut"]) == 2.7
    assert [float(v) for v in block["range_cm1"]] == [750.0, 2800.0]
    assert float(block["noise_from_cm1"]) == 750.0

    rb = RisingBaselineConfig.from_config(cfg)
    assert rb.enabled is True
    assert rb.cut == 2.7
    assert rb.range_cm1 == (750.0, 2800.0)
    assert rb.noise_from_cm1 == 750.0
    # The baseline is preprocessing's asPLS, with preprocessing's settings.
    bl = cfg.preprocessing["baseline"]
    assert rb.baseline == BaselineParams(
        lam=float(bl["lam"]), asymmetric_coef=float(bl["asymmetric_coef"]),
        iters=int(bl["iters"]), diff_order=int(bl["diff_order"]), tol=float(bl["tol"]),
    )
    assert rb.keep_windows == tuple(tuple(float(v) for v in w) for w in bl["keep_windows"])
    assert rb.keep_weight == float(bl["keep_weight"])


def test_missing_block_defaults_on():
    cfg = load_config()
    cfg.fitting = {k: v for k, v in cfg.fitting.items() if k != "hydration_rising_baseline"}
    rb = RisingBaselineConfig.from_config(cfg)
    assert rb.enabled is True
    assert rb.cut == 2.7


def test_switch_off_from_config():
    cfg = load_config()
    cfg.fitting = dict(cfg.fitting)
    cfg.fitting["hydration_rising_baseline"] = {"enabled": False}
    assert RisingBaselineConfig.from_config(cfg).enabled is False
