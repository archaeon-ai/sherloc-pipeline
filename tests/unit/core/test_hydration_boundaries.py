"""Small arrays isolating the decisions about a single run of detector samples."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import poisson

from sherloc_pipeline.core import hydration_mask as hm

CFG = hm.HydrationMaskConfig()


def test_frame_and_channel_offsets_and_laser_off_noise_floor():
    # Most channels have unit MAD. Channel 3 has no intrinsic variation,
    # and channel 4 has ten times the usual scatter.
    a = np.tile(np.array([-2., -1., -1., 0., 0., 0., 1., 1., 2.])[:, None], (1, 20))
    a[:, 1::2] *= -1
    a[:, 3] = 0
    a[:, 4] *= 10
    a[-1, 3:6] = [8., 20., 22.]
    a[0, 6] = -500
    # Offsets cover the whole frame, in addition to channel-specific dark levels.
    dark = a + np.arange(9)[:, None] * 100 + np.arange(20) * 50
    # Verify both corrections and the sign independently of downstream growth.
    centered = dark - np.median(dark, axis=0)
    residual = centered - np.median(centered, axis=1)[:, None]
    mad = np.median(np.abs(residual), axis=0)
    expected = residual / (1.4826 * np.maximum(np.median(mad), mad)) > 6
    assert np.argwhere(expected).tolist() == [[8, 5]]
    assert np.array_equal(hm._struck_in_the_dark(dark, CFG), expected)
    identical = np.ones_like(dark)
    assert not hm._struck_in_the_dark(identical, CFG).any()


def test_chance_limit_is_the_first_strict_poisson_tail_below_the_scan_budget():
    for mean in [0, 0.2, 0.75, 1, 3.3, 9, 25, 50, 100, 380]:
        for n in [55, 175]:
            k = hm._chance_limit(mean, n, CFG)
            assert 5 <= k <= 400
            assert k == 400 or poisson.sf(k - 1, mean) < 0.05 / n
            assert k == 5 or poisson.sf(k - 2, mean) >= 0.05 / n


def test_repetition_counts_adjacent_maxima_and_median_sharing():
    z = np.zeros((25, 175))
    # The maximum drifts one channel in either direction. Only the center
    # sees five repeats. Three of the five ratios reach exactly 0.4.
    z[:2, 81] = z[2:4, 83] = z[4, 82] = 10
    z[:2, 82] = 4
    z[4, 81] = 4
    assert np.flatnonzero(hm._repeated_lines(z, CFG)).tolist() == [81, 82, 83]
    z[4, 81] = 3.99
    assert not hm._repeated_lines(z, CFG).any()
    z.fill(0)
    z[:5, 0] = 10
    z[:5, -1] = 7
    # The edge channels do not form one shared line.
    assert not hm._repeated_lines(z, CFG).any()


def test_line_width_is_interpolated_and_the_step_limit_is_inclusive():
    y = np.full(41, 50.0)
    y[17:24] += [25, 50, 75, 100, 75, 50, 25]
    # Two full intervals and one at each crossing, with a constant offset.
    assert hm._line_shaped(y, 0, 19, 21, CFG)
    assert not hm._line_shaped(y, 0, 19, 21, replace(CFG, line_width_min_channels=4.01))
    y[18] -= 1
    assert not hm._line_shaped(y, 0, 19, 21, CFG)
    y[18] += 1
    y[19] = 120
    assert hm._line_shaped(y, 0, 19, 21, CFG)
    y[19] = 119
    assert not hm._line_shaped(y, 0, 19, 21, CFG)
    assert not hm._line_shaped(np.ones(10), 0, 3, 5, CFG)
    for end in (y[20:], y[:21]):
        assert not hm._line_shaped(end, 1, 0, end.size - 1, CFG)


def test_bridge_uses_only_good_channels_and_stops_when_stable(monkeypatch):
    calls = []
    median = hm.median_filter

    def capture(a, *, size, mode):
        calls.append((a.copy(), size, mode))
        return median(a, size=size, mode=mode)

    monkeypatch.setattr(hm, "median_filter", capture)
    x = np.arange(3000, 3310, 10)
    y = np.zeros((1, len(x)))
    y[0, 12:15] = [3, 65, 4]
    y[0, 11] = 1
    y[0, 15] = 5
    before = y.copy()
    masks = hm.hydration_masks(x, y, None, CFG)
    assert np.array_equal(y, before)
    assert np.flatnonzero(masks).tolist() == [12, 13, 14]
    assert len(calls) == 2
    assert calls[0][1:] == ((1, 15), "nearest")
    assert calls[1][1:] == (15, "nearest")
    assert calls[1][0][11:16].tolist() == [1, 2, 3, 4, 5]
    calls.clear()
    hm.hydration_masks(x[:19], y[:, :19], None, CFG)
    assert len(calls) == 1


def test_singular_heights_and_roi_support():
    x = np.arange(2600.0, 4090.0, 10.0)
    y = np.cos(x) + np.exp(-4*np.log(2)*((x-3900)/60)**2) * 10
    use = np.ones(len(x), bool)
    use[x == 3890] = False
    roi = (2800, 3900)
    peak = SimpleNamespace(m_cm1=3900, fwhm=60)
    result, = hm.check_bands(x, y, use, [peak], roi, CFG)
    assert result.channels_left == 3 and result.kept
    # A column of zeros makes the normal matrix singular.
    outside = SimpleNamespace(m_cm1=5000, fwhm=1)
    checks = hm.check_bands(x, y, use, [peak, outside], roi, CFG)
    assert len(checks) == 2
    assert all(c.height_over_error == 0 and not c.kept for c in checks)
