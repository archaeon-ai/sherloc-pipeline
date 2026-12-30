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


def test_step_is_symmetric_and_rejects_flat_and_truncated_shapes():
    y = np.zeros(41)
    y[17:] -= 30
    assert hm._largest_step(y, 0, 16, 20) == 30
    # The flagged sample itself has zero height above the side level.
    y.fill(0)
    y[21:25] = 1
    assert not hm._line_shaped(y, 1, 20, 20, CFG)
    for edge in (np.arange(30.), np.arange(30.)[::-1]):
        top = int(edge.argmax())
        assert not hm._line_shaped(edge, 1, top, top, CFG)
    y.fill(0)
    y[11:21] = np.array([0.1, 0.3, 0.5, 0.75, 1, 0.9, 0.75, 0.5, 0.3, 0.1]) * 1e-10
    assert not hm._line_shaped(y, 1e-12, 13, 18, CFG)


def test_shoulder_requires_a_link_at_the_top_and_a_small_relative_step():
    z = np.zeros(41)
    z[[14, 16]] = [6, 9]
    line = np.zeros_like(z, bool)
    line[20] = True
    y = np.full_like(z, 500)
    y[13:21] += [1, 2, 3, 7, 6, 5, 4, 4]
    # Test the shoulder separately from the line-width protection.
    cfg = replace(CFG, line_width_min_channels=20)
    assert not hm._rays(z, line, [(16, 20)], y, 1, cfg).any()
    assert hm._rays(z, np.zeros_like(line), [(16, 20)], y, 1, cfg)[16]
    y[16] += 50
    assert hm._rays(z, line, [(16, 20)], y, 1, cfg)[16]


@pytest.mark.parametrize("seed", [3, 8])
def test_height_scale_includes_all_input_channels_in_the_screening_window(seed):
    rng = np.random.default_rng(seed)
    x = np.arange(2500, 4200, 8)
    e = rng.normal(size=len(x)+2)
    y = (e[2:] - 2*e[1:-1] + e[:-2]) / np.sqrt(6)
    g = np.exp(-4*np.log(2)*((x-3400) / 120)**2)
    y += 6*g
    use = abs(x-3400) > 30
    y[~use] += 500
    fit = (x >= 2800) & (x <= 3900) & use
    a = np.column_stack([g[fit], np.ones(fit.sum()), (x[fit]-3350)/600])
    d = np.diff(y[(x>2650) & (x<4050)])
    floor = 1.4826 * np.median(abs(d-np.median(d))) / np.sqrt(2)
    q = np.linalg.lstsq(a, y[fit], rcond=None)[0]
    assert floor > (y[fit]-a@q).std(ddof=3)
    ratio = q[0] / (floor * np.sqrt(np.linalg.inv(a.T@a)[0,0]))
    p = SimpleNamespace(m_cm1=3400, fwhm=120)
    check, = hm.check_bands(x, y, use, [p], (2800, 3900), CFG)
    assert check.height_over_error == pytest.approx(ratio)


def test_dark_scatter_is_mad_in_normal_units():
    dark = np.zeros((5, 31))
    dark[:, 13] = [-1, -1, 0, 1, 7]
    dark[:, 17] = [-1, -1, 0, 1, 9]
    assert np.argwhere(hm._struck_in_the_dark(dark, CFG)).tolist() == [[4, 17]]


def test_residual_scatter_uses_the_number_of_free_linear_parameters():
    x = np.arange(2650., 4051., 5.)
    use = np.ones(len(x), bool)
    shape = np.exp(-4 * np.log(2) * ((x - 3290) / 110)**2)
    # A smooth unmodeled oscillation dominates adjacent-channel noise.
    y = 30 * shape + 8 * np.sin(x / 40)
    rows = (2800 <= x) & (x <= 3900)
    a = np.column_stack([shape[rows], np.ones(rows.sum()), (x[rows]-3350)/600])
    beta = np.linalg.lstsq(a, y[rows], rcond=None)[0]
    variance = np.sum((y[rows]-a@beta)**2) / (rows.sum() - 3)
    expected = beta[0] / np.sqrt(variance * np.linalg.inv(a.T@a)[0, 0])
    p = SimpleNamespace(m_cm1=3290, fwhm=110)
    result, = hm.check_bands(x, y, use, [p], (2800, 3900), CFG)
    assert result.height_over_error == pytest.approx(expected)


def test_negative_dip_without_a_dark_strike_is_only_a_fallback_detection():
    x = np.arange(2980, 3690, 10)
    difference = np.zeros((5, x.size))
    difference[0, 28] = -80
    dark = np.zeros_like(difference)
    assert not hm.hydration_masks(x, difference, dark, CFG).any()
    missing = hm.hydration_masks(x, difference, None, CFG)
    assert np.flatnonzero(missing[0]).tolist() == [27, 28, 29]
