"""Numerical contract of the channel mask and the conditional height test."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from sherloc_pipeline.config import load_config
from sherloc_pipeline.core.hydration_mask import HydrationMaskConfig, check_bands, hydration_masks

SETTINGS = {
    "enabled": True,
    "window_cm1": [2650.0, 4050.0],
    "outlier_min": 5.0,
    "median_channels": 15,
    "dark_outlier_min": 6.0,
    "neighbor_channels": 1,
    "repeat_min_points": 5,
    "repeat_chance": 0.05,
    "repeat_share_min": 0.4,
    "stretch_min": 3.0,
    "line_width_min_channels": 4.0,
    "line_step_max": 0.30,
    "band_height_min": 4.0,
    "band_channels_min": 3,
}


def test_published_settings_and_fallbacks():
    cfg = load_config()
    assert cfg.fitting["hydration_mask"] == SETTINGS
    expected = dict(SETTINGS, window_cm1=tuple(SETTINGS["window_cm1"]))
    assert asdict(HydrationMaskConfig()) == expected
    assert asdict(HydrationMaskConfig.from_config(cfg)) == expected


def test_detector_window_is_open_and_padding_stops_at_the_edge():
    cfg = HydrationMaskConfig()
    x = np.arange(1950, 4100, 10)
    difference = np.zeros((9, x.size))
    dark = np.zeros_like(difference)
    dark[0, np.isin(x, [2050, 2650, 2660, 4040, 4050])] = 100
    difference[1, x == 3600] = 100
    masks = hydration_masks(x, difference - dark, dark, cfg)
    assert x[masks[0]].tolist() == [2660, 2670, 4030, 4040]
    assert x[masks[1]].tolist() == [3590, 3600, 3610]
    assert not masks[2:].any()


def test_joint_heights_and_inclusive_half_width():
    x = np.arange(2600.0, 4100.0, 10)
    peaks = [SimpleNamespace(m_cm1=m, fwhm=w) for m, w in [(3400, 60), (3460, 130)]]
    y = np.random.default_rng(4).normal(0, 1, x.size) + 0.03 * x
    for p, amplitude in zip(peaks, [12, 20]):
        y += amplitude * np.exp(-4 * np.log(2) * ((x - p.m_cm1) / p.fwhm) ** 2)
    use = (abs(x - 3400) >= 30) | (x == 3400)
    region = (2800, 3900)
    cfg = HydrationMaskConfig()

    # Independent solution by QR, including the overlapping band's column.
    fit = use & (x >= region[0]) & (x <= region[1])
    shapes = [np.exp(-4 * np.log(2) * ((x - p.m_cm1) / p.fwhm) ** 2) for p in peaks]
    design = np.column_stack([*shapes, np.ones_like(x), x])[fit]
    q, r = np.linalg.qr(design)
    heights = np.linalg.solve(r, q.T @ y[fit])
    residual = np.std(y[fit] - design @ heights, ddof=4)
    d = np.diff(y[(x > 2650) & (x < 4050)])
    noise = 1.4826 * np.median(abs(d - np.median(d))) / np.sqrt(2)
    errors = max(noise, residual) * np.linalg.norm(np.linalg.inv(r), axis=1)
    a, b = check_bands(x, y, use, peaks, region, cfg)
    assert [a.height_over_error, b.height_over_error] == pytest.approx((heights / errors)[:2])
    assert a.channels_left == 3 and a.measured and a.kept
    for delta, kept in [(0.0, True), (1e-6, False)]:
        limit = replace(cfg, band_height_min=a.height_over_error + delta)
        assert check_bands(x, y, use, peaks, region, limit)[0].kept is kept
    use[x == 3400] = False
    a = check_bands(x, y, use, peaks, region, cfg)[0]
    assert a.channels_left == 2 and not a.measured and not a.kept


def test_laser_off_cut_is_on_the_standardized_difference():
    # Dividing by the robust scatter and multiplying the cutoff by it
    # round differently at this boundary.
    dark = np.zeros((5, 31))
    scale = 1.4826 * 0.23
    dark[:, 15] = [-0.23, -0.23, 0, 0.23, 6 * scale]
    x = np.arange(3000, 3310, 10)
    masks = hydration_masks(x, -dark, dark, HydrationMaskConfig())
    assert masks[-1, 15] == (dark[-1, 15] / scale > 6)


def test_half_height_interpolation_has_a_minimum_denominator():
    from sherloc_pipeline.core.hydration_mask import _line_shaped

    y = np.zeros(31)
    y[11:21] = [0.1, 0.3, 0.49, 0.75, 1.0, 0.9, 0.75, 0.49, 0.3, 0.1]
    assert _line_shaped(y, 0.01, 13, 18, HydrationMaskConfig())
    # Three whole intervals and two fractions of 0.025, below four.
    assert not _line_shaped(y * 1e-10, 1e-12, 13, 18, HydrationMaskConfig())


@pytest.mark.parametrize(("center", "amplitude", "tilted"), [
    (3400.0, 1.1502062617117739, False),
    (3734.0, 1.4408944636386423, True),
])
def test_rounding_at_the_height_threshold(center, amplitude, tilted):
    x = np.arange(2600.0, 4101.0, 8.0)
    peak = SimpleNamespace(m_cm1=center, fwhm=100.0)
    use = np.ones(x.size, bool)
    m = (x >= 2800) & (x <= 3900)
    g = np.exp(-4 * np.log(2) * (x - peak.m_cm1) ** 2 / peak.fwhm ** 2)
    y = np.random.default_rng(1).normal(size=x.size)
    if tilted:
        y = y + 0.03 * (x - 3350) + 100
    y += amplitude * g
    # Use the specified basis even though changing the slope's units is
    # algebraically equivalent. One ulp at the cutoff can reverse the decision.
    a = np.stack([g[m], np.ones(m.sum()), (x[m] - 3350) / 600], axis=1)
    c = np.linalg.inv(a.T @ a)
    q = c @ (a.T @ y[m])
    d = np.diff(y[(x > 2650) & (x < 4050)])
    noise = 1.4826 * np.median(abs(d - np.median(d))) / np.sqrt(2)
    scale = max((y[m] - a @ q).std(ddof=3), noise)
    ratio = q[0] / (scale * np.sqrt(c[0, 0]))
    test = check_bands(x, y, use, [peak], (2800, 3900), HydrationMaskConfig())[0]
    assert test.height_over_error == ratio
    assert test.kept == (ratio >= 4)


def test_settings_digest_tracks_only_the_mask_settings(tmp_path, monkeypatch):
    import copy
    import hashlib
    import json

    expected = hashlib.sha256(json.dumps(SETTINGS, sort_keys=True).encode()).hexdigest()
    assert HydrationMaskConfig().digest() == expected
    cfg = copy.deepcopy(load_config())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOSTNAME", "elsewhere")
    monkeypatch.setattr("platform.node", lambda: "elsewhere")
    cfg.paths["results_root"] = str(tmp_path)
    cfg.fitting["parallel_workers"] = 8
    cfg.fitting["hydration_mask"] = dict(reversed(SETTINGS.items()))
    assert HydrationMaskConfig.from_config(cfg).digest() == expected
    for key, value in SETTINGS.items():
        changed = False if key == "enabled" else (2650, 4051) if key == "window_cm1" else value + 1
        assert replace(HydrationMaskConfig(), **{key: changed}).digest() != expected


def test_gap_closing_and_two_rounds_of_bridging():
    from sherloc_pipeline.core.hydration_mask import _runs

    assert _runs(np.array([True, False, True, False, False, True])) == [(0, 2), (5, 5)]
    assert not _runs(np.zeros(50, bool))
    x = np.arange(3000, 3930, 10)
    y = np.zeros((5, x.size))
    # The initial median hides both samples at the right end. The first
    # bridge exposes the 15, the next exposes the 7. Include both margins.
    y[0, 30:39] = [20, 10, 50, 50, 20, 50, 40, 15, 7]
    masks = hydration_masks(x, y, np.zeros_like(y), HydrationMaskConfig())
    assert np.flatnonzero(masks[0]).tolist() == list(range(29, 40))
    assert not masks[1:].any()


def test_hole_fallback_at_four_points_and_an_exact_threshold():
    # Fewer than 20 channels left means the initial pass stands on its own.
    x = np.arange(3000, 3190, 10)
    y = np.zeros((5, x.size))
    y[0, [4, 9, 14]] = [-5.01, -5, 5.01]
    y[1, 8] = 5
    cfg = HydrationMaskConfig()
    dark = np.zeros_like(y)
    assert np.flatnonzero(hydration_masks(x, y[:4], dark[:4], cfg)[0]).tolist() == [3, 4, 5, 13, 14, 15]
    assert np.flatnonzero(hydration_masks(x, y, None, cfg)[0]).tolist() == [3, 4, 5, 13, 14, 15]
    masks = hydration_masks(x, y, dark, cfg)
    assert np.flatnonzero(masks[0]).tolist() == [13, 14, 15] and not masks[1].any()


def test_step_uses_the_noise_of_a_difference_and_both_margins():
    from sherloc_pipeline.core.hydration_mask import _largest_step

    for at in (3, 6, 10):
        y = np.zeros(15)
        y[at:] = 21
        assert _largest_step(y, 3, 4, 8) == pytest.approx(21 - 6 * np.sqrt(2))


def test_noise_is_a_row_statistic_of_first_differences():
    from sherloc_pipeline.core.hydration_mask import channel_noise

    rng = np.random.default_rng(55)
    y = np.vstack([rng.normal(0, scale, 170) + slope * np.arange(170)
                   for scale, slope in [(2.0, 5.0), (10.0, -2.0), (0.0, 0.0)]])
    y[0, 45] += 5000
    expected = []
    for row in y:
        d = np.diff(row)
        expected.append(1.4826 * np.median(abs(d - np.median(d))) / np.sqrt(2) or 1.0)
    np.testing.assert_allclose(channel_noise(y), expected, rtol=1e-14)


def test_a_dark_strike_leaves_a_hole_but_the_broad_band_is_measured():
    from sherloc_pipeline.core.hydration import decide_hydration, hydration_settings

    cfg = load_config()
    x = np.arange(600.0, 4400.0, 8)
    dark = np.zeros((7, x.size))
    dark[0, abs(x - 3400) <= 16] = 400
    light = 40 + np.random.default_rng(51).normal(size=dark.shape)
    light[0] += 30 * np.exp(-4 * np.log(2) * ((x - 3400) / 200) ** 2)
    difference = light - dark
    assert difference[0].min() < -300
    settings = hydration_settings(x, cfg)
    mask = hydration_masks(x, difference, dark, settings["hydration_mask"])[0]
    # The hole also exposes upward runs on its flanks. Enough of the
    # original Gaussian remains on either side to measure its height.
    assert np.array_equal(mask, (3344 <= x) & (x <= 3464))
    result = decide_hydration({"point_idx": 0, "y": difference[0], "hydration_masked": mask}, **settings)
    assert not result.not_measured
    assert len(result.peaks) == 1 and abs(result.peaks[0].m_cm1 - 3400) < 5


def test_repetition_requires_neighbors_even_for_a_catalogued_anomalous_pixel():
    from sherloc_pipeline.core.anomalous_pixels import load_anomalous_pixels
    from sherloc_pipeline.core.calibration import calculate_loupe_wavelength_wavenumber

    x = calculate_loupe_wavelength_wavenumber(2148)[1]
    channels = [p.channel for p in load_anomalous_pixels() if p.table == "S3" and 3000 < x[p.channel] < 3900]
    assert len(channels) >= 2
    for c in channels:
        y = np.zeros((25, len(x)))
        y[:12, c] = 50
        mask = hydration_masks(x, y, np.zeros_like(y), HydrationMaskConfig())
        assert mask[:12, c].all()
        y[:12, c-1] = 20
        # The detector is signal-based. A shared line can stand here too.
        assert not hydration_masks(x, y, np.zeros_like(y), HydrationMaskConfig())[:, c].any()


def test_empty_window_and_empty_scan():
    cfg = HydrationMaskConfig()
    low = np.arange(1000, 2000, 10)
    assert not hydration_masks(low, np.ones((4, len(low))), None, cfg).any()
    x = low + 2000
    assert hydration_masks(x, np.empty((0, len(x))), None, cfg).shape == (0, len(x))


def test_negative_bridge_fallback():
    x = np.arange(3000, 3930, 10)
    y = np.zeros((4, len(x)))
    y[0, 30:39] = -np.array([20, 10, 50, 50, 20, 50, 40, 15, 7])
    mask = hydration_masks(x, y, None, HydrationMaskConfig())
    assert np.flatnonzero(mask[0]).tolist() == list(range(29, 40))


def test_dark_strike_survives_bridging():
    x = np.arange(3000, 3930, 10)
    dark = np.zeros((5, len(x)))
    dark[0, 40] = 20
    mask = hydration_masks(x, -dark, dark, HydrationMaskConfig())
    assert np.flatnonzero(mask[0]).tolist() == [39, 40, 41]


def test_overrides_replace_only_named_settings():
    cfg = SimpleNamespace(fitting={"hydration_mask": {"enabled": False, "median_channels": 17}})
    assert HydrationMaskConfig.from_config(cfg) == replace(HydrationMaskConfig(), enabled=False, median_channels=17)
