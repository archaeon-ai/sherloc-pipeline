"""The hydration mask from the raw frames to the kept bands, on made scans whose right answer is known.

Every case is one point of a scan (or one line in several points). ``CASES`` says what must come out:
  mask      absolute channels that must be left out            stay   absolute channels that must not be
  band      (center, width) of the one band that must be found; "some": one or two, the fit may split a weak one; None: none
  lost      True: the band must come out as "not measured"
Channels are absolute (52 to 574). Noise is 10 counts in the difference. Heights are in units of that noise.
"""

import copy
import json
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from sherloc_pipeline.config import load_config
from sherloc_pipeline.core.calibration import calculate_loupe_wavelength_wavenumber
from sherloc_pipeline.core.mask_application import derive_region_channel_masks
from sherloc_pipeline.services.fitting import FittingService
from sherloc_pipeline.services.pipeline import _run_hydration_masks
from sherloc_pipeline.services.preprocessing import _hydration_mask_metadata
from sherloc_pipeline.services.runtime import RuntimeContext

FIRST, N, NOISE = 52, 523, 10.0
NARROW = (0.1, 0.75, 1.0, 0.75, 0.1)       # a line narrower than four channels at half height: only its repeating saves it


X = calculate_loupe_wavelength_wavenumber(2148)[1][FIRST:FIRST + N]


def at(wavenumber):
    """Absolute channel nearest to a wavenumber."""
    return FIRST + int(np.argmin(abs(X - wavenumber)))


def band(center, width, height):
    return height * NOISE * np.exp(-4 * np.log(2) * ((X - center) / width) ** 2)


class Scan:
    def __init__(self, name, n_points, seed):
        r = np.random.default_rng(seed)
        self.name, self.cases, self.touched = name, [], set()
        self.dark = 400.0 + 0.05 * (X - X[0]) + r.normal(0, NOISE / np.sqrt(2), (n_points, N))
        self.light = self.dark.mean(0) + 30.0 + r.normal(0, NOISE / np.sqrt(2), (n_points, N))
        self.extra = np.zeros((n_points, N))                      # set after the noise: exact values

    def put(self, point, channel, profile, height, frame="light"):
        """A profile whose middle (or first of two) channel stands at ``channel``."""
        self.touched.add(point)
        start = channel - FIRST - len(profile) // 2
        getattr(self, frame)[point, start:start + len(profile)] += height * NOISE * np.asarray(profile)
        return list(range(start + FIRST, start + FIRST + len(profile)))

    def case(self, point, what, **right):
        self.touched.add(point)
        self.cases.append(dict(point=point, what=what, **right))

    def arrays(self):
        difference = (self.light - self.dark + self.extra).astype(np.float32)
        return dict(x=X, points=np.arange(len(difference)), dark=self.dark.astype(np.float32), difference=difference, despiked=difference)


def scan_rays():
    s = Scan("made_rays", 100, 11)
    c = s.put(0, at(3300), (1.0, 0.6), 40)
    s.case(0, "a ray of two channels", mask=c, band=None)
    c = s.put(1, at(3500), (0.3, 0.9, 0.4, 1.0, 0.5, 0.8, 0.35, 0.7, 0.3, 0.5), 50)
    s.case(1, "a ray of ten channels", mask=c, band=None)
    s.light[2] += band(3400, 200, 15)
    c = s.put(2, at(3400), (1.0, 0.6), 60)
    s.case(2, "a broad band with a ray on top: the band stays, the ray goes", mask=c, stay=[at(3330), at(3470)], band=(3400, 200))
    s.light[3] += band(3400, 200, 15)
    s.case(3, "the same band without the ray", mask=[], stay=list(range(at(3300), at(3500))), band=(3400, 200))
    s.put(4, at(2600), (1.0, 0.6), 40)
    s.case(4, "a ray below the window: not looked for", mask=[], stay=list(range(at(2590), at(2610))), band=None)
    c = s.put(5, at(3500), (0.8, 1.0, 0.7), 60, "dark")
    s.case(5, "a ray in the laser-off frame: a hole in the difference", mask=c, band=None)
    c = s.put(6, at(3600), (0.5,) * 5 + (1.0,) * 7 + (0.5,) * 5, 40, "dark")
    s.case(6, "a hole of 17 channels: no band beside it", mask=c, band=None)
    s.light[7] += band(3450, 60, 30)
    s.case(7, "a narrow strong band at one point: its shape saves it", mask=[], stay=list(range(at(3420), at(3480))), band=(3450, 60))
    s.light[8] += band(3450, 60, 1.6)
    s.case(8, "a band too weak to be told from noise: no band, and that is measured", mask=[], band=None, lost=False)
    return s


def scan_lines():
    s = Scan("made_lines", 100, 12)
    line, alone = at(3535), at(3344)
    for p in range(30):
        s.light[p] += band(3535, 45, 40) + band(3597, 60, 12)
        s.case(p, "a line with a shoulder in 30 points", stay=list(range(line - 3, line + 4)) + [at(3597)])
    c = s.put(5, at(3650), (1.0, 0.8), 90)
    s.case(5, "a ray beside the line with the shoulder", mask=c)
    for p in range(30, 60):
        s.put(p, alone, (1.0,), 15)
        s.case(p, "one channel standing alone in 30 points: an anomalous pixel", mask=[alone], band=None)
    return s


def scan_few():
    """How often a narrow line must repeat: in five points it stays, in four it goes. Hardly a ray in the scan."""
    s = Scan("made_few", 60, 13)
    for p in range(5):
        c = s.put(p, at(3200), NARROW, 20)
        s.case(p, "a narrow line in five points", stay=c[1:4])
    for p in range(10, 14):
        c = s.put(p, at(3600), NARROW, 20)
        s.case(p, "a narrow line in four points", mask=c[1:4])
    return s


def scan_many():
    """The same among many rays: seven points at one place are what chance gives in more than one scan of twenty, eight are not."""
    s = Scan("made_many", 100, 14)
    r, stays, goes = np.random.default_rng(15), at(3200), at(3600)
    free = [c for c in range(at(2690), at(4010)) if abs(c - stays) > 5 and abs(c - goes) > 5]
    for _ in range(55):
        s.put(int(r.integers(100)), int(r.choice(free)), (1.0,), 25)
    for p in range(8):
        c = s.put(p, stays, NARROW, 20)
        s.case(p, "a narrow line in eight points among many rays", stay=c[1:4])
    for p in range(20, 27):
        c = s.put(p, goes, NARROW, 20)
        s.case(p, "a narrow line in seven points among many rays", mask=c[1:4])
    return s


def scan_share():
    """Whether the neighbors share a repeated signal: 0.43 of the highest channel is a line, 0.37 an anomalous pixel."""
    s = Scan("made_share", 100, 16)
    for p in range(20):
        c = s.put(p, at(3200), (0.3, 1.0, 0.43), 40)
        s.case(p, "second highest channel 0.43 of the highest, in 20 points", stay=c)
    for p in range(40, 60):
        c = s.put(p, at(3600), (0.3, 1.0, 0.37), 40)
        s.case(p, "second highest channel 0.37 of the highest, in 20 points", mask=c)
    return s


def scan_edges():
    """Values set exactly, in units of the point's own noise, on both sides of a threshold."""
    s = Scan("made_edges", 100, 17)
    for p in range(20):
        s.put(p, at(3300), NARROW, 30)
    w = (X > 2650) & (X < 4050)

    def exact(point, channels, heights):
        """Give channels exact heights above the window's median, in units of the point's measured noise."""
        for _ in range(20):                                       # the noise and the median move a little as values are set
            y = (s.light - s.dark + s.extra)[point]
            d = np.diff(y[w])
            unit = 1.4826 * np.median(abs(d - np.median(d))) / np.sqrt(2)
            for c, h in zip(channels, heights):
                s.extra[point, c - FIRST] += np.median(y[w]) + h * unit - y[c - FIRST]

    top = at(3300)
    for p, level, right in ((0, 3.25, "stay"), (1, 2.75, "mask")):
        channels = list(range(top + 2, top + 14))
        exact(p, channels, [level] * 7 + [6.0, 9.5, 6.0, 3.0, 1.0])
        s.case(p, f"a shoulder joined to a repeated line by a stretch at {level} units", **{right: [channels[8]]})
    up = np.array([0.0, 0.325, 0.65, 1.0, 0.9, 0.75, 0.6, 0.45, 0.3, 0.15, 0.0])
    flat = np.array([0.0, 0.29, 0.58, 0.87, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0])
    for p, profile, right in ((30, up, "mask"), (31, flat, "stay")):
        channels = list(range(at(3600), at(3600) + len(profile)))
        exact(p, channels, 200 * profile)
        s.case(p, f"a run whose largest step is {np.diff(profile).max():.2f} of its height", **{right: channels[2:-2]})
    return s


def scan_tests():
    """The test of the bands."""
    s = Scan("made_tests", 100, 18)
    s.light[0] = s.dark[0] + np.random.default_rng(0).normal(0, NOISE, N) + band(3450, 50, 9)
    c = s.put(0, at(3450), (0.8, 1.0, 0.7), 60)
    s.case(0, "a band under a ray that leaves two channels inside its half width: not measured", mask=c, band=None, lost=True)
    s.light[1] += band(3450, 150, 30)
    c = s.put(1, at(3450), (1.0, 0.7), 90)
    s.case(1, "a wider band under the same ray: measured", mask=c, band=(3450, 150), lost=False)
    s.light[5] += band(3450, 55, 30)
    c = s.put(5, at(3450), (1.0, 0.7), 90)
    s.case(5, "a strong narrow band under a ray goes with it: not measured", mask=c, band=None, lost=True)
    s.light[6] += band(3400, 200, 2.7)
    s.case(6, "a weak band clear of its error: it stays", mask=[], band="some", lost=False)
    # Noise that jumps from channel to channel: the rest of the fit scatters less than neighboring channels do.
    e = np.random.default_rng(8).normal(0, NOISE, N + 2)
    s.light[2] = s.dark[2] + (e[2:] - 2 * e[1:-1] + e[:-2]) / np.sqrt(6) + band(3780, 300, 2.2)
    s.case(2, "a weak band on noise that jumps from channel to channel: not clear of the noise of the channels", mask=[], band=None, lost=False)
    # The pre-fit gate must not be passed by a ray: a smooth spectrum with a flank at the end of the window.
    smooth = np.random.default_rng(20).normal(0, 1.0, N)
    smooth[(X > 1950) & (X < 2150)] *= 10
    for p in (3, 4):
        s.light[p] = s.dark[p] + smooth + band(3800, 300, 5)
    c = s.put(4, at(3000), (1.0, 0.6), 60)
    s.case(3, "a flank that the pre-fit gate rejects", mask=[], band=None, lost=False)
    s.case(4, "the same flank and a ray: rejected as well", mask=c, band=None, lost=False)
    return s


def scan_four():
    s = Scan("made_four", 4, 21)
    c = s.put(0, at(3300), (1.0, 0.6), 40)
    s.case(0, "a scan of four points: a ray", mask=c, band=None)
    c = s.put(1, at(3500), (0.8, 1.0, 0.7), 60, "dark")
    s.case(1, "a scan of four points: a hole, found in the difference", mask=c, band=None)
    s.light[2] += band(3400, 200, 15)
    s.case(2, "a scan of four points: a broad band", mask=[], stay=list(range(at(3300), at(3500))), band=(3400, 200))
    return s


SCANS = (scan_rays, scan_lines, scan_few, scan_many, scan_share, scan_edges, scan_tests, scan_four)


def wrong(case, channels, bands, lost):
    """What of a case did not come out: masked channels, kept bands [(center, width, ...)], whether a band was not measured."""
    out = [f"channel {c} not left out" for c in case.get("mask", ()) if c not in channels]
    out += [f"channel {c} left out" for c in case.get("stay", ()) if c in channels]
    if "band" in case:
        want = case["band"]
        if want is None and bands:
            out.append(f"band {bands} where there is none")
        if want == "some" and not bands:
            out.append("no band")
        if isinstance(want, tuple) and not (len(bands) == 1 and abs(bands[0][0] - want[0]) <= 15 and abs(bands[0][1] / want[1] - 1) <= 0.25):
            out.append(f"bands {bands} instead of {want}")
    if "lost" in case and bool(lost) != case["lost"]:
        out.append("not measured" if lost else "not reported as not measured")
    return out


def _config(**settings):
    cfg = copy.deepcopy(load_config())
    cfg.fitting = {**cfg.fitting, "parallel_workers": 1, **settings}
    return cfg


def _masks(scan, cfg, factor=1.0):
    """The channels left out, as preprocessing records them and the pipeline hands them on."""
    data = scan.arrays()
    frame = pd.DataFrame((data["difference"].astype(float) * factor).T, columns=list(range(len(data["points"]))))
    frame.insert(0, "raman_shift", X)
    channels = derive_region_channel_masks(cfg)[1]["R1"]
    dark = np.zeros((len(data["points"]), channels.size))
    dark[:, channels] = data["dark"]
    made = _hydration_mask_metadata(frame, dark, channels, cfg)
    return _run_hydration_masks({"preprocessing": {"despike": {"hydration_mask": made}}}), frame


def _fit(folder, frame, cfg, masks):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("normalized", "normalized_despiked"):
        frame.to_csv(folder / f"0001_Made_scan_R1_{name}.csv", index=False)
    context, ingestion = MagicMock(base_data_dir=folder, results_dir=folder), MagicMock()
    ingestion.get_results_path.return_value = folder
    service = FittingService(context=RuntimeContext.bootstrap(data_dir=folder, results_dir=folder, config=cfg))
    with patch("sherloc_pipeline.services.fitting.resolve_scan_context", return_value=context), \
         patch("sherloc_pipeline.core.data_ingestion.DataIngestion", return_value=ingestion), \
         patch("sherloc_pipeline.visualization.fitting_plots.plot_fit_overlay"):
        result = service.fit_hydration("0001", "Made", "scan", hydration_masks=masks)
    peaks = folder / "hydration_fit" / "0001_Made_scan_R1_hydration_accepted_peaks.csv"
    bands = {}
    if peaks.exists():
        for row in pd.read_csv(peaks).itertuples():
            bands.setdefault(row.point, []).append((row.center_cm1, row.fwhm_cm1, row.snr))
    return result, bands, pd.read_csv(folder / "0001_Made_scan_R1_hydration_summary.csv").set_index("point")


@pytest.mark.parametrize("make", SCANS, ids=lambda f: f.__name__[5:])
def test_what_was_put_in_comes_out(make, tmp_path):
    scan, cfg = make(), _config()
    masks, frame = _masks(scan, cfg)
    result, bands, summary = _fit(tmp_path, frame, cfg, masks)
    not_measured = result.metadata["not_measured"]["masks"]
    faults = [f"point {c['point']}, {c['what']}: {w}" for c in scan.cases
              for w in wrong(c, masks[c["point"]], bands.get(c["point"], []), not_measured[str(c["point"])]["R1"])]
    assert not faults, faults[:5]
    noise = [p for p in masks if p not in scan.touched]
    assert not [p for p in noise if p in bands]
    assert sum(bool(masks[p]) for p in noise) <= max(1, 0.01 * len(noise))
    fitted = [c for c in range(at(2800), at(3900) + 1) if 2800 <= X[c - FIRST] <= 3900]
    assert all(summary.loc[p, "oh_channels_masked"] == len(set(masks[p]) & set(fitted)) for p in masks)


def test_without_a_mask_the_fit_is_the_old_one(tmp_path):
    scan, cfg = scan_rays(), _config()
    masks, frame = _masks(scan, cfg)
    result, bands, summary = _fit(tmp_path / "none", frame, cfg, None)
    off, bands_off, summary_off = _fit(tmp_path / "off", frame, _config(hydration_mask={"enabled": False}), masks)
    assert bands == bands_off and summary.equals(summary_off)
    assert 1 in bands and 6 in bands, "the wide ray and the hole are fitted as bands"
    assert "not_measured" not in result.metadata and "oh_channels_masked" not in summary
    marker = json.loads(next((tmp_path / "none" / "hydration_fit").glob("*run*.json")).read_text())
    assert marker["input"]["hydration_mask"] is None


def test_a_factor_on_a_point_changes_no_mask():
    scan, cfg = scan_rays(), _config()
    factor = np.random.default_rng(1).uniform(0.4, 3.0, (100, 1))
    assert _masks(scan, cfg, factor)[0] == _masks(scan, cfg)[0]


def test_an_unknown_setting_is_an_error():
    with pytest.raises(ValueError, match="outlier_minn"):
        _masks(scan_four(), _config(hydration_mask={"outlier_minn": 5}))


def test_disabled_worker_ignores_supplied_channels(tmp_path):
    from sherloc_pipeline.core.hydration_mask import HydrationMaskConfig
    from sherloc_pipeline.services.fitting import _fit_point_hydration

    mask = (X >= 2800) & (X <= 3900)
    settings = dict(
        x=X, fit_cfg_oh=_config().fitting, oh_roi=(2800, 3900), oh_plot=(2600, 4000),
        oh_mask=mask, plot_mask_oh=(X >= 2600) & (X <= 4000), n_edge=5, prefit_min_snr=2,
        r2_min=0.25, center_lo=3000, center_hi=3900, out_dir=str(tmp_path),
        sol="0001", target="Synthetic", scan="scan", hydration_mask=HydrationMaskConfig(enabled=False),
    )
    point = {"point_idx": 0, "y": scan_rays().arrays()["despiked"][3].astype(float)}
    with patch("sherloc_pipeline.visualization.fitting_plots.plot_fit_overlay"):
        before = _fit_point_hydration(point, **settings)
        assert before["accepted_peaks"]
        assert _fit_point_hydration({**point, "hydration_masked": mask}, **settings) == before
