"""Cosmic-ray channels that the hydration fit leaves out, and the height test of its bands.

A ray in the laser-on frame stands in the dark-subtracted spectrum as a short upward run of channels. A ray in the
laser-off frame leaves a hole there: it drags the fit's straight line down, and the flat spectrum beside it is fitted
as a band. ``hydration_masks`` finds both in a scan; the hydration fit gives those channels no weight. Its input
spectrum is not changed.

Holes are looked for in the laser-off frames, where no band can stand: a channel far above the scan's median frame was
struck. Rays are upward runs above a running median. A run is left alone when it can be a band:

- it holds a channel of a line that repeats. Many points of the scan stand out there, more than chance gives, and the
  neighboring channels share the signal, because the spectrometer spreads every line over about four channels. An
  anomalous pixel repeats too, but alone, and is masked;
- it is a shoulder of such a line: no step in it is larger than the spectrometer would have left; or
- it has the shape of a line: no such step either, and wide enough at half its height.

``check_bands`` then asks of each fitted band whether it is measured (enough channels left inside its half width) and
whether its height stands clear of its own standard error.

Use the noise of the difference for upward runs, and the scan's laser-off scatter for holes.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import median_filter

#: Names under which the masks and the not-measured channels are stored in ``cosmic_ray_masks``.
MASK_METHOD = "hydration_mask_v1"
NOT_MEASURED_METHOD = "hydration_not_measured_v1"
#: Rows of these methods are no despike masks: whoever reads "the" mask of a spectrum must not get one.
HYDRATION_METHODS = (MASK_METHOD, NOT_MEASURED_METHOD)


@dataclass(frozen=True)
class HydrationMaskConfig:
    """Settings of ``fitting.hydration_mask``; config.yaml says what each one is."""

    enabled: bool = True
    window_cm1: Tuple[float, float] = (2650.0, 4050.0)
    outlier_min: float = 5.0
    median_channels: int = 15
    dark_outlier_min: float = 6.0
    neighbor_channels: int = 1
    repeat_min_points: int = 5
    repeat_chance: float = 0.05
    repeat_share_min: float = 0.4
    stretch_min: float = 3.0
    line_width_min_channels: float = 4.0
    line_step_max: float = 0.30
    band_height_min: float = 4.0
    band_channels_min: int = 3

    @classmethod
    def from_config(cls, cfg) -> "HydrationMaskConfig":
        """Read ``fitting.hydration_mask``; a missing key keeps its default, an unknown one is an error."""
        given = dict((cfg.fitting or {}).get("hydration_mask") or {})
        unknown = set(given) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown fitting.hydration_mask settings: {sorted(unknown)}")
        if "window_cm1" in given:
            given["window_cm1"] = tuple(float(v) for v in given["window_cm1"])
        return cls(**given)

    def digest(self) -> str:
        """SHA-256 of the settings, stored with every mask."""
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    def window(self, x: np.ndarray) -> np.ndarray:
        return (x > self.window_cm1[0]) & (x < self.window_cm1[1])


def channel_noise(y: np.ndarray) -> np.ndarray:
    """Robust scatter of neighboring channels' differences, per row: blind to bands, slopes and single rays."""
    d = np.diff(y, axis=-1)
    s = 1.4826 * np.median(np.abs(d - np.median(d, axis=-1, keepdims=True)), axis=-1) / math.sqrt(2)
    return np.where(s > 0, s, 1.0)


def _runs(flags: np.ndarray) -> List[Tuple[int, int]]:
    """Runs of True as (first, last); a gap of one channel is closed."""
    at = np.flatnonzero(flags)
    if not at.size:
        return []
    cut = np.flatnonzero(np.diff(at) > 2)
    return list(zip(at[np.r_[0, cut + 1]].tolist(), at[np.r_[cut, at.size - 1]].tolist()))


def _grow(flags: np.ndarray, n: int) -> np.ndarray:
    for _ in range(n):
        flags = flags | np.r_[flags[1:], False] | np.r_[False, flags[:-1]]
    return flags


def _struck_in_the_dark(dark: np.ndarray, cfg: HydrationMaskConfig) -> np.ndarray:
    """Points x channels: True where a ray hit the laser-off frame, judged against the scan's median frame."""
    a = dark - np.median(dark, axis=0)
    a = a - np.median(a, axis=1, keepdims=True)  # each frame's own offset
    s = 1.4826 * np.median(np.abs(a), axis=0)
    scale = np.maximum(s, max(float(np.median(s)), 1e-9))
    return a / scale > cfg.dark_outlier_min


def _chance_limit(mean: float, n_channels: int, cfg: HydrationMaskConfig) -> int:
    """Fewest points at one channel that chance gives in fewer than ``repeat_chance`` of all scans (Poisson)."""
    need, term = 1, math.exp(-mean)
    tail = 1.0 - term  # P(at least ``need`` points)
    while (tail >= cfg.repeat_chance / n_channels or need < cfg.repeat_min_points) and need < 400:
        term *= mean / need
        tail -= term
        need += 1
    return need


def _repeated_lines(z: np.ndarray, cfg: HydrationMaskConfig) -> np.ndarray:
    """Channels where a line stands out in point after point, with one neighbor on each side."""
    up = z > cfg.outlier_min
    near = up | np.roll(up, 1, 1) | np.roll(up, -1, 1)
    count = near.sum(0)
    out = np.zeros(z.shape[1], bool)
    for c in np.flatnonzero(count >= _chance_limit(float(count.mean()), z.shape[1], cfg)):
        if 1 <= c <= z.shape[1] - 2:
            three = np.sort(z[near[:, c], c - 1:c + 2], axis=1)
            out[c] = np.median(three[:, 1] / three[:, 2]) >= cfg.repeat_share_min
    return _grow(out, 1)


def _largest_step(y: np.ndarray, noise: float, first: int, last: int) -> float:
    """Largest step between neighboring channels in and beside a run, less twice the noise of such a difference."""
    return float(np.abs(np.diff(y[max(0, first - 2):last + 3])).max()) - 2 * math.sqrt(2) * noise


def _line_shaped(y: np.ndarray, noise: float, first: int, last: int, cfg: HydrationMaskConfig) -> bool:
    """Whether the spectrometer could have drawn this run: wide at half its height, and no large step."""
    n = y.size
    sides = np.r_[y[max(0, first - 9):max(1, first - 1)], y[min(n - 1, last + 2):last + 10]]
    level = float(np.median(sides))
    top = first + int(np.argmax(y[first:last + 1]))
    height = float(y[top]) - level
    if height <= 0:
        return False
    half, a, b = level + height / 2, top, top
    while a > 0 and y[a - 1] > half:
        a -= 1
    while b < n - 1 and y[b + 1] > half:
        b += 1
    if a == 0 or b == n - 1:
        return False
    # Bound each fraction by one channel and guard nearly flat crossings.
    left = min((y[a] - half) / max(y[a] - y[a - 1], 1e-9), 1)
    right = min((y[b] - half) / max(y[b] - y[b + 1], 1e-9), 1)
    width = b - a + left + right
    return width >= cfg.line_width_min_channels and _largest_step(y, noise, a, b) <= cfg.line_step_max * height


def _rays(z, line, stretches, y, noise, cfg) -> np.ndarray:
    """Upward runs that can be no band."""
    out, level = np.zeros(z.size, bool), float(np.median(y))
    for first, last in _runs(z > cfg.outlier_min):
        top = first + int(np.argmax(z[first:last + 1]))
        u, v = next(((u, v) for u, v in stretches if u <= top <= v), (top, top))
        shoulder = line[u:v + 1].any() and _largest_step(y, noise, first, last) <= cfg.line_step_max * (y[top] - level)
        if not (line[first:last + 1].any() or shoulder or _line_shaped(y, noise, first, last, cfg)):
            out[first:last + 1] = True
    return out


def hydration_masks(
    x: np.ndarray, difference: np.ndarray, dark: Optional[np.ndarray], cfg: HydrationMaskConfig,
) -> np.ndarray:
    """Channels the hydration fit leaves out, for all points of one scan.

    Args:
        x: Raman shift of the frame's channels.
        difference: Points x channels, laser-on minus laser-off, before any despiking. A factor per point is allowed.
        dark: Points x channels, the laser-off frames as measured. Without them, or with fewer than
            ``repeat_min_points`` points, holes are looked for in the difference instead.
        cfg: The settings.

    Returns:
        Points x channels, True where the channel is left out. False everywhere outside ``window_cm1``.
    """
    window = cfg.window(x)
    masks = np.zeros(np.shape(difference), bool)
    y_all = np.asarray(difference, float)[:, window]
    if not y_all.size:
        return masks
    noise = channel_noise(y_all)
    z_all = (y_all - median_filter(y_all, size=(1, cfg.median_channels), mode="nearest")) / noise[:, None]
    line = _repeated_lines(z_all, cfg)
    high = (y_all - np.median(y_all, axis=1, keepdims=True)) / noise[:, None] > cfg.stretch_min
    use_dark = dark is not None and len(y_all) >= cfg.repeat_min_points
    holes = _struck_in_the_dark(np.asarray(dark, float)[:, window], cfg) if use_dark else z_all < -cfg.outlier_min
    at = np.arange(y_all.shape[1])
    found = np.zeros(y_all.shape, bool)
    for i, y in enumerate(y_all):
        stretches = _runs(high[i])
        first = out = _grow(_rays(z_all[i], line, stretches, y, noise[i], cfg) | holes[i], cfg.neighbor_channels)
        # A wide ray hides part of itself in the running median: look twice more, with what was found bridged.
        for _ in range(2):
            if (~out).sum() < 20:
                break
            bridged = np.interp(at, at[~out], y[~out])
            z = (y - median_filter(bridged, size=cfg.median_channels, mode="nearest")) / noise[i]
            more = _rays(z, line, stretches, y, noise[i], cfg)
            if not use_dark:
                more |= z < -cfg.outlier_min
            wider = first | _grow(more, cfg.neighbor_channels)
            if wider.sum() == out.sum():
                break
            out = wider
        found[i] = out
    masks[:, window] = found
    return masks


@dataclass(frozen=True)
class BandCheck:
    """What ``check_bands`` found for one band."""

    center_cm1: float
    height_over_error: float
    channels_left: int
    measured: bool
    kept: bool


def check_bands(
    x: np.ndarray, y: np.ndarray, use: np.ndarray, peaks: Sequence, roi: Tuple[float, float], cfg: HydrationMaskConfig,
) -> List[BandCheck]:
    """Check the height of every peak of one hydration fit.

    With the fit's centers and widths held, all heights and a straight line are solved together by linear least
    squares on the channels that were fitted. A band is kept when its height is ``band_height_min`` times its standard
    error, and is measured when ``band_channels_min`` fitted channels lie inside its half width.

    Args:
        x, y: The fit's input spectrum, all channels.
        use: True where a channel was given to the fit.
        peaks: The fit's peaks (``m_cm1``, ``fwhm``).
        roi: The fit range.
        cfg: The settings.
    """
    noise = float(channel_noise(y[cfg.window(x)]))
    fitted = use & (x >= roi[0]) & (x <= roi[1])
    xf, yf = x[fitted], y[fitted]
    # A fixed unit of 600 cm^-1 for the slope keeps rounding reproducible
    # at the height threshold, as does squaring before dividing.
    shapes = [np.exp(-4 * np.log(2) * (xf - p.m_cm1) ** 2 / p.fwhm ** 2) for p in peaks]
    a = np.column_stack([*shapes, np.ones(xf.size), (xf - np.mean(roi)) / 600])
    try:
        c = np.linalg.inv(a.T @ a)
        q = c @ (a.T @ yf)
        rest = yf - a @ q
        ratios = q / (max(rest.std(ddof=min(a.shape[1], xf.size - 1)), noise) * np.sqrt(np.diag(c)))
    except np.linalg.LinAlgError:
        ratios = np.zeros(len(peaks))
    checks = []
    for p, ratio in zip(peaks, ratios):
        left = int((np.abs(xf - p.m_cm1) <= 0.5 * p.fwhm).sum())
        measured = left >= cfg.band_channels_min
        kept = bool(measured and ratio >= cfg.band_height_min)
        checks.append(BandCheck(float(p.m_cm1), float(ratio), left, measured, kept))
    return checks
