"""Rising-baseline detector for hydration fits (a two-part rule).

The baseline B is preprocessing's asPLS fit with preprocessing's settings,
refitted here on the fit input before any baseline subtraction. Its rise is
mean B over ``end_window_cm1`` (2600-2800 cm-1) minus mean B over
``start_window_cm1`` (750-950 cm-1). A point is flagged only when both parts
hold:

- the relative rise, rise / median B over ``range_cm1`` (750-2800 cm-1), is
  above ``rr_cut`` (0.923); and
- the rise in noise units, rise / s, is above ``rise_noise_min`` (2), where s
  is the channel noise of the spectrum above ``noise_from_cm1``.

It catches a baseline that rises steeply below the hydration window relative
to its own level, including the low flank of a peak that reaches below
2800 cm-1. A hump confined above 2800 cm-1, with no rise below it, is not
caught. A gentle rise is not flagged however clean the spectrum, and a rise
within the noise is not flagged however steep. ``b_lowA``, the least-squares
slope of B over the range per 1000 cm-1 in noise units, is reported but does
not decide the flag.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from sherloc_pipeline.core.baseline import (
    BaselineParams,
    build_weight_vector_from_windows,
    fit_baseline,
)

_KEEP_WINDOWS = ((600.0, 1130.0), (1300.0, 1720.0), (3000.0, 3800.0))


def _pair(v) -> Tuple[float, float]:
    return tuple(float(x) for x in v)


@dataclass(frozen=True)
class RisingBaselineConfig:
    enabled: bool = True
    rr_cut: float = 0.923
    rise_noise_min: float = 2.0
    range_cm1: Tuple[float, float] = (750.0, 2800.0)
    start_window_cm1: Tuple[float, float] = (750.0, 950.0)
    end_window_cm1: Tuple[float, float] = (2600.0, 2800.0)
    noise_from_cm1: float = 750.0
    baseline: BaselineParams = field(default_factory=BaselineParams)
    keep_windows: Tuple[Tuple[float, float], ...] = _KEEP_WINDOWS
    keep_weight: float = 0.01

    @classmethod
    def from_config(cls, cfg) -> "RisingBaselineConfig":
        """Read ``fitting.hydration_rising_baseline`` and ``preprocessing.baseline``."""
        rb = (cfg.fitting or {}).get("hydration_rising_baseline") or {}
        bl = (cfg.preprocessing or {}).get("baseline") or {}
        return cls(
            enabled=bool(rb.get("enabled", True)),
            rr_cut=float(rb.get("rr_cut", 0.923)),
            rise_noise_min=float(rb.get("rise_noise_min", 2.0)),
            range_cm1=_pair(rb.get("range_cm1", (750.0, 2800.0))),
            start_window_cm1=_pair(rb.get("start_window_cm1", (750.0, 950.0))),
            end_window_cm1=_pair(rb.get("end_window_cm1", (2600.0, 2800.0))),
            noise_from_cm1=float(rb.get("noise_from_cm1", 750.0)),
            baseline=BaselineParams(
                lam=float(bl.get("lam", 1e6)),
                asymmetric_coef=float(bl.get("asymmetric_coef", 0.01)),
                iters=int(bl.get("iters", 10)),
                diff_order=int(bl.get("diff_order", 2)),
                tol=float(bl.get("tol", 1e-3)),
            ),
            keep_windows=tuple(_pair(w) for w in (bl.get("keep_windows") or _KEEP_WINDOWS)),
            keep_weight=float(bl.get("keep_weight", 0.01)),
        )


@dataclass(frozen=True)
class RisingBaselineResult:
    b_lowA: Optional[float]
    rise_rel: Optional[float]
    rise_noise: Optional[float]
    flagged: bool
    note: str  # why a value is missing; "" when all three are defined


def rising_baseline_stats(x: np.ndarray, y: np.ndarray, cfg: RisingBaselineConfig) -> RisingBaselineResult:
    """Compute the rule's statistics for one point; undefined values are None with a reason."""
    none = lambda note: RisingBaselineResult(None, None, None, False, note)  # noqa: E731
    if not np.all(np.isfinite(y)):
        return none("non_finite_spectrum")
    low = (x >= cfg.range_cm1[0]) & (x < cfg.range_cm1[1])
    start = (x >= cfg.start_window_cm1[0]) & (x <= cfg.start_window_cm1[1])
    end = (x >= cfg.end_window_cm1[0]) & (x < cfg.end_window_cm1[1])
    if int(low.sum()) < 2 or not start.any() or not end.any():
        return none("range_too_few_channels")
    d = np.diff(y[x >= cfg.noise_from_cm1])
    s = float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)) if d.size else float("nan")
    if not np.isfinite(s) or s <= 0:
        return none("noise_not_positive")
    weights = build_weight_vector_from_windows(x, cfg.keep_windows, 1.0, cfg.keep_weight)
    B = fit_baseline(pd.Series(y), cfg.baseline, weights)[1].to_numpy()
    b_lowA = float(np.polyfit(x[low] / 1000.0, B[low], 1)[0]) / s
    rise = float(B[end].mean() - B[start].mean())
    level = float(np.median(B[low]))
    if level <= 0:
        return RisingBaselineResult(b_lowA, None, rise / s, False, "baseline_level_not_positive")
    rise_rel, rise_noise = rise / level, rise / s
    flagged = rise_rel > cfg.rr_cut and rise_noise > cfg.rise_noise_min
    return RisingBaselineResult(b_lowA, rise_rel, rise_noise, flagged, "")
