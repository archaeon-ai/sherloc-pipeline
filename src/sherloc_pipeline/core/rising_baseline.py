"""Rising-baseline detector for hydration fits.

``b_lowA`` is the least-squares slope of a point's fitted asPLS baseline over
``range_cm1`` (Raman shift in units of 1000 cm-1), divided by the channel noise
of the spectrum above ``noise_from_cm1``. The baseline is preprocessing's asPLS
fit with preprocessing's settings, refitted here on the fit input before any
baseline subtraction. It catches a baseline that rises below the hydration
window, including the low flank of a peak that reaches below 2800 cm-1. A hump
confined above 2800 cm-1, with no rise below it, is not caught. The value is in
noise units, so the same baseline shape scores higher on a less noisy spectrum.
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


@dataclass(frozen=True)
class RisingBaselineConfig:
    enabled: bool = True
    cut: float = 2.7
    range_cm1: Tuple[float, float] = (750.0, 2800.0)
    noise_from_cm1: float = 750.0
    baseline: BaselineParams = field(default_factory=BaselineParams)
    keep_windows: Tuple[Tuple[float, float], ...] = _KEEP_WINDOWS
    keep_weight: float = 0.01

    @classmethod
    def from_config(cls, cfg) -> "RisingBaselineConfig":
        """Read ``fitting.hydration_rising_baseline`` and ``preprocessing.baseline``."""
        rb = (cfg.fitting or {}).get("hydration_rising_baseline") or {}
        bl = (cfg.preprocessing or {}).get("baseline") or {}
        kw = bl.get("keep_windows") or _KEEP_WINDOWS
        return cls(
            enabled=bool(rb.get("enabled", True)),
            cut=float(rb.get("cut", 2.7)),
            range_cm1=tuple(float(v) for v in rb.get("range_cm1", (750.0, 2800.0))),
            noise_from_cm1=float(rb.get("noise_from_cm1", 750.0)),
            baseline=BaselineParams(
                lam=float(bl.get("lam", 1e6)),
                asymmetric_coef=float(bl.get("asymmetric_coef", 0.01)),
                iters=int(bl.get("iters", 10)),
                diff_order=int(bl.get("diff_order", 2)),
                tol=float(bl.get("tol", 1e-3)),
            ),
            keep_windows=tuple(tuple(float(v) for v in w) for w in kw),
            keep_weight=float(bl.get("keep_weight", 0.01)),
        )


def rising_baseline_slope(
    x: np.ndarray, y: np.ndarray, cfg: RisingBaselineConfig
) -> Tuple[Optional[float], str]:
    """Return ``(b_lowA, note)``; ``b_lowA`` is None, with a reason in ``note``, when undefined."""
    if not np.all(np.isfinite(y)):
        return None, "non_finite_spectrum"
    low = (x >= cfg.range_cm1[0]) & (x < cfg.range_cm1[1])
    if int(low.sum()) < 2:
        return None, "range_too_few_channels"
    d = np.diff(y[x >= cfg.noise_from_cm1])
    s = float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)) if d.size else float("nan")
    if not np.isfinite(s) or s <= 0:
        return None, "noise_not_positive"
    weights = build_weight_vector_from_windows(x, cfg.keep_windows, 1.0, cfg.keep_weight)
    _, base = fit_baseline(pd.Series(y), cfg.baseline, weights)
    slope = np.polyfit(x[low] / 1000.0, base.to_numpy()[low], 1)[0]
    return float(slope) / s, ""
