"""Fit a Workbench spectrum on the channels used for hydration."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from sherloc_pipeline.core.hydration_mask import HydrationMaskConfig
from sherloc_pipeline.models.fitting import FitResult


def fitted_channels(config, x: np.ndarray, positions: Sequence[int] | None) -> np.ndarray | None:
    """None means unscreened. An empty list still enables both band tests."""
    if positions is None:
        return None
    settings = HydrationMaskConfig.from_config(config)
    if not settings.enabled:
        return None
    use = np.ones(len(x), dtype=bool)
    use[list(positions)] = False
    if (~use & ~settings.window(x)).any():
        raise ValueError("Hydration mask positions must lie in the screening window")
    return use


def fit_interactive_hydration(
    fit: Callable, x: np.ndarray, y: np.ndarray, config: dict, roi: tuple, use: np.ndarray | None,
) -> tuple[FitResult, np.ndarray]:
    """Fit only the available samples. Evaluate the fitted line on the display axis."""
    if use is None:
        result, _, line = fit(x, y, config, roi)
        return result, line

    inside = (x >= roi[0]) & (x <= roi[1])
    rows = np.flatnonzero(inside & use)
    line = np.zeros_like(x)
    if rows.size < 10:
        return FitResult([], 0.0, float("inf"), 0, ["no_peaks_detected"], n_samples=int(rows.size)), line

    result, _, fitted_line = fit(x[use], y[use], config, roi)
    line[use] = fitted_line
    # The fitted line extends through gaps, including one at either end.
    # No interpolated intensities go back into the fit or its statistics.
    first, last = rows[0], rows[-1]
    slope = (line[last] - line[first]) / (x[last] - x[first])
    gap = inside & ~use
    line[gap] = line[first] + slope * (x[gap] - x[first])
    return result, line
