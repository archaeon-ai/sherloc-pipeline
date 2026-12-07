"""The rising-baseline detector inside fit_hydration, on a synthetic scan."""

import copy
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from sherloc_pipeline.config import load_config
from sherloc_pipeline.services.fitting import FittingService
from sherloc_pipeline.services.runtime import RuntimeContext

SOL = "0921"
TARGET = "Test_Target"
SCAN = "detail_1"
X = np.linspace(238.4, 4765.1, 523)


def _spectra():
    """Point 0: flat baseline with an O-H band. Point 1: the same band on a strong rise."""
    rng = np.random.default_rng(713)
    peak = 400.0 * np.exp(-0.5 * ((X - 3400.0) / 120.0) ** 2)
    flat = 100.0 + peak + rng.normal(0.0, 5.0, size=X.shape)
    rising = 100.0 + 0.3 * np.clip(X - 750.0, 0.0, None) + peak + rng.normal(0.0, 5.0, size=X.shape)
    return {"raman_shift": X, "0": flat, "1": rising}


def _write_scan(base: Path, *, baselined_only: bool = False, spectra=None) -> None:
    base.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(spectra or _spectra())
    stem = f"{SOL}_{TARGET}_{SCAN}_R1_normalized"
    if baselined_only:
        df.to_csv(base / f"{stem}_baselined.csv", index=False)
        return
    df.to_csv(base / f"{stem}.csv", index=False)
    df.to_csv(base / f"{stem}_despiked.csv", index=False)


def _service(tmp_path, rising_baseline=None) -> FittingService:
    cfg = copy.deepcopy(load_config())
    cfg.fitting = dict(cfg.fitting or {})
    cfg.fitting["parallel_workers"] = 1
    if rising_baseline is not None:
        cfg.fitting["hydration_rising_baseline"] = rising_baseline
    context = RuntimeContext.bootstrap(
        data_dir=tmp_path / "data", results_dir=tmp_path / "results", config=cfg
    )
    return FittingService(context=context)


def _run_fit(service, base):
    scan_ctx = MagicMock()
    scan_ctx.base_data_dir = base
    scan_ctx.results_dir = base
    ingestion = MagicMock()
    ingestion.get_results_path.return_value = base
    with patch("sherloc_pipeline.services.fitting.resolve_scan_context", return_value=scan_ctx), \
         patch("sherloc_pipeline.core.data_ingestion.DataIngestion", return_value=ingestion):
        return service.fit_hydration(sol=SOL, target=TARGET, scan=SCAN)


def _summary(base):
    return pd.read_csv(base / f"{SOL}_{TARGET}_{SCAN}_R1_hydration_summary.csv").set_index("point")


def _fit_dir(base):
    return base / "hydration_fit"


def _point_peaks(base, point):
    return _fit_dir(base) / f"{SOL}_{TARGET}_{SCAN}_R1_point{point}_hydration_peaks.csv"


def _accepted(base):
    return _fit_dir(base) / f"{SOL}_{TARGET}_{SCAN}_R1_hydration_accepted_peaks.csv"


@pytest.fixture
def base(tmp_path):
    b = tmp_path / "results" / SCAN
    _write_scan(b)
    return b


def test_flagged_point_has_no_hydration_rows_and_is_listed_in_summary(tmp_path, base):
    _run_fit(_service(tmp_path), base)

    acc = pd.read_csv(_accepted(base))
    assert set(acc["point"]) == {0}
    assert _point_peaks(base, 0).exists()
    assert not _point_peaks(base, 1).exists()

    summary = _summary(base)
    columns = {"b_lowA", "rise_rel", "rise_noise", "rising_baseline_flagged", "rising_baseline_note"}
    assert columns <= set(summary.columns)
    assert bool(summary.loc[1, "rising_baseline_flagged"]) is True
    assert summary.loc[1, "rise_rel"] > 0.923
    assert summary.loc[1, "rise_noise"] > 2.0
    assert bool(summary.loc[0, "rising_baseline_flagged"]) is False
    assert summary.loc[0, "rise_rel"] < 0.923
    assert bool(summary.loc[0, "oh_detected"]) is True


def test_flagged_point_drops_an_earlier_runs_artifacts(tmp_path, base):
    _run_fit(_service(tmp_path, rising_baseline={"enabled": False}), base)
    assert _point_peaks(base, 1).exists()

    _run_fit(_service(tmp_path), base)
    assert not _point_peaks(base, 1).exists()
    assert not (_fit_dir(base) / f"{SOL}_{TARGET}_{SCAN}_R1_point1_hydration_fit.png").exists()


def test_switch_off_keeps_the_previous_behavior(tmp_path, base):
    result = _run_fit(_service(tmp_path, rising_baseline={"enabled": False}), base)

    acc = pd.read_csv(_accepted(base))
    assert set(acc["point"]) == {0, 1}
    assert result.metadata["total_accepted_peaks"] == len(acc)
    summary = _summary(base)
    assert list(summary.reset_index().columns) == ["point", "oh_detected", "oh_r2", "oh_n_accepted"]
    assert "points_not_assessed" not in result.metadata


def test_unflagged_point_rows_are_byte_identical_to_switch_off(tmp_path, base):
    _run_fit(_service(tmp_path, rising_baseline={"enabled": False}), base)
    off_point = _point_peaks(base, 0).read_bytes()
    off_rows = pd.read_csv(_accepted(base))
    off_rows = off_rows[off_rows["point"] == 0].to_csv(index=False)

    _run_fit(_service(tmp_path), base)
    assert _point_peaks(base, 0).read_bytes() == off_point
    on_rows = pd.read_csv(_accepted(base)).to_csv(index=False)
    assert on_rows == off_rows


def test_higher_cut_lets_the_rising_point_through(tmp_path, base):
    _run_fit(_service(tmp_path, rising_baseline={"enabled": True, "rr_cut": 1e9}), base)
    assert set(pd.read_csv(_accepted(base))["point"]) == {0, 1}
    assert not _summary(base)["rising_baseline_flagged"].any()


def test_baselined_input_records_no_statistic(tmp_path):
    """A fit that falls back to the baseline-subtracted file has no fitted baseline to test."""
    b = tmp_path / "results" / SCAN
    _write_scan(b, baselined_only=True)
    _run_fit(_service(tmp_path), b)

    summary = _summary(b)
    assert summary["b_lowA"].isna().all()
    assert not summary["rising_baseline_flagged"].any()
    assert (summary["rising_baseline_note"] == "input_baselined").all()


def test_skipped_point_reads_as_not_assessed_not_as_no_band(tmp_path, base):
    """A skipped point was not judged: its row must not say that no O-H band was found."""
    result = _run_fit(_service(tmp_path), base)

    summary = _summary(base)
    assert pd.isna(summary.loc[1, "oh_detected"]), "a skipped point reads as no O-H band"
    assert bool(summary.loc[1, "oh_assessed"]) is False
    assert pd.isna(summary.loc[1, "oh_n_accepted"])
    assert pd.isna(summary.loc[1, "oh_r2"])
    assert summary.loc[1, "rising_baseline_note"] == "skipped_rising_baseline"

    assert bool(summary.loc[0, "oh_assessed"]) is True
    assert bool(summary.loc[0, "oh_detected"]) is True
    assert pd.isna(summary.loc[0, "rising_baseline_note"])
    assert result.metadata["points_not_assessed"] == 1


def test_points_without_a_statistic_are_still_assessed(tmp_path):
    """No value (here: baseline-subtracted input) means no flag, so the fit judges the point."""
    b = tmp_path / "results" / SCAN
    _write_scan(b, baselined_only=True)
    result = _run_fit(_service(tmp_path), b)

    summary = _summary(b)
    assert summary["oh_assessed"].astype(bool).all()
    assert summary["oh_detected"].notna().all()
    assert result.metadata["points_not_assessed"] == 0


def _one_point_scan(tmp_path, y):
    b = tmp_path / "results" / SCAN
    peak = 400.0 * np.exp(-0.5 * ((X - 3400.0) / 120.0) ** 2)
    _write_scan(b, spectra={"raman_shift": X, "0": y + peak})
    return b


def test_gentle_rise_on_a_clean_point_is_fitted(tmp_path):
    """A gentle rise at low noise is small next to the baseline level, so the point is assessed."""
    y = 100.0 + 0.005 * np.clip(X - 750.0, 0.0, None) + np.random.default_rng(1).normal(0.0, 0.5, X.shape)
    b = _one_point_scan(tmp_path, y)
    _run_fit(_service(tmp_path), b)

    summary = _summary(b)
    assert bool(summary.loc[0, "rising_baseline_flagged"]) is False
    assert bool(summary.loc[0, "oh_assessed"]) is True
    assert set(pd.read_csv(_accepted(b))["point"]) == {0}


def test_baseline_level_not_positive_gives_no_statistic_and_the_point_is_fitted(tmp_path):
    y = -500.0 + 0.1 * np.clip(X - 750.0, 0.0, None) + np.random.default_rng(2).normal(0.0, 5.0, X.shape)
    b = _one_point_scan(tmp_path, y)
    _run_fit(_service(tmp_path), b)

    summary = _summary(b)
    assert summary.loc[0, "rising_baseline_note"] == "baseline_level_not_positive"
    assert pd.isna(summary.loc[0, "rise_rel"])
    assert bool(summary.loc[0, "rising_baseline_flagged"]) is False
    assert bool(summary.loc[0, "oh_assessed"]) is True
    assert set(pd.read_csv(_accepted(b))["point"]) == {0}
