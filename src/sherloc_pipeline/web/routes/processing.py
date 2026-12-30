"""Stateless endpoints and input adapters for interactive spectrum processing."""

import hashlib
import io
import re
from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from sherloc_pipeline.core.baseline import fit_baseline
from sherloc_pipeline.core.fitting import fit_hydration_spectrum, fit_spectrum
from sherloc_pipeline.core.fluor_fitting import fit_fluorescence_spectrum
from sherloc_pipeline.core.mineral_id import load_mineral_rules
from sherloc_pipeline.core.preprocessing import despike_r1_spectrum
from sherloc_pipeline.services.interactive_processing import (
    InteractiveSteps, StepError, background_exposure, fit_baseline_in_range,
)
from sherloc_pipeline.web.hydration_batch_check import hydration_batch_check
from sherloc_pipeline.web.schemas import (
    BackgroundRequest, BackgroundResponse, BaselineRequest, BaselineResponse,
    DespikeRequest, DespikeResponse, FitRequest, FitResponse,
)

router = APIRouter(prefix="/api", tags=["processing"])


def _fit_baseline_in_range(x, y, params, wavenumber_range):
    return fit_baseline_in_range(x, y, params, wavenumber_range, fit_baseline)


def _background_pulses_per_point(config) -> float:
    return background_exposure(config)[0]


def interactive_steps(config) -> InteractiveSteps:
    """Use the same functions, rules and asset resolver for both web views."""
    return InteractiveSteps(
        config=config,
        baseline_in_range=_fit_baseline_in_range,
        load_background=_load_background_standalone,
        despike_r1=despike_r1_spectrum,
        fit_raman=fit_spectrum,
        fit_hydration=fit_hydration_spectrum,
        fit_fluorescence=fit_fluorescence_spectrum,
        mineral_rules=load_mineral_rules,
        hydration_check=hydration_batch_check,
    )


def _response(step, body):
    try:
        return step(body).response
    except StepError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/process/baseline", response_model=BaselineResponse)
def process_baseline(request: Request, body: BaselineRequest) -> BaselineResponse:
    """Apply baseline correction to a provided spectrum."""
    return _response(interactive_steps(None).baseline, body)


@router.post("/process/fit", response_model=FitResponse)
def process_fit(request: Request, body: FitRequest) -> FitResponse:
    """Run peak fitting on a provided spectrum."""
    return _response(interactive_steps(request.app.state.config).fit, body)


@router.post("/process/despike", response_model=DespikeResponse)
def process_despike(request: Request, body: DespikeRequest) -> DespikeResponse:
    """Apply despiking (cosmic ray removal) to a provided spectrum."""
    return _response(interactive_steps(None).despike, body)


@router.post("/process/background", response_model=BackgroundResponse)
def process_background(request: Request, body: BackgroundRequest) -> BackgroundResponse:
    """Apply scaled background subtraction to a provided spectrum."""
    return _response(interactive_steps(request.app.state.config).background, body)


# Whitelisted background filename pattern. Operator-trusted config values
# only — but constrain anyway so a typo / mis-edit cannot escape the
# package-data directory (e.g., absolute path, parent-dir traversal).
_BACKGROUND_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.csv$")


def _load_background_standalone(
    config,
    bg_type: str,
) -> pd.DataFrame:
    """Load a background spectrum without requiring a full SpectralPlotService.

    Resolution order:

    1. Package-data (``sherloc_pipeline.data.background``) — primary
       source for the v1.0-beta containerized deployment. Tier-agnostic;
       same bytes serve ``PHASE_TIER=team`` and ``PHASE_TIER=public``.
       Loaded via :mod:`importlib.resources` so editable installs +
       wheel installs both resolve.
    2. Legacy FS search (``./data/background/`` + ``../background/``)
       — legacy local-filesystem dev runtimes where the operator may
       override with locally customized references.

    Args:
        config: Application config object (must have ``preprocessing`` dict).
        bg_type: Background type - "as" or "fs".

    Returns:
        DataFrame with columns ``raman_shift`` and ``intensity``.

    Raises:
        FileNotFoundError: if the requested background file is not in
            package-data AND not at any legacy FS location.
    """
    from pathlib import Path

    default_filenames = {
        "as": "Arm_Stowed_post-anomaly_900ppp_trimmed_mean_1266.csv",
        "fs": "Fused_Silica_Corning7980_Air_Subtracted-Bandwidth-35_SB-Pitt.csv",
    }
    default_column_mappings = {
        "as": {"raman_shift": "raman_shift", "intensity": "intensity"},
        "fs": {"raman_shift": "Raman shift (cm-1)", "intensity": "Intensity"},
    }

    # Read from config
    preprocessing = config.preprocessing if isinstance(config.preprocessing, dict) else {}
    bg_config = (
        preprocessing
        .get("background_subtraction", {})
        .get("backgrounds", {})
        .get(bg_type, {})
    )

    bg_filename = bg_config.get("file", default_filenames[bg_type])
    col_config = bg_config.get("columns", {})
    col_map = {
        "raman_shift": col_config.get("raman_shift", default_column_mappings[bg_type]["raman_shift"]),
        "intensity": col_config.get("intensity", default_column_mappings[bg_type]["intensity"]),
    }

    if not _BACKGROUND_FILENAME_RE.match(bg_filename):
        raise FileNotFoundError(
            f"Background filename rejected (must match "
            f"{_BACKGROUND_FILENAME_RE.pattern!r}): {bg_filename!r}"
        )

    bg_df = _read_packaged_background_csv(bg_filename)
    if bg_df is None:
        # Legacy FS search retained for local-filesystem dev installs
        # where the operator may symlink alternate references.
        data_root = Path("./data")
        possible_paths = [
            data_root / "background" / bg_filename,
            data_root.parent / "background" / bg_filename,
        ]
        bg_path = next((p for p in possible_paths if p.exists()), None)
        if bg_path is None:
            raise FileNotFoundError(
                f"Background file not found in package-data or legacy "
                f"FS: {bg_filename}. FS searched: "
                f"{[str(p) for p in possible_paths]}"
            )
        bg_df = _read_background_bytes(bg_path.read_bytes(), "local")

    selected = pd.DataFrame({
        "raman_shift": bg_df[col_map["raman_shift"]].values,
        "intensity": bg_df[col_map["intensity"]].values,
    })
    selected.attrs.update(bg_df.attrs, filename=bg_filename, columns=col_map)
    return selected


def _read_background_bytes(raw: bytes, source: str) -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(raw))
    frame.attrs.update(source=source, sha256=hashlib.sha256(raw).hexdigest())
    return frame


def _read_packaged_background_csv(filename: str) -> Optional[pd.DataFrame]:
    """Return DataFrame from ``sherloc_pipeline.data.background.<filename>`` or None.

    None signals "not shipped with this install" so the caller can fall
    back to legacy FS search. Any non-missing failure (decode error,
    permission error) propagates so the operator sees the root cause.
    """
    try:
        from importlib import resources
    except ImportError:  # pragma: no cover — 3.12 always has it
        return None
    pkg_files = resources.files("sherloc_pipeline.data.background")
    target = pkg_files / filename
    if not target.is_file():
        return None
    return _read_background_bytes(target.read_bytes(), "package")
