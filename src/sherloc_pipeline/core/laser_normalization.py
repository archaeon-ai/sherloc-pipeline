"""Laser normalization: photodiode-based spectral intensity correction."""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional

from sherloc_pipeline.models.region_count import resolve_region_count
from sherloc_pipeline.core.utils import require_file

from sherloc_pipeline.core.calibration import (
    calculate_loupe_wavelength_wavenumber,
    get_region_wavelength_mask,
)

logger = logging.getLogger(__name__)


def read_photodiode_data(photodiode_file: Path) -> pd.DataFrame:
    """
    Read photodiode data from CSV file.

    Args:
        photodiode_file: Path to photodiodeRaw.csv file

    Returns:
        DataFrame with photodiode data (spectra × shots)
    """
    df = pd.read_csv(photodiode_file)
    logger.info(f"Loaded photodiode data: {df.shape[0]} spectra, {df.shape[1]} shots")
    return df


def calculate_photodiode_summary(photodiode_df: pd.DataFrame) -> np.ndarray:
    """
    Calculate photodiode summary by taking mean across shots for each spectrum.

    This matches Loupe's logic: photodiodeSummary = photodiodeAll.mean(axis=1)

    Args:
        photodiode_df: DataFrame with photodiode data (spectra × shots)

    Returns:
        Array of mean photodiode values for each spectrum
    """
    summary = photodiode_df.mean(axis=1).values
    logger.info(f"Calculated photodiode summary: {len(summary)} values, range {summary.min():.2f}-{summary.max():.2f}")
    return summary


def calculate_normalization_factors(photodiode_summary: np.ndarray) -> np.ndarray:
    """
    Calculate laser normalization factors using Loupe's method.

    Formula: norm_factors = max(pd) / pd_i for each spectrum
    This matches Loupe's logic: [max(_pd)/_pd_i for _pd_i in _pd]

    Args:
        photodiode_summary: Array of mean photodiode values

    Returns:
        Array of normalization factors
    """
    max_pd = np.max(photodiode_summary)
    norm_factors = max_pd / photodiode_summary
    logger.info(f"Calculated normalization factors: range {norm_factors.min():.3f}-{norm_factors.max():.3f}")
    return norm_factors


def process_laser_normalization(
    working_dir: Path,
    sol: str,
    target: str,
    scan: str,
    processing_flag: str = "N",
    generate_plots: bool = True,
    results_dir: Path = None,
    *,
    output_dir: Path,
) -> Path:
    """
    Process laser normalization for darkSubSpectra data only (matching Loupe behavior).

    This function performs the laser normalization workflow exactly like Loupe:
    1. Read photodiode data and calculate normalization factors
    2. Read darkSubSpectra data and split into R1, R2, R3 regions
    3. Apply normalization to each region separately
    4. Write normalized data to ``output_dir``
    5. Generate comparison plots (optional)

    The working directory is input data and is only read: nothing in it is
    written or rewritten (issue #131).

    Args:
        working_dir: Path to the working directory containing the data files
        sol: Sol number for plot filenames (required)
        target: Target name for plot filenames (required)
        scan: Scan type for plot filenames (required)
        processing_flag: Processing flag to append to output filenames (default: "N")
        generate_plots: Whether to generate comparison plots (default: True)
        results_dir: Base results directory (default: None, will use config)
        output_dir: Directory that receives ``darkSubSpectra{processing_flag}.csv``
            (normally the scan's results folder). Must lie outside
            ``working_dir``; so must the plot directory.

    Returns:
        Path of the normalized spectra file written.
    """
    logger.info(f"Starting laser normalization for {working_dir}")
    output_dir = Path(output_dir)
    _refuse_inside_workspace(output_dir, working_dir, "output_dir")

    # Read photodiode data and calculate normalization factors
    photodiode_file = working_dir / "photodiodeRaw.csv"
    require_file(photodiode_file, "Photodiode file not found")

    logger.info(f"Using photodiode data: {photodiode_file}")
    photodiode_df = read_photodiode_data(photodiode_file)
    photodiode_summary = calculate_photodiode_summary(photodiode_df)
    norm_factors = calculate_normalization_factors(photodiode_summary)

    # Read n_spectra from loupe.csv
    loupe_file = working_dir / "loupe.csv"
    require_file(loupe_file, "Loupe file not found")

    # Read loupe.csv as key-value pairs
    loupe_df = pd.read_csv(loupe_file, header=None, names=['key', 'value'])
    loupe_n_spectra = int(loupe_df[loupe_df['key'] == 'n_spectra']['value'].iloc[0])
    logger.info(f"n_spectra from loupe.csv: {loupe_n_spectra}")
    # The spectra files' own region count wins when it differs (multishot
    # reductions); a malformed file or disagreeing files are refused.
    n_spectra = resolve_region_count(working_dir, loupe_n_spectra).n_spectra

    # Read darkSubSpectra data and split into regions (like Loupe)
    dark_sub_file = working_dir / "darkSubSpectra.csv"
    require_file(dark_sub_file, "DarkSub spectra file not found")

    logger.info("Loading darkSubSpectra data...")
    # Read the full file first (string dtype avoids pandas DtypeWarning on mixed rows)
    full_dark_sub = pd.read_csv(dark_sub_file, dtype=str, low_memory=False)
    logger.info(f"Dark-subtracted spectra: {len(full_dark_sub)} rows, {len(full_dark_sub.columns)} columns")

    # Split into R1, R2, R3 regions (matching Loupe's logic: each region is
    # preceded by its own header row). pandas takes the first header as the
    # column names, so the R2 and R3 headers sit at iloc[n] and iloc[2n+1];
    # the same layout core/data_ingestion.py reads.
    check_section_headers(full_dark_sub, n_spectra, dark_sub_file)
    R1 = full_dark_sub.iloc[0:n_spectra].copy()
    R2 = full_dark_sub.iloc[n_spectra+1:2*n_spectra+1].copy()
    R3 = full_dark_sub.iloc[2*n_spectra+2:3*n_spectra+2].copy()

    logger.info(f"Split into regions: R1={len(R1)} rows, R2={len(R2)} rows, R3={len(R3)} rows")

    # Apply normalization to each region (like Loupe)
    logger.info("Applying laser normalization to darkSubSpectra regions...")

    # Convert data to numeric before normalization (handle string values)
    R1_numeric = R1.apply(pd.to_numeric, errors='coerce')
    R2_numeric = R2.apply(pd.to_numeric, errors='coerce')
    R3_numeric = R3.apply(pd.to_numeric, errors='coerce')

    R1_norm = R1_numeric.multiply(norm_factors, axis='rows')
    R2_norm = R2_numeric.multiply(norm_factors, axis='rows')
    R3_norm = R3_numeric.multiply(norm_factors, axis='rows')

    # Write normalized data back (concatenate R1+R2+R3 like Loupe's writeSpectraRegions)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"darkSubSpectra{processing_flag}.csv"
    logger.info(f"Writing normalized darkSubSpectra to {output_file}")

    # Write in the same format as Loupe's writeSpectraRegions
    R1_norm.to_csv(output_file, header=True, index=False, float_format='%.3f')
    R2_norm.to_csv(output_file, mode='a', header=True, index=False, float_format='%.3f')
    R3_norm.to_csv(output_file, mode='a', header=True, index=False, float_format='%.3f')

    # Generate comparison plots by default (can be disabled by caller via --no-plots)
    if generate_plots:
        logger.info("Generating comparison plots...")

        # Get n_channels for wavelength calculation
        n_channels = int(loupe_df[loupe_df['key'] == 'n_channels']['value'].iloc[0])

        # Calculate wavelength and wavenumber arrays
        wavelength, wavenumber = calculate_loupe_wavelength_wavenumber(n_channels)

        # Create results directory for plots - use per-scan subfolder structure
        if results_dir is None:
            # Get the proper results directory from the config
            from ..config import get_config
            config = get_config()
            base_data_dir = working_dir.parent.parent.parent.parent.parent  # Go up to sherloc directory
            results_dir = base_data_dir / config.output.get('results_dir', 'results')

        # Create the test_plots subdirectory under [sol]_[scan]
        test_plots_dir = results_dir / target / f"{sol}_{scan}" / "test_plots"
        _refuse_inside_workspace(test_plots_dir, working_dir, "plot directory")
        test_plots_dir.mkdir(parents=True, exist_ok=True)

        # Generate plots for each region
        regions = ['R1', 'R2', 'R3']
        for region in regions:
            try:
                from sherloc_pipeline.visualization.normalization_plots import create_region_comparison_plot
                create_region_comparison_plot(
                    R1_numeric if region == 'R1' else R2_numeric if region == 'R2' else R3_numeric,
                    R1_norm if region == 'R1' else R2_norm if region == 'R2' else R3_norm,
                    wavelength, wavenumber, region, test_plots_dir, sol, target, scan
                )
            except Exception as e:
                logger.error(f"Failed to create {region} comparison plot: {e}")

        logger.info(f"Comparison plots saved to: {test_plots_dir}")

    logger.info("Laser normalization completed successfully")
    return output_file




def _refuse_inside_workspace(destination: Path, working_dir: Path, what: str) -> None:
    """Raise unless ``destination`` lies outside the input workspace (issue #131).

    Both paths are resolved, so a symlink into the workspace is caught too.
    """
    workspace = Path(working_dir).resolve()
    resolved = Path(destination).resolve()
    if resolved == workspace or resolved.is_relative_to(workspace):
        raise ValueError(
            f"{what} {destination} is inside the input workspace {working_dir}; "
            "laser normalization never writes into the workspace"
        )


def check_section_headers(dark_sub: pd.DataFrame, n_spectra: int, source: Path) -> None:
    """Raise unless the R2 and R3 section headers are where the region split expects them."""
    expected = {"R1": None, "R2": n_spectra, "R3": 2 * n_spectra + 1}
    found = {"R1": str(dark_sub.columns[0]) if len(dark_sub.columns) else ""}
    for region in ("R2", "R3"):
        row = expected[region]
        found[region] = str(dark_sub.iat[row, 0]) if row < len(dark_sub) else "<missing>"
    bad = [r for r in expected if not found[r].startswith(f"{r}_Channel")]
    if bad or len(dark_sub) != 3 * n_spectra + 2:
        raise ValueError(
            f"{source}: section header rows not where expected for n_spectra={n_spectra} "
            f"(want {3 * n_spectra + 2} rows after the first header with R2/R3 headers at "
            f"{expected['R2']}/{expected['R3']}; got {len(dark_sub)} rows, "
            f"headers {', '.join(f'{r}={found[r][:16]!r}' for r in expected)})"
        )
