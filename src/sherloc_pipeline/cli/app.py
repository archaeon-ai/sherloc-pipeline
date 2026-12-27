"""CLI application for SHERLOC pipeline.

Provides commands:
    - init: Bootstrap SHERLOC_HOME and run database migrations
    - full-pipeline: Run complete processing workflow
    - apply-review: Apply manual review decisions and regenerate overlays
    - plot: Generate spectral plots from Loupe data or pipeline outputs
    - fit-fluor: Fit fluorescence spectra and persist peaks
    - persist-peaks: Persist Raman peak CSVs to database by domain
    - ingest: Ingest Loupe data into PHASE SQLite database
    - process-new: Ingest and process a new sol (unzip -> ingest -> pipeline)
    - pds-download: Download SHERLOC products from the PDS Geosciences Node
    - pds-ingest: Ingest PDS4 data into phase_pds.db
    - db-stats: Show database statistics
"""

import copy
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import sys
import click
import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

from sherloc_pipeline.services.pipeline import PipelineService
from sherloc_pipeline.services.review import ReviewService
from sherloc_pipeline.services.spectral import SpectralService, SpectralPlotRequest
from sherloc_pipeline.services.runtime import RuntimeContext
from sherloc_pipeline.services.errors import SherlocServiceError
from sherloc_pipeline.services.ingestion import IngestionService, IngestionError
from sherloc_pipeline.services.pds_ingestion import PDSIngestionService, PDSIngestionError
from sherloc_pipeline.services.pixl_ingestion import PixliseIngestionService, PixliseIngestionError
from sherloc_pipeline.config import get_config
from sherloc_pipeline.models.schemas.cli import CLIResult, CLIError
from sherloc_pipeline import __version__ as _pipeline_version

app = typer.Typer(
    name="sherloc",
    help="SHERLOC Mars 2020 Raman/Fluorescence Data Processing Pipeline",
    add_completion=False,
)

from sherloc_pipeline.cli.references import app as references_app

app.add_typer(references_app, name="references")



console = Console()


@app.callback()
def _main_callback(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Output structured JSON to stdout"),
) -> None:
    """SHERLOC pipeline CLI."""
    ctx.ensure_object(dict)
    ctx.obj["json"] = json_output


class DespikeMethod(str, Enum):
    """Closed CLI choice set for --despike-method.

    Mirrors ``services.preprocessing.VALID_DESPIKE_METHODS``; Typer rejects
    any other value at parse time with a nonzero exit and the choice list.
    """

    ml = "ml"
    modz = "modz"
    none = "none"


def _restore_config_after_command() -> None:
    """Give the shared config its values back when the running command ends.

    The override flags write into the config singleton so that every service of
    the command sees them. Without this, a later command or fit in the same
    process would keep them. Outside a command there is nothing to end, and the
    override stays.
    """
    ctx = click.get_current_context(silent=True)
    if ctx is None:
        return
    config = get_config()
    saved = [(section, copy.deepcopy(section)) for section in (config.preprocessing, config.fitting)]

    def restore() -> None:
        for section, values in saved:
            section.clear()
            section.update(values)

    ctx.call_on_close(restore)


def _apply_despike_method_override(despike_method: Optional[DespikeMethod]) -> None:
    """Override config preprocessing.despike.method from CLI --despike-method.

    None means "defer to config" (CLI > config > default "ml").
    The mutation targets the shared config singleton, the
    same mechanism as --trim-pct, so it propagates to every service the
    command constructs afterwards.
    """
    if despike_method is None:
        return
    _restore_config_after_command()
    despike_cfg = get_config().preprocessing.setdefault('despike', {})
    despike_cfg['method'] = despike_method.value
    console.print(f"[cyan]Despike method override: {despike_method.value}[/cyan]")


def _apply_allow_missing_background(allow: bool) -> None:
    """--allow-missing-background: run without background subtraction on averages.

    Sets preprocessing.background_subtraction.allow_missing on the shared
    config singleton; the run then records that it was not applied.
    """
    if not allow:
        return
    _restore_config_after_command()
    get_config().preprocessing.setdefault('background_subtraction', {})['allow_missing'] = True
    console.print("[yellow]Background subtraction may be skipped (--allow-missing-background); the run records it.[/yellow]")


def _apply_trim_pct_override(trim_pct: Optional[float]) -> None:
    """Override config trim_mean_baseline_pct from CLI --trim-pct flag."""
    if trim_pct is None:
        return
    if trim_pct < 0 or trim_pct > 50:
        console.print(f"[red]--trim-pct must be between 0 and 50, got {trim_pct}[/red]")
        raise typer.Exit(code=1)
    _restore_config_after_command()
    get_config().preprocessing['trim_mean_baseline_pct'] = trim_pct / 100.0
    console.print(f"[cyan]Trim override: {trim_pct}% per tail[/cyan]")


def _apply_model_selection_override(model_selection: Optional[str]) -> None:
    """Override config parsimony.model_selection from CLI --model-selection flag.

    Default (config.yaml): "aicc". Override to "ftest" for sequential
    F-test peak-count selection. See fitting.py for the trade-off.
    """
    if model_selection is None:
        return
    accepted = {"aicc", "ftest"}
    if model_selection not in accepted:
        console.print(
            f"[red]--model-selection must be one of {sorted(accepted)}, "
            f"got {model_selection!r}[/red]"
        )
        raise typer.Exit(code=1)
    _restore_config_after_command()
    fitting_cfg = get_config().fitting
    parsimony = fitting_cfg.setdefault("parsimony", {})
    parsimony["model_selection"] = model_selection
    console.print(f"[cyan]Model selection override: {model_selection}[/cyan]")


@app.command("full-pipeline")
def full_pipeline(
    ctx: typer.Context,
    sol: str = typer.Argument(..., help="Sol number (e.g., 0921)"),
    target: str = typer.Argument(..., help="Target name (e.g., Amherst_Point)"),
    scan: str = typer.Argument(..., help="Scan type (e.g., detail_1)"),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", help="Data directory (defaults to config)"),
    results_dir: Optional[Path] = typer.Option(None, "--results-dir", help="Results directory (defaults to config)"),
    trim_pct: Optional[float] = typer.Option(
        None, "--trim-pct",
        help="Override trim %% per tail (e.g., 8 for 8%%). Default: config.yaml (2%%).",
    ),
    model_selection: Optional[str] = typer.Option(
        None, "--model-selection",
        help="Peak-count model selection: 'aicc' or 'ftest'. Default: config.yaml (aicc).",
    ),
    despike_method: Optional[DespikeMethod] = typer.Option(
        None, "--despike-method",
        help="Cosmic-ray despike method: 'ml' (certified ML detector), "
             "'modz' (legacy rolling-median), or 'none'. Default: config.yaml (ml).",
    ),
    allow_missing_background: bool = typer.Option(
        False, "--allow-missing-background",
        help="Run without background subtraction on averages when no background "
             "spectrum resolves; the run records that it was not applied. "
             "Default: config.yaml (false: a missing background is an error).",
    ),
):
    """Run the complete SHERLOC processing pipeline.

    Workflow:
        1. Preprocessing (despike → baseline → background)
        2. Fitting (minerals, organics, hydration)
        3. Generate review tables
        4. Fit label averages
        5. Render spatial overlays

    Examples:
        sherloc full-pipeline 0921 Amherst_Point detail_1
        sherloc full-pipeline 0921 Amherst_Point detail_1 --trim-pct 8
        sherloc full-pipeline 0921 Amherst_Point detail_1 --model-selection ftest
    """
    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)

    try:
        _apply_trim_pct_override(trim_pct)
        _apply_model_selection_override(model_selection)
        _apply_despike_method_override(despike_method)
        _apply_allow_missing_background(allow_missing_background)
        service = PipelineService(console=console)
        result = service.run_full_pipeline(
            sol=sol,
            target=target,
            scan=scan,
            data_dir=data_dir,
            results_dir=results_dir,
        )

        if json_mode:
            import json as json_mod
            output = CLIResult(
                pipeline_version=_pipeline_version,
                command="full-pipeline",
                result={
                    "summary": result.summary,
                    "warnings": result.warnings or [],
                },
                metadata=result.metadata or {},
            )
            print(json_mod.dumps(output.model_dump(), default=str))
        else:
            console.print(f"\n[green]{result.summary}[/green]")
            if result.warnings:
                console.print("\n[yellow]Warnings:[/yellow]")
                for warning in result.warnings:
                    console.print(f"  - {warning}")

        sys.exit(0)

    except SherlocServiceError as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=e.message,
                exit_code=e.exit_code,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]✗ Pipeline failed: {e.message}[/red]")
        sys.exit(e.exit_code)
    except Exception as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]✗ Pipeline failed: {e}[/red]")
        sys.exit(1)


@app.command("apply-review")
def apply_review_cmd(
    ctx: typer.Context,
    sol: str = typer.Argument(..., help="Sol number (e.g., 0921)"),
    target: str = typer.Argument(..., help="Target name (e.g., Amherst_Point)"),
    scan: str = typer.Argument(..., help="Scan type (e.g., detail_1)"),
    regen: bool = typer.Option(False, "--regen", help="Regenerate spatial overlays with reviewed peaks"),
    upscale: Optional[int] = typer.Option(None, "--upscale", help="Upscale factor for overlays (defaults to config)"),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", help="Data directory (defaults to config)"),
    results_dir: Optional[Path] = typer.Option(None, "--results-dir", help="Results directory (defaults to config)"),
):
    """Apply manual review decisions and optionally regenerate overlays.

    This command:
        1. Reads the reviewed scan-level CSV (with user_keep flags)
        2. Updates target-level table
        3. Updates project-level master table
        4. If --regen, regenerates overlays with only user_keep=True peaks

    Workflow:
        1. Edit the scan CSV: results/<target>/<sol>_<scan>/<sol>_<target>_<scan>_accepted_peaks.csv
        2. Toggle user_keep column (True/False) for each peak
        3. Run: sherloc apply-review <sol> <target> <scan> --regen

    Example:
        sherloc apply-review 0921 Amherst_Point detail_1 --regen
    """
    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)

    try:
        service = ReviewService(console=console)
        result = service.apply_review(
            sol=sol,
            target=target,
            scan=scan,
            regenerate_overlays=regen,
            upscale=upscale,
            data_dir=data_dir,
            results_dir=results_dir,
        )

        if json_mode:
            import json as json_mod
            output = CLIResult(
                pipeline_version=_pipeline_version,
                command="apply-review",
                result={
                    "summary": result.summary,
                    "warnings": result.warnings or [],
                },
                metadata=result.metadata or {},
            )
            print(json_mod.dumps(output.model_dump(), default=str))
        else:
            console.print(f"\n[green]{result.summary}[/green]")
            if result.warnings:
                console.print("\n[yellow]Warnings:[/yellow]")
                for warning in result.warnings:
                    console.print(f"  - {warning}")

        sys.exit(0)

    except SherlocServiceError as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=e.message,
                exit_code=e.exit_code,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]✗ Review failed: {e.message}[/red]")
        sys.exit(e.exit_code)
    except FileNotFoundError as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type="FileNotFoundError",
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]✗ File not found: {e}[/red]")
        sys.exit(1)
    except ValueError as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type="ValueError",
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]✗ Invalid data: {e}[/red]")
        sys.exit(1)
    except Exception as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]✗ Review failed: {e}[/red]")
        sys.exit(1)


def _parse_range(value: str) -> Tuple[float, float]:
    """Parse comma-separated range string into tuple.
    
    Args:
        value: String in format "min,max" (e.g., "700,1200")
    
    Returns:
        Tuple of (min, max) as floats
        
    Raises:
        typer.BadParameter: If format is invalid
    """
    try:
        parts = value.split(",")
        if len(parts) != 2:
            raise typer.BadParameter(f"Expected format 'min,max', got '{value}'")
        return (float(parts[0].strip()), float(parts[1].strip()))
    except ValueError as e:
        raise typer.BadParameter(f"Could not parse range '{value}': {e}")


@app.command("plot")
def plot_cmd(
    ctx: typer.Context,
    # Scan identification (required)
    sol: str = typer.Option(..., "--sol", help="Sol number (e.g., 921 or 0921)"),
    target: str = typer.Option(..., "--target", help="Target name (e.g., Amherst_Point)"),
    scan: str = typer.Option(..., "--scan", help="Scan identifier (e.g., detail_1, line_1)"),
    
    # Mode selection (point mode options)
    point: Optional[int] = typer.Option(None, "--point", 
        help="Point index for single-point mode. Without --level: process from Loupe. With --level: load from results."),
    level: Optional[str] = typer.Option(None, "--level", 
        help="Load from pipeline outputs (legacy). Options: normalized, normalized_baselined, normalized_despiked_baselined"),
    
    # Subset mode option
    points: Optional[str] = typer.Option(None, "--points",
        help="Comma-separated point indices for subset averaging (e.g., 21,41,49,71,86)"),
    
    # Averaging options (averaged mode)
    avg: str = typer.Option("trim-mean", "--avg", 
        help="Averaging method: mean, median, or trim-mean"),
    trim_pct: float = typer.Option(2.0, "--trim-pct",
        help="Trim percentage for trim-mean (e.g., 2 for 2%%)"),
    
    # Processing options (averaged mode)
    background: Optional[str] = typer.Option(None, "--background", "-bg",
        help="Background type: 'as' (arm stowed) or 'fs' (fused silica)"),
    bgscale: str = typer.Option("auto", "--bgscale",
        help="Background scale: 'auto' (PPP-based) or explicit float (e.g., 0.7)"),
    baseline: bool = typer.Option(False, "--baseline", help="Apply baseline correction"),
    fit: bool = typer.Option(False, "--fit", help="Apply Gaussian fitting"),
    fit_range: Optional[str] = typer.Option(None, "--fit-range", 
        help="Fit range: min,max (e.g., 700,1200)"),
    single_peak: Optional[float] = typer.Option(None, "--single-peak",
        help="Fit single peak at specified center position (cm^-1)"),
    n_peaks: Optional[int] = typer.Option(None, "--n-peaks",
        help="Maximum number of peaks to fit (1-10)"),
    min_snr: Optional[float] = typer.Option(None, "--min-snr",
        help="Minimum SNR threshold for peak acceptance (default: 3.0 from config)"),
    fwhm_min: Optional[float] = typer.Option(None, "--fwhm-min",
        help="Minimum FWHM in cm^-1 for peak acceptance (default from config)"),
    fwhm_max: Optional[float] = typer.Option(None, "--fwhm-max",
        help="Maximum FWHM in cm^-1 for peak acceptance (default: 90 from config)"),
    
    # Axis controls
    xlim: Optional[str] = typer.Option(None, "--xlim", help="X-axis limits: min,max"),
    ylim: Optional[str] = typer.Option(None, "--ylim", help="Y-axis limits: min,max"),
    
    # Domain selection
    domain: Optional[str] = typer.Option(None, "--domain",
        help="Plot domain: raman (default), fluor, or both"),

    # Cosmic-ray despiking
    despike_method: Optional[DespikeMethod] = typer.Option(
        None, "--despike-method",
        help="Cosmic-ray despike method: 'ml' (stored masks from the DB; "
             "plot never runs inference), 'modz' (legacy, computed live), "
             "or 'none'. Default: config.yaml (ml). Ignored with --level "
             "(stored levels are not re-processed)."),

    # Export
    export: str = typer.Option("both", "--export",
        help="Export format: csv, png, or both"),
    no_metadata: bool = typer.Option(False, "--no-metadata",
        help="Skip JSON metadata file export"),

    # Path overrides
    data_dir: Optional[Path] = typer.Option(None, "--data-dir",
        help="Data directory (defaults to config)"),
    results_dir: Optional[Path] = typer.Option(None, "--results-dir",
        help="Results directory (defaults to config)"),
):
    """Generate spectral plots from Loupe data or pipeline outputs.
    
    AVERAGED MODE (default):
        Process Loupe data → averaged spectrum with optional background subtraction,
        baseline correction, and Gaussian fitting.
        
        Example:
            sherloc plot --sol 921 --target Amherst_Point --scan detail_1 \\
                --background fs --baseline --fit --export both
    
    SUBSET MODE:
        Average specific points. Triggered by --points option.
        
        Example:
            sherloc plot --sol 921 --target Amherst_Point --scan detail_1 \\
                --points 21,41,49,71,86,87,88,90,91,92,98 \\
                --avg trim-mean --background fs --baseline --fit --export both
    
    FITTING OPTIONS (requires --fit):
        --single-peak: Fit exactly one Gaussian near specified center (cm^-1).
        --n-peaks: Limit automatic peak detection to at most N peaks.
        --min-snr: Override minimum SNR threshold for peak acceptance (default: 3.0).
        --fwhm-min: Override minimum FWHM in cm^-1 (default from config).
        --fwhm-max: Override maximum FWHM in cm^-1 (default: 90).
        
        Examples:
            # Fit one peak seeded at 1090 cm^-1 (inside the config's hi-carb window)
            sherloc plot --sol 921 --target Amherst_Point --scan detail_1 \\
                --background fs --baseline --fit --single-peak 1090 \\
                --fit-range 1000,1200 --export both
            
            # Limit to 2 peaks maximum
            sherloc plot --sol 921 --target Amherst_Point --scan detail_1 \\
                --background fs --baseline --fit --n-peaks 2 --export both
            
            # Relax thresholds for weak peaks
            sherloc plot --sol 921 --target Amherst_Point --scan detail_1 \\
                --background fs --baseline --fit --min-snr 2.0 --fwhm-max 120 --export both
    
    POINT MODE:
        Visualize a single point spectrum.

        Without --level: Process from raw Loupe data (supports --background, --baseline, --fit)
        With --level: Load from pre-processed pipeline outputs

        Examples:
            # Process single point from Loupe data (new default)
            sherloc plot --sol 921 --target Amherst_Point --scan detail_1 \\
                --point 91 --background fs --baseline --fit --export both

            # Load from existing pipeline output (legacy)
            sherloc plot --sol 921 --target Amherst_Point --scan detail_1 \\
                --point 91 --level normalized_despiked_baselined \\
                --xlim 700,1300 --export png

    DOMAIN FLAG (--domain):
        Control which spectral domain to plot. Default is "raman".

        --domain raman   Raman peaks only (default)
        --domain fluor   Fluorescence peaks only
        --domain both    Combined Raman + fluorescence overlay

        Examples:
            sherloc plot --sol 293 --target Quartier --scan HDR_1 --fit --domain fluor
            sherloc plot --sol 293 --target Quartier --scan HDR_1 --fit --domain both

    Output files are saved to: results/<target>/plots/
    """
    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)

    try:
        _apply_despike_method_override(despike_method)

        # Parse --points if provided
        parsed_points: Optional[list[int]] = None
        if points is not None:
            try:
                parsed_points = [int(p.strip()) for p in points.split(",")]
            except ValueError:
                console.print(f"[red]✗ Invalid --points format: {points}[/red]")
                console.print("  Expected comma-separated integers (e.g., 21,41,49,71)")
                raise typer.Exit(code=1)
        
        # Determine mode (--point for single point, --points for subset, else averaged)
        if point is not None:
            mode = "point"
        elif parsed_points is not None:
            mode = "subset"
        else:
            mode = "averaged"
        
        # Validate --point and --points are mutually exclusive
        if point is not None and parsed_points is not None:
            console.print("[red]✗ --point and --points are mutually exclusive[/red]")
            console.print("  Use --point for single-point visualization")
            console.print("  Use --points for subset averaging")
            raise typer.Exit(code=1)
        
        # Validate point mode requirements
        if mode == "point":
            # level is optional - determines data source:
            # - With level: load from pre-processed pipeline outputs (legacy)
            # - Without level: process from raw Loupe data (new behavior)
            
            # If level is provided, validate it
            if level is not None:
                valid_levels = {"normalized", "normalized_baselined", "normalized_despiked_baselined"}
                if level not in valid_levels:
                    console.print(f"[red]✗ Invalid level: {level}[/red]")
                    console.print(f"  Valid options: {', '.join(sorted(valid_levels))}")
                    raise typer.Exit(code=1)
                
                # Warn if processing flags are set with --level (they'll be ignored)
                if background or baseline or fit:
                    console.print("[yellow]⚠ Processing flags (--background, --baseline, --fit) are ignored when --level is specified.[/yellow]")
                    console.print("  Remove --level to process from Loupe data with these options.")
        
        # Validate subset mode requirements
        if mode == "subset":
            assert parsed_points is not None
            if len(parsed_points) < 2:
                console.print("[red]✗ --points requires at least 2 points to average[/red]")
                raise typer.Exit(code=1)
        
        # Validate domain
        valid_domains = ("raman", "fluor", "both")
        parsed_domain = domain or "raman"
        if parsed_domain not in valid_domains:
            console.print(f"[red]✗ Invalid domain: {parsed_domain}[/red]")
            console.print(f"  Valid options: {', '.join(valid_domains)}")
            raise typer.Exit(code=1)

        # Validate averaging method (averaged mode only)
        if avg not in ("mean", "median", "trim-mean"):
            console.print(f"[red]✗ Invalid averaging method: {avg}[/red]")
            console.print("  Valid options: mean, median, trim-mean")
            raise typer.Exit(code=1)
        
        # Validate background
        if background is not None and background not in ("as", "fs"):
            console.print(f"[red]✗ Invalid background: {background}[/red]")
            console.print("  Valid options: as (arm stowed), fs (fused silica)")
            raise typer.Exit(code=1)
        
        # Parse bgscale
        parsed_bgscale: float | str
        if bgscale == "auto":
            parsed_bgscale = "auto"
        else:
            try:
                parsed_bgscale = float(bgscale)
            except ValueError:
                console.print(f"[red]✗ Invalid bgscale: {bgscale}[/red]")
                console.print("  Must be 'auto' or a number (e.g., 0.7)")
                raise typer.Exit(code=1)
        
        # Validate export format
        if export not in ("csv", "png", "both"):
            console.print(f"[red]✗ Invalid export format: {export}[/red]")
            console.print("  Valid options: csv, png, both")
            raise typer.Exit(code=1)
        
        # Validate single_peak and n_peaks mutual exclusivity
        if single_peak is not None and n_peaks is not None:
            console.print("[red]✗ --single-peak and --n-peaks are mutually exclusive[/red]")
            raise typer.Exit(code=1)
        
        # Validate that single_peak requires --fit
        if single_peak is not None and not fit:
            console.print("[red]✗ --single-peak requires --fit to be enabled[/red]")
            raise typer.Exit(code=1)
        
        # Validate that n_peaks requires --fit
        if n_peaks is not None and not fit:
            console.print("[red]✗ --n-peaks requires --fit to be enabled[/red]")
            raise typer.Exit(code=1)
        
        # Validate n_peaks range
        if n_peaks is not None and (n_peaks < 1 or n_peaks > 10):
            console.print(f"[red]✗ --n-peaks must be between 1 and 10, got {n_peaks}[/red]")
            raise typer.Exit(code=1)
        
        # Parse optional range arguments
        parsed_fit_range: Optional[Tuple[float, float]] = None
        if fit_range is not None:
            parsed_fit_range = _parse_range(fit_range)
        
        parsed_xlim: Optional[Tuple[float, float]] = None
        if xlim is not None:
            parsed_xlim = _parse_range(xlim)
        
        parsed_ylim: Optional[Tuple[float, float]] = None
        if ylim is not None:
            parsed_ylim = _parse_range(ylim)
        
        # Build request based on mode
        if mode == "point":
            request = SpectralPlotRequest(
                sol=sol,
                target=target,
                scan=scan,
                mode="point",
                point=point,
                level=level,
                # Processing flags (only used when level=None, i.e. Loupe processing)
                background=background,  # type: ignore
                bgscale=parsed_bgscale,
                baseline=baseline,
                fit=fit,
                fit_range=parsed_fit_range,
                single_peak_center=single_peak,
                n_peaks=n_peaks,
                min_snr=min_snr,
                fwhm_min=fwhm_min,
                fwhm_max=fwhm_max,
                domain=parsed_domain,  # type: ignore
                xlim=parsed_xlim,
                ylim=parsed_ylim,
                export=export,  # type: ignore
                no_metadata=no_metadata,
            )
        elif mode == "subset":
            request = SpectralPlotRequest(
                sol=sol,
                target=target,
                scan=scan,
                mode="subset",
                points=parsed_points,
                avg_method=avg,  # type: ignore
                trim_pct=trim_pct,
                background=background,  # type: ignore
                bgscale=parsed_bgscale,
                baseline=baseline,
                fit=fit,
                fit_range=parsed_fit_range,
                single_peak_center=single_peak,
                n_peaks=n_peaks,
                min_snr=min_snr,
                fwhm_min=fwhm_min,
                fwhm_max=fwhm_max,
                domain=parsed_domain,  # type: ignore
                xlim=parsed_xlim,
                ylim=parsed_ylim,
                export=export,  # type: ignore
                no_metadata=no_metadata,
            )
        else:
            request = SpectralPlotRequest(
                sol=sol,
                target=target,
                scan=scan,
                mode="averaged",
                avg_method=avg,  # type: ignore
                trim_pct=trim_pct,
                background=background,  # type: ignore
                bgscale=parsed_bgscale,
                baseline=baseline,
                fit=fit,
                fit_range=parsed_fit_range,
                single_peak_center=single_peak,
                n_peaks=n_peaks,
                min_snr=min_snr,
                fwhm_min=fwhm_min,
                fwhm_max=fwhm_max,
                domain=parsed_domain,  # type: ignore
                xlim=parsed_xlim,
                ylim=parsed_ylim,
                export=export,  # type: ignore
                no_metadata=no_metadata,
            )
        
        # Process
        # Create RuntimeContext with any path overrides
        context = RuntimeContext.bootstrap(
            data_dir=data_dir,
            results_dir=results_dir,
        )
        service = SpectralService(console=console, context=context)
        result = service.process(request)
        
        if json_mode:
            import json as json_mod
            output = CLIResult(
                pipeline_version=_pipeline_version,
                command="plot",
                result={
                    "summary": result.summary,
                    "artifacts": [str(a) for a in (result.artifacts or [])],
                    "warnings": result.warnings or [],
                },
                metadata=result.metadata or {},
            )
            print(json_mod.dumps(output.model_dump(), default=str))
        else:
            # Print summary
            console.print(f"\n[green]✓ {result.summary}[/green]")

            # Print artifacts
            if result.artifacts:
                console.print("\nGenerated files:")
                for artifact in result.artifacts:
                    console.print(f"  • {artifact}")

            # Print warnings if any
            if result.warnings:
                console.print("\n[yellow]Warnings:[/yellow]")
                for warning in result.warnings:
                    console.print(f"  - {warning}")

        sys.exit(0)

    except SherlocServiceError as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=e.message,
                exit_code=e.exit_code,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]✗ Plot failed: {e.message}[/red]")
        sys.exit(e.exit_code)
    except typer.Exit:
        raise  # Re-raise typer exits
    except Exception as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]✗ Plot failed: {e}[/red]")
        sys.exit(1)


@app.command("ingest")
def ingest_cmd(
    ctx: typer.Context,
    path: Path = typer.Argument(..., help="Path to ingest (sol dir, workspace, or loupe root)"),
    database: Optional[Path] = typer.Option(
        None, "--database", "-d",
        help="Database path (defaults to ./phase.db)"
    ),
    force: bool = typer.Option(
        False, "--force", "-f",
        help="Re-ingest even if data already exists"
    ),
    no_spectra: bool = typer.Option(
        False, "--no-spectra",
        help="Skip spectra data (faster ingestion for metadata-only)"
    ),
    limit: Optional[int] = typer.Option(
        None, "--limit", "-n",
        help="Maximum number of sols to process (for testing)"
    ),
    stats: bool = typer.Option(
        False, "--stats",
        help="Show database statistics after ingestion"
    ),
):
    """Ingest Loupe data into the PHASE SQLite database.

    Supports three ingestion modes based on the path provided:

    DIRECTORY MODE (Loupe root):
        Ingest all sol directories in a Loupe data root.
        Path should contain sol_XXXX directories.

        Example:
            sherloc ingest ./data/loupe

    SOL MODE:
        Ingest a single sol directory.
        Path should be a sol_XXXX directory.

        Example:
            sherloc ingest ./data/loupe/sol_0921

    WORKSPACE MODE:
        Ingest a single Loupe workspace.
        Path should be a *_Loupe_working directory.

        Example:
            sherloc ingest ./data/loupe/sol_0921/detail_1/SrlcSpec..._Loupe_working

    IDEMPOTENCY:
        Ingestion is idempotent by default. Re-ingesting the same data is a no-op.
        Use --force to re-ingest and overwrite existing data.

    DATABASE:
        Data is stored in SQLite at ./phase.db by default.
        Use --database to specify a different location.
    """
    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)

    try:
        path = Path(path).absolute()

        if not path.exists():
            console.print(f"[red]Path not found: {path}[/red]")
            raise typer.Exit(code=1)

        # Create service
        service = IngestionService(
            console=console,
            database_path=database,
            include_spectra=not no_spectra,
            create_missing=False,
        )

        # Determine mode based on path
        if (path / "loupe.csv").exists():
            # Workspace mode
            result = service.ingest_workspace(path, force=force)
        elif path.name.startswith("sol_"):
            # Sol mode
            result = service.ingest_sol(path, force=force)
        elif any(path.glob("sol_*")):
            # Directory mode
            result = service.ingest_directory(path, force=force, limit=limit)
        else:
            console.print(f"[red]Cannot determine ingestion mode for path: {path}[/red]")
            console.print("  Path should be a Loupe directory, sol directory, or workspace.")
            raise typer.Exit(code=1)

        # Print result
        success = result.metadata.get("success", True)
        db_stats_data = service.get_database_stats() if stats else {}

        if json_mode:
            import json as json_mod
            output = CLIResult(
                pipeline_version=_pipeline_version,
                command="ingest",
                result={
                    "summary": result.summary,
                    "success": success,
                    "warnings": result.warnings or [],
                    "errors": (result.metadata or {}).get("errors", []),
                    "db_stats": db_stats_data,
                },
                metadata=result.metadata or {},
            )
            print(json_mod.dumps(output.model_dump(), default=str))
        else:
            if success:
                console.print(f"\n[green]{result.summary}[/green]")
            else:
                console.print(f"\n[yellow]{result.summary}[/yellow]")

            # Print warnings
            if result.warnings:
                console.print("\n[yellow]Warnings:[/yellow]")
                for warning in result.warnings:
                    console.print(f"  - {warning}")

            # Print errors from metadata
            if result.metadata and result.metadata.get("errors"):
                console.print("\n[red]Errors:[/red]")
                for error in result.metadata["errors"]:
                    console.print(f"  - {error}")

            # Show stats if requested
            if stats:
                console.print("\n[bold]Database Statistics:[/bold]")
                console.print(f"  Sols: {db_stats_data['sols']}")
                console.print(f"  Scans: {db_stats_data['scans']}")
                console.print(f"  Scan Points: {db_stats_data['scan_points']}")
                console.print(f"  Spectra: {db_stats_data['spectra']}")
                console.print(f"  Instrument States: {db_stats_data['instrument_states']}")
                console.print(f"  Context Images: {db_stats_data['context_images']}")

        sys.exit(0 if success else 1)

    except IngestionError as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type="IngestionError",
                message=e.message,
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Ingestion failed: {e.message}[/red]")
        sys.exit(1)
    except typer.Exit:
        raise
    except Exception as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Ingestion failed: {e}[/red]")
        sys.exit(1)


def _select_fittable_scans(session, sol_number: int):
    """Select the fittable science scans for a sol as (sol, target, scan_name).

    The mars_target ∪ cal_target candidate set, filtered through the
    single-source is_fittable() predicate (every mars_target scan plus the
    cal-target meteorite). Shared by process-new Step 3 so the production
    selection surface is directly testable.
    """
    from sherloc_pipeline.database.models import ScanORM
    from sherloc_pipeline.models.spectra import is_fittable

    candidates = (
        session.query(
            ScanORM.sol_number,
            ScanORM.target,
            ScanORM.scan_name,
            ScanORM.target_type,
        )
        .filter(ScanORM.sol_number == sol_number)
        .filter(ScanORM.target_type.in_(["mars_target", "cal_target"]))
        .order_by(ScanORM.scan_name)
        .all()
    )
    return [
        (sol_num, tgt, scn)
        for sol_num, tgt, scn, ttype in candidates
        if is_fittable(ttype, tgt, scn)
    ]


@app.command("process-new")
def process_new_cmd(
    ctx: typer.Context,
    path: Path = typer.Argument(..., help="Path to sol zip file or extracted sol directory"),
    database: Optional[Path] = typer.Option(
        None, "--database", "-d",
        help="Database path (defaults to ./phase.db)"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Show what would be processed without running"
    ),
    skip_ingest: bool = typer.Option(
        False, "--skip-ingest",
        help="Skip ingest step (already ingested, just run pipeline)"
    ),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", help="Data directory (defaults to config)"),
    results_dir: Optional[Path] = typer.Option(None, "--results-dir", help="Results directory (defaults to config)"),
    trim_pct: Optional[float] = typer.Option(
        None, "--trim-pct",
        help="Override trim %% per tail (e.g., 8 for 8%%). Default: config.yaml (2%%).",
    ),
    model_selection: Optional[str] = typer.Option(
        None, "--model-selection",
        help="Peak-count model selection: 'aicc' or 'ftest'. Default: config.yaml (aicc).",
    ),
    despike_method: Optional[DespikeMethod] = typer.Option(
        None, "--despike-method",
        help="Cosmic-ray despike method: 'ml' (certified ML detector), "
             "'modz' (legacy rolling-median), or 'none'. Default: config.yaml (ml).",
    ),
    allow_missing_background: bool = typer.Option(
        False, "--allow-missing-background",
        help="Run without background subtraction on averages when no background "
             "spectrum resolves; the run records that it was not applied. "
             "Default: config.yaml (false: a missing background is an error).",
    ),
):
    """Ingest and process a new sol: unzip -> ingest -> pipeline.

    Chains the steps needed to process a freshly downloaded sol:
    1. If path is a .zip, extract to the Loupe data directory
    2. Run ingestion (auto-sets target from .lpe filename)
    3. Run full-pipeline on each science (mars_target) scan

    Examples:
        sherloc process-new /path/to/data/loupe/sol_1771.zip
        sherloc process-new ./data/loupe/sol_1771
        sherloc process-new sol_1771.zip --dry-run
        sherloc process-new ./data/loupe/sol_1771 --skip-ingest
        sherloc process-new sol_1771.zip --trim-pct 8
        sherloc process-new ./data/loupe/sol_1771 --model-selection ftest
    """
    import zipfile
    from contextlib import redirect_stdout

    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)

    # Keep the command and its services on the same diagnostic stream.
    console = Console(stderr=json_mode)
    t0 = time.monotonic()

    def emit_result(sol, scans_processed=0, errors=None, **metadata):
        if json_mode:
            output = CLIResult(
                pipeline_version=_pipeline_version,
                command="process-new",
                result={
                    "sol": sol,
                    "scans_processed": scans_processed,
                    "elapsed_seconds": round(time.monotonic() - t0, 1),
                    "errors": errors or [],
                },
                metadata=metadata,
            )
            print(json.dumps(output.model_dump(), default=str))

    try:
        # The shared override helpers use the module console; route their
        # messages without changing other commands' or later invocations' IO.
        with redirect_stdout(sys.stderr if json_mode else sys.stdout):
            _apply_trim_pct_override(trim_pct)
            _apply_model_selection_override(model_selection)
            _apply_despike_method_override(despike_method)
            _apply_allow_missing_background(allow_missing_background)
        path = Path(path).absolute()

        if not path.exists():
            raise ValueError(f"Path not found: {path}")

        db_path = database or Path("./phase.db")

        # Resolve data root from config
        from sherloc_pipeline.services.runtime import RuntimeContext
        context = RuntimeContext.bootstrap(data_dir=data_dir, results_dir=results_dir)
        loupe_data_root = context.data_root

        # Step 1: Unzip if needed
        if path.suffix.lower() == ".zip":
            # Derive sol directory name from zip filename (e.g., sol_1771.zip -> sol_1771)
            sol_dir_name = path.stem
            sol_dir = loupe_data_root / sol_dir_name

            if sol_dir.exists():
                from sherloc_pipeline.services.loupe_archive import verify_existing_extraction
                verify_existing_extraction(path, sol_dir)
                console.print(f"[yellow]Directory already exists: {sol_dir}[/yellow]")
                console.print("  Archive contents match; using existing directory.")
            else:
                if dry_run:
                    console.print(f"[cyan]Would extract:[/cyan] {path} -> {loupe_data_root}/")
                else:
                    console.print(f"Extracting {path.name} to {loupe_data_root}/...")
                    with zipfile.ZipFile(path, "r") as zf:
                        zf.extractall(loupe_data_root)
                    if not sol_dir.exists():
                        # Check if zip extracted to a differently named directory
                        raise ValueError(f"Expected directory {sol_dir} not found after extraction")
                    console.print(f"  Extracted to {sol_dir}")
        else:
            sol_dir = path

        # For dry-run with a zip that hasn't been extracted, peek inside the zip
        if dry_run and not sol_dir.is_dir() and path.suffix.lower() == ".zip":
            import re as _re
            console.print(f"\n[cyan]Zip contents preview:[/cyan]")
            with zipfile.ZipFile(path, "r") as zf:
                # Find .lpe file for target name
                lpe_names = [n for n in zf.namelist() if n.endswith(".lpe")]
                if lpe_names:
                    lpe_stem = Path(lpe_names[0]).stem
                    m = _re.match(r"Sol_\d+_\s*(.*)", lpe_stem)
                    lpe_target = m.group(1).replace("_", " ").strip() if m else "(unknown)"
                    console.print(f"  Target from .lpe: {lpe_target}")
                # Find workspace directories
                ws_dirs = sorted(set(
                    n.split("/")[1] for n in zf.namelist()
                    if "/" in n and "Loupe_working" in n.split("/")[1]
                ))
                console.print(f"  Workspaces: {len(ws_dirs)}")
                for ws in ws_dirs:
                    console.print(f"    - {ws}")
            console.print(f"\n[yellow]DRY RUN — no changes made[/yellow]")
            from sherloc_pipeline.models.ingestion import extract_sol_from_path
            emit_result(extract_sol_from_path(sol_dir), dry_run=True)
            raise typer.Exit(code=0)

        if not sol_dir.is_dir():
            raise ValueError(f"Not a directory: {sol_dir}")

        # Extract sol number
        from sherloc_pipeline.models.ingestion import extract_sol_from_path
        sol_number = extract_sol_from_path(sol_dir)
        if sol_number is None:
            raise ValueError(f"Cannot extract sol number from: {sol_dir}")

        # The database must exist at the code's schema head before any mode
        # reads or writes it, --skip-ingest and --dry-run included (#135).
        from sherloc_pipeline.database.connection import open_database as _open_checked
        _open_checked(db_path).dispose()

        # Step 2: Ingest
        if skip_ingest:
            console.print(f"[yellow]Skipping ingest (--skip-ingest)[/yellow]")
        elif dry_run:
            from sherloc_pipeline.models.ingestion import discover_workspaces, extract_target_from_lpe
            workspaces = discover_workspaces(sol_dir)
            lpe_target = extract_target_from_lpe(sol_dir)
            console.print(f"\n[cyan]Would ingest:[/cyan] sol {sol_number}")
            console.print(f"  Target from .lpe: {lpe_target or '(none)'}")
            console.print(f"  Workspaces: {len(workspaces)}")
            for ws in workspaces:
                console.print(f"    - {ws.parent.name}/{ws.name}")
        else:
            console.print(f"\n[bold]Step 1: Ingesting sol {sol_number}...[/bold]")
            service = IngestionService(
                console=console,
                database_path=db_path,
                include_spectra=True,
                ingestion_mode="all_regions",
                create_missing=False,
            )
            result = service.ingest_sol(sol_dir, force=False)
            if not result.metadata.get("success", True):
                errors = result.metadata.get("errors", [])
                if json_mode:
                    err_out = CLIError(
                        pipeline_version=_pipeline_version,
                        error_type="IngestionError",
                        message=result.summary,
                        context={"sol": sol_number, "errors": errors},
                        exit_code=1,
                    )
                    print(json.dumps(err_out.model_dump(), default=str))
                else:
                    console.print(f"\n[red]Process-new failed: {result.summary}[/red]")
                    for error in errors:
                        console.print(f"  - {error}", markup=False)
                sys.exit(1)
            console.print(f"  [green]{result.summary}[/green]")

        # Step 3: Run pipeline on fittable science scans.
        # Fit-eligibility is decoupled from target_type (a provenance axis):
        # every mars_target scan plus the cal-target meteorite (SaU 008).
        # _select_fittable_scans is the single-source selector (widens the
        # query to the mars_target ∪ cal_target candidate set, then filters
        # through is_fittable).
        from sherloc_pipeline.database.connection import get_engine, get_session
        from sherloc_pipeline.database.models import ScanORM

        engine = get_engine(db_path)
        with get_session(engine) as session:
            scans = _select_fittable_scans(session, sol_number)

        if not scans:
            console.print(f"\n[yellow]No fittable science scans found for sol {sol_number}[/yellow]")
            # Show all scans for debugging
            with get_session(engine) as session:
                all_scans = (
                    session.query(ScanORM.scan_name, ScanORM.target, ScanORM.target_type)
                    .filter(ScanORM.sol_number == sol_number)
                    .all()
                )
            if all_scans:
                console.print("  All scans for this sol:")
                for scn, tgt, ttype in all_scans:
                    console.print(f"    {scn}: target={tgt}, type={ttype}")
            targetless = sum(not (target or "").strip() for _, target, _ in all_scans)
            status = (
                "empty-ingest" if not all_scans else
                "no-target-scans" if targetless else "no-science-scans"
            )
            emit_result(
                sol_number, processing_status=status,
                scans_available=len(all_scans), targetless_scans=targetless,
                dry_run=dry_run,
            )
            raise typer.Exit(code=0)

        if dry_run:
            console.print(f"\n[cyan]Would run pipeline on {len(scans)} science scan(s):[/cyan]")
            for sol_num, tgt, scn in scans:
                console.print(f"  - {scn} (target={tgt})")
            console.print(f"\n[yellow]DRY RUN — no changes made[/yellow]")
            emit_result(sol_number, dry_run=True, scans_selected=len(scans))
            raise typer.Exit(code=0)

        console.print(f"\n[bold]Step 2: Running pipeline on {len(scans)} science scan(s)...[/bold]")
        pipeline_service = PipelineService(console=console)
        total_errors: List[str] = []

        # The pipeline's persistence stages and the scan processing fields
        # write to SHERLOC_DB_PATH (else ./phase.db). An explicit --database
        # must reach them too, or they would write a different database
        # from the one ingested and selected above.
        previous_db = os.environ.get("SHERLOC_DB_PATH")
        if database is not None:
            os.environ["SHERLOC_DB_PATH"] = str(Path(database).resolve())
        try:
            for sol_num, tgt, scn in scans:
                console.print(f"\n  Processing {scn} (target={tgt})...")
                try:
                    result = pipeline_service.run_full_pipeline(
                        sol=f"{sol_num:04d}",
                        target=tgt or "",
                        scan=scn,
                        data_dir=data_dir,
                        results_dir=results_dir,
                    )
                    console.print(f"    [green]{result.summary}[/green]")
                except Exception as e:
                    total_errors.append(f"{scn}: {e}")
                    console.print(f"    [red]Failed: {e}[/red]")
        finally:
            if database is not None:
                if previous_db is None:
                    os.environ.pop("SHERLOC_DB_PATH", None)
                else:
                    os.environ["SHERLOC_DB_PATH"] = previous_db

        # Summary
        elapsed = time.monotonic() - t0
        if json_mode:
            emit_result(sol_number, len(scans), total_errors)
        else:
            console.print(f"\n[bold]Done:[/bold] sol {sol_number}, {len(scans)} scan(s) processed in {elapsed:.1f}s")
            if total_errors:
                console.print(f"\n[red]{len(total_errors)} error(s):[/red]")
                for err in total_errors:
                    console.print(f"  - {err}")
        sys.exit(1 if total_errors else 0)

    except IngestionError as e:
        if json_mode:
            import json as json_mod
            err_out = CLIError(
                pipeline_version=_pipeline_version,
                error_type="IngestionError",
                message=e.message,
                exit_code=1,
            )
            print(json_mod.dumps(err_out.model_dump(), default=str))
        else:
            console.print(f"\n[red]Process-new failed: {e.message}[/red]")
        sys.exit(1)
    except typer.Exit as e:
        # Option helpers reject invalid overrides before any work starts.
        if json_mode and e.exit_code != 0:
            error = CLIError(
                pipeline_version=_pipeline_version,
                error_type="ValueError",
                message="Invalid process-new option",
                exit_code=e.exit_code,
            )
            print(json.dumps(error.model_dump(), default=str))
        raise
    except Exception as e:
        if json_mode:
            import json as json_mod
            err_out = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err_out.model_dump(), default=str))
        else:
            console.print(f"\n[red]Process-new failed: {e}[/red]")
        sys.exit(1)


@app.command("db-stats")
def db_stats_cmd(
    ctx: typer.Context,
    database: Optional[Path] = typer.Option(
        None, "--database", "-d",
        help="Database path (defaults to ./phase.db)"
    ),
):
    """Show PHASE database statistics.

    Displays counts for all tables in the database.

    Example:
        sherloc db-stats
        sherloc db-stats --database /path/to/custom.db
    """
    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)

    try:
        service = IngestionService(
            console=console,
            database_path=database,
            include_spectra=False,
            read_only=True,
        )

        db_stats = service.get_database_stats()
        sols = service.list_sols()

        if json_mode:
            import json as json_mod
            output = CLIResult(
                pipeline_version=_pipeline_version,
                command="db-stats",
                result={
                    "database": str(service.database_path),
                    "stats": db_stats,
                    "sols": sols,
                },
            )
            print(json_mod.dumps(output.model_dump(), default=str))
        else:
            console.print("[bold]PHASE Database Statistics[/bold]")
            console.print(f"  Database: {service.database_path}")
            console.print()
            console.print(f"  Sols: {db_stats['sols']}")
            console.print(f"  Scans: {db_stats['scans']}")
            console.print(f"  Scan Points: {db_stats['scan_points']}")
            console.print(f"  Spectra: {db_stats['spectra']}")
            console.print(f"  Instrument States: {db_stats['instrument_states']}")
            console.print(f"  CCD Configurations: {db_stats['ccd_configurations']}")
            console.print(f"  Scanner Calibrations: {db_stats['scanner_calibrations']}")
            console.print(f"  Context Images: {db_stats['context_images']}")
            console.print(f"  Regions of Interest: {db_stats['regions_of_interest']}")

            if sols:
                console.print()
                if len(sols) <= 20:
                    console.print(f"  Ingested sols: {', '.join(str(s) for s in sols)}")
                else:
                    console.print(f"  Ingested sols: {sols[0]}...{sols[-1]} ({len(sols)} total)")

        sys.exit(0)

    except Exception as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Failed to get stats: {e}[/red]")
        sys.exit(1)


def _list_local_sols(cache_dir: Path) -> List[int]:
    """List sol numbers from sol_NNNN directories in a PDS cache directory."""
    sols: List[int] = []
    if not cache_dir.exists():
        return sols
    for entry in cache_dir.iterdir():
        if entry.is_dir():
            match = re.match(r"sol_(\d+)$", entry.name)
            if match:
                sols.append(int(match.group(1)))
    return sorted(sols)


def _write_json_report(report: dict, dest: str, console: Console) -> None:
    """Write a JSON ingestion report to file or stdout.

    Args:
        report: Report dict to serialize.
        dest: File path or '-' for stdout.
        console: Rich console for status messages.
    """
    report_str = json.dumps(report, indent=2, default=str)
    if dest == "-":
        console.print(report_str, highlight=False)
    else:
        out_path = Path(dest)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report_str + "\n")
        console.print(f"\n[bold]Report written to:[/bold] {out_path}")


@app.command("pds-ingest")
def pds_ingest_cmd(
    ctx: typer.Context,
    public_release_index: Optional[Path] = typer.Option(
        None, "--public-release-index", help="Trusted local public-release index JSON",
    ),
    sol: Optional[int] = typer.Option(
        None, "--sol",
        help="Single sol number to ingest"
    ),
    sol_range: Optional[Tuple[int, int]] = typer.Option(
        None, "--sol-range",
        help="Sol range START END (inclusive)"
    ),
    auto: bool = typer.Option(
        False, "--auto",
        help="Ingest all locally cached sols"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Parse and validate without writing to database"
    ),
    force: bool = typer.Option(
        False, "--force", "-f",
        help="Re-ingest even if data already exists"
    ),
    pds_dir: Optional[Path] = typer.Option(
        None, "--pds-dir",
        help="PDS cache directory (default: config pds.cache_dir, ./pds)"
    ),
    pds_database: Optional[Path] = typer.Option(
        None, "--pds-database", "-d",
        help="PDS database path (default: ./phase_pds.db)"
    ),
    loupe_database: Optional[Path] = typer.Option(
        None, "--loupe-database",
        help="Loupe DB for target name cross-reference (default: ./phase.db)"
    ),
    check_updates: bool = typer.Option(
        False, "--check-updates",
        help="Check for version updates without ingesting"
    ),
    report_json: Optional[str] = typer.Option(
        None, "--report-json",
        help="Write JSON ingestion report to file (use '-' for stdout)"
    ),
    stats: bool = typer.Option(
        False, "--stats",
        help="Show database statistics after ingestion"
    ),
):
    """Ingest PDS4 SHERLOC data into phase_pds.db.

    Modes (mutually exclusive, exactly one required):

        --sol N            Ingest a single sol
        --sol-range S E    Ingest all cached sols in range [S, E]
        --auto             Ingest all locally cached sols

    Data is stored in phase_pds.db, separate from Loupe's phase.db.
    Target names are resolved via SCLK cross-reference to Loupe DB.
    Ingestion is idempotent; use --force to re-ingest.
    Version updates are auto-detected and re-ingested (numeric tuple
    comparison per spec s6). Use --check-updates for read-only check.

    Examples:
        sherloc pds-ingest --sol 921
        sherloc pds-ingest --sol-range 100 1000
        sherloc pds-ingest --auto --force --stats
        sherloc pds-ingest --sol 921 --dry-run
        sherloc pds-ingest --sol 921 --check-updates
    """
    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)

    try:
        # --- Validate mode selection ---
        modes = sum([sol is not None, sol_range is not None, auto])
        if modes == 0:
            console.print("[red]Specify one of --sol, --sol-range, or --auto[/red]")
            raise typer.Exit(code=1)
        if modes > 1:
            console.print("[red]--sol, --sol-range, and --auto are mutually exclusive[/red]")
            raise typer.Exit(code=1)

        # --- Resolve PDS cache directory ---
        cache_dir = Path(pds_dir) if pds_dir else Path(get_config().pds.cache_dir)
        if not cache_dir.exists():
            console.print(f"[red]PDS cache directory not found: {cache_dir}[/red]")
            raise typer.Exit(code=1)

        # --- Build list of sol numbers ---
        if sol is not None:
            sol_numbers = [sol]
        elif sol_range is not None:
            start, end = sol_range
            if start > end:
                console.print(f"[red]Invalid range: start ({start}) > end ({end})[/red]")
                raise typer.Exit(code=1)
            all_local = _list_local_sols(cache_dir)
            sol_numbers = [s for s in all_local if start <= s <= end]
            if not sol_numbers:
                console.print(
                    f"[yellow]No locally cached sols in range {start}-{end}[/yellow]"
                )
                raise typer.Exit(code=0)
        else:  # auto
            sol_numbers = _list_local_sols(cache_dir)
            if not sol_numbers:
                console.print("[yellow]No locally cached sols found[/yellow]")
                raise typer.Exit(code=0)

        t0 = time.monotonic()

        console.print(
            f"[bold]PDS Ingestion[/bold] — {len(sol_numbers)} sol(s) to process"
        )
        if dry_run:
            console.print("[yellow]DRY RUN — no database writes[/yellow]")
        if force:
            console.print("[yellow]FORCE — re-ingesting existing data[/yellow]")
        console.print()

        # --- Dry-run mode: parse and report only ---
        if dry_run:
            from sherloc_pipeline.services.pds_ingestion import (
                PDSObservationGrouper,
                PDSLabelParser,
            )

            grouper = PDSObservationGrouper()
            label_parser = PDSLabelParser()

            table = Table(title="Dry Run Summary")
            table.add_column("Sol", style="cyan", justify="right")
            table.add_column("Observations", justify="right")
            table.add_column("Types", style="green")
            table.add_column("Products", justify="right")
            table.add_column("Status")

            total_obs = 0
            for s in sol_numbers:
                sol_dir = cache_dir / f"sol_{s:04d}" / "data_processed"
                if not sol_dir.exists():
                    table.add_row(
                        str(s), "-", "-", "-", "[red]directory missing[/red]"
                    )
                    continue
                try:
                    groups = grouper.group_sol_directory(
                        sol_dir, label_parser=label_parser
                    )
                    types = ", ".join(
                        sorted(set(g.scan_type or "unknown" for g in groups))
                    )
                    n_products = sum(len(g.products) for g in groups)
                    total_obs += len(groups)
                    table.add_row(
                        str(s), str(len(groups)), types,
                        str(n_products), "[green]ready[/green]"
                    )
                except Exception as e:
                    table.add_row(str(s), "-", "-", "-", f"[red]{e}[/red]")

            console.print(table)
            console.print(
                f"\n[bold]Total:[/bold] {total_obs} observations "
                f"across {len(sol_numbers)} sols"
            )

            if report_json is not None:
                elapsed = time.monotonic() - t0
                report = {
                    "command": "pds-ingest",
                    "dry_run": True,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "sols_processed": len(sol_numbers),
                    "observations_discovered": total_obs,
                    "observations_ingested": 0,
                    "observations_skipped": 0,
                    "observations_failed": 0,
                    "spectra_created": 0,
                    "context_images_created": 0,
                    "errors": [],
                    "warnings": [],
                    "version_updates": [],
                    "elapsed_time_seconds": round(elapsed, 3),
                }
                _write_json_report(report, report_json, console)

            sys.exit(0)

        # --- Check-updates mode: read-only version check ---
        if check_updates:
            service = PDSIngestionService(
                pds_db_path=pds_database,
                loupe_db_path=None,  # No Loupe needed for version check
                create_missing=False,
            )

            table = Table(title="Version Update Check")
            table.add_column("Sol", style="cyan", justify="right")
            table.add_column("Observation", style="white")
            table.add_column("Status", style="green")
            table.add_column("Version", justify="center")

            total_new = 0
            total_updated = 0
            total_current = 0

            for s in sol_numbers:
                sol_dir = cache_dir / f"sol_{s:04d}" / "data_processed"
                if not sol_dir.exists():
                    table.add_row(
                        str(s), "-", "[red]directory missing[/red]", "-"
                    )
                    continue

                try:
                    report = service.check_for_updates(sol_dir)

                    for obs in report["new"]:
                        table.add_row(
                            str(s), obs["observation_key"],
                            "[blue]new[/blue]",
                            obs["version"],
                        )
                        total_new += 1

                    for obs in report["updated"]:
                        table.add_row(
                            str(s), obs["observation_key"],
                            "[yellow]update available[/yellow]",
                            f"{obs['old_version']} → {obs['new_version']}",
                        )
                        total_updated += 1

                    for obs in report["current"]:
                        table.add_row(
                            str(s), obs["observation_key"],
                            "[green]current[/green]",
                            obs["version"],
                        )
                        total_current += 1

                    for err in report["errors"]:
                        table.add_row(str(s), "-", f"[red]{err}[/red]", "-")
                except Exception as e:
                    table.add_row(str(s), "-", f"[red]{e}[/red]", "-")

            console.print(table)
            console.print(
                f"\n[bold]Summary:[/bold] "
                f"{total_new} new, "
                f"{total_updated} updates available, "
                f"{total_current} current"
            )

            if total_updated > 0:
                console.print(
                    "\n[yellow]Run without --check-updates to apply "
                    "version updates automatically.[/yellow]"
                )

            sys.exit(0)

        # --- Normal ingestion ---
        if loupe_database is None:
            default_loupe = Path("./phase.db")
            if default_loupe.exists():
                loupe_database = default_loupe

        service = PDSIngestionService(
            pds_db_path=pds_database,
            loupe_db_path=loupe_database,
            public_release_index=public_release_index,
            create_missing=False,
        )

        total_obs_ingested = 0
        total_obs_skipped = 0
        total_obs_no_spectral = 0
        total_obs_updated = 0
        total_points = 0
        total_spectra = 0
        total_context = 0
        total_sols = 0
        all_errors: List[str] = []
        all_warnings: List[str] = []
        all_version_updates: List[dict] = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                "Ingesting sols...", total=len(sol_numbers)
            )

            for s in sol_numbers:
                sol_dir = cache_dir / f"sol_{s:04d}" / "data_processed"
                progress.update(task, description=f"Sol {s}...")

                if not sol_dir.exists():
                    all_errors.append(
                        f"Sol {s}: directory not found ({sol_dir})"
                    )
                    progress.advance(task)
                    continue

                try:
                    result = service.ingest_sol(sol_dir, force=force)
                    meta = result.metadata or {}
                    total_obs_ingested += meta.get(
                        "observations_ingested", 0
                    )
                    total_obs_skipped += meta.get(
                        "observations_skipped", 0
                    )
                    total_obs_no_spectral += meta.get(
                        "observations_no_spectral", 0
                    )
                    total_points += meta.get("points_ingested", 0)
                    total_spectra += meta.get("spectra_ingested", 0)
                    total_context += meta.get(
                        "context_images_ingested", 0
                    )
                    total_obs_updated += meta.get(
                        "observations_updated", 0
                    )
                    total_sols += 1
                    if meta.get("version_updates"):
                        all_version_updates.extend(meta["version_updates"])
                    if meta.get("errors"):
                        all_errors.extend(meta["errors"])
                    if result.warnings:
                        all_warnings.extend(result.warnings)
                except PDSIngestionError as e:
                    all_errors.append(f"Sol {s}: {e.message}")
                except Exception as e:
                    all_errors.append(f"Sol {s}: {e}")

                progress.advance(task)

        # --- Print summary ---
        console.print()
        has_errors = bool(all_errors)

        summary = (
            f"Processed {total_sols} sol(s): "
            f"{total_obs_ingested} ingested, "
            f"{total_obs_skipped} skipped, "
            f"{total_points} points, "
            f"{total_spectra} spectra, "
            f"{total_context} context images"
        )
        if total_obs_no_spectral:
            summary += f", {total_obs_no_spectral} without spectral data"
        if total_obs_updated:
            summary += f", {total_obs_updated} version-updated"

        if has_errors:
            console.print(f"[yellow]{summary}[/yellow]")
        else:
            console.print(f"[green]{summary}[/green]")

        if all_version_updates:
            console.print("\n[bold]Version Updates:[/bold]")
            for vu in all_version_updates:
                console.print(
                    f"  {vu['observation_key']}: "
                    f"{vu['old_version']} → {vu['new_version']}"
                )

        if all_warnings:
            console.print("\n[yellow]Warnings:[/yellow]")
            for w in all_warnings:
                console.print(f"  - {w}")

        if all_errors:
            console.print("\n[red]Errors:[/red]")
            for e in all_errors:
                console.print(f"  - {e}")

        # --- Stats ---
        if stats:
            db_stats = service.get_database_stats()
            console.print("\n[bold]PDS Database Statistics:[/bold]")
            console.print(f"  Database: {service.pds_db_path}")
            console.print(f"  Sols: {db_stats['sols']}")
            console.print(f"  Scans: {db_stats['scans']}")
            console.print(f"  Scan Points: {db_stats['scan_points']}")
            console.print(f"  Spectra: {db_stats['spectra']}")
            console.print(f"  Context Images: {db_stats['context_images']}")

        # --- JSON report ---
        if report_json is not None:
            elapsed = time.monotonic() - t0
            report = {
                "command": "pds-ingest",
                "dry_run": False,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "sols_processed": total_sols,
                "observations_ingested": total_obs_ingested,
                "observations_skipped": total_obs_skipped,
                "observations_no_spectral": total_obs_no_spectral,
                "observations_failed": len(all_errors),
                "spectra_created": total_spectra,
                "points_created": total_points,
                "context_images_created": total_context,
                "version_updates": all_version_updates,
                "errors": all_errors,
                "warnings": all_warnings,
                "elapsed_time_seconds": round(elapsed, 3),
            }
            if force:
                report["force"] = True
            _write_json_report(report, report_json, console)

        if json_mode:
            import json as json_mod
            elapsed = time.monotonic() - t0
            output = CLIResult(
                pipeline_version=_pipeline_version,
                command="pds-ingest",
                result={
                    "sols_processed": total_sols,
                    "observations_ingested": total_obs_ingested,
                    "observations_skipped": total_obs_skipped,
                    "observations_no_spectral": total_obs_no_spectral,
                    "errors": all_errors,
                    "warnings": all_warnings,
                    "elapsed_seconds": round(elapsed, 3),
                },
            )
            print(json_mod.dumps(output.model_dump(), default=str))

        sys.exit(1 if has_errors else 0)

    except PDSIngestionError as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type="PDSIngestionError",
                message=e.message,
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]PDS ingestion failed: {e.message}[/red]")
        sys.exit(1)
    except typer.Exit:
        raise
    except Exception as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]PDS ingestion failed: {e}[/red]")
        sys.exit(1)


@app.command("backfill-public-release")
def backfill_public_release_cmd(
    database: Path = typer.Option(..., "--database", exists=True, dir_okay=False),
    release_index: Path = typer.Option(..., "--release-index", exists=True, dir_okay=False),
    dry_run: bool = typer.Option(False, "--dry-run"),
):
    """Apply a trusted local release index to an existing local PDS database."""
    from sherloc_pipeline.database.connection import get_engine, get_session
    from sherloc_pipeline.services.public_release import PublicReleaseIndex, backfill_public_release

    index = PublicReleaseIndex(release_index)
    engine = get_engine(database)
    try:
        with get_session(engine) as session:
            issues: list[str] = []
            count = backfill_public_release(session, index, issues=issues)
            if dry_run:
                session.rollback()
        for issue in issues:
            console.print(issue)
        console.print(f"{'Would update' if dry_run else 'Updated'} {count} PDS scans")
    finally:
        engine.dispose()


@app.command("pixl-ingest")
def pixl_ingest_cmd(
    ctx: typer.Context,
    source: Path = typer.Argument(
        ...,
        help="Path to directory containing Pixlise export zip files (e.g., /path/to/pixl-exports)",
    ),
    database: Optional[Path] = typer.Option(
        None, "--database", "-d",
        help="Database path (defaults to /data/pixl/pixlise.db)"
    ),
    force: bool = typer.Option(
        False, "--force", "-f",
        help="Re-ingest even if data already exists"
    ),
    limit: Optional[int] = typer.Option(
        None, "--limit", "-n",
        help="Maximum number of zip files to process (for testing)"
    ),
    stats: bool = typer.Option(
        False, "--stats",
        help="Show database statistics after ingestion"
    ),
):
    """Ingest PIXL Pixlise data into SQLite database.

    Parses Pixlise Data Export zip files and stores the data in
    /data/pixl/pixlise.db (or specified database path).

    DATA SOURCE:
        The source directory should contain Pixlise export zip files
        named "Pixlise Data Export YYYY-MM-DD (N).zip".

        Example location: /path/to/pixl-exports

    WHAT'S INGESTED:
        - Target metadata (name, RTT, PIQUANT version)
        - AutoQuant-PDS quantification (16 oxides with errors and intensities)
        - Beam location coordinates (per-image pixel locations)
        - Context images (PCW, DTU_MSA, SIF, CSC_ACI)

    IDEMPOTENCY:
        Ingestion is idempotent by default (based on RTT uniqueness).
        Re-ingesting the same data is a no-op. Use --force to re-ingest.

    Examples:
        # Ingest all exports from a directory
        sherloc pixl-ingest /path/to/pixl-exports

        # Ingest with custom database
        sherloc pixl-ingest /path/to/pixl-exports --database ./pixl_test.db

        # Ingest first 5 for testing
        sherloc pixl-ingest /path/to/pixl-exports --limit 5 --stats

        # Force re-ingest and show stats
        sherloc pixl-ingest /path/to/pixl-exports --force --stats
    """
    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)

    try:
        source = Path(source).absolute()

        if not source.exists():
            console.print(f"[red]Source directory not found: {source}[/red]")
            raise typer.Exit(code=1)

        # Create service
        service = PixliseIngestionService(
            console=console,
            database_path=database,
        )

        # Run ingestion
        result = service.ingest_directory(source, force=force, limit=limit)

        # Print result
        success = result.metadata.get("success", True)
        if success:
            console.print(f"\n[green]{result.summary}[/green]")
        else:
            console.print(f"\n[yellow]{result.summary}[/yellow]")

        # Print warnings
        if result.warnings:
            console.print("\n[yellow]Warnings:[/yellow]")
            for warning in result.warnings:
                console.print(f"  - {warning}")

        # Print errors from metadata
        if result.metadata and result.metadata.get("errors"):
            console.print("\n[red]Errors:[/red]")
            for error in result.metadata["errors"]:
                console.print(f"  - {error}")

        # Show stats if requested
        if stats:
            db_stats = service.get_database_stats()
            console.print("\n[bold]Database Statistics:[/bold]")
            console.print(f"  Database: {service.database_path}")
            console.print(f"  Targets: {db_stats['targets']}")
            console.print(f"  Quant Points: {db_stats['quant_points']:,}")
            console.print(f"  Images: {db_stats['images']}")
            console.print(f"  Beam Locations: {db_stats['beam_locations']:,}")

            # List targets if not too many
            targets = service.list_targets()
            if targets and len(targets) <= 20:
                console.print("\n[bold]Targets:[/bold]")
                for t in targets:
                    console.print(
                        f"  {t['name']}: {t['n_points']:,} points "
                        f"(RTT={t['rtt']})"
                    )
            elif targets:
                console.print(f"\n  {len(targets)} targets total")

        if json_mode:
            import json as json_mod
            output = CLIResult(
                pipeline_version=_pipeline_version,
                command="pixl-ingest",
                result={
                    "summary": result.summary,
                    "success": success,
                    "warnings": result.warnings or [],
                    "errors": (result.metadata or {}).get("errors", []),
                },
                metadata=result.metadata or {},
            )
            print(json_mod.dumps(output.model_dump(), default=str))

        sys.exit(0 if success else 1)

    except PixliseIngestionError as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type="PixliseIngestionError",
                message=e.message,
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Pixlise ingestion failed: {e.message}[/red]")
        sys.exit(1)
    except typer.Exit:
        raise
    except Exception as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Pixlise ingestion failed: {e}[/red]")
        sys.exit(1)


def _iter_all_scans(
    database_path: Path,
    console: Console,
    target_type: Optional[str] = None,
    exclude_type: Optional[str] = None,
    science_only: bool = False,
    with_ids: bool = False,
    skip_sub_scans: bool = False,
):
    """Yield (sol_number, target, scan_name) for all scans in the database.

    Args:
        database_path: Path to SQLite database.
        console: Rich console for output.
        target_type: Optional filter — one of 'mars_target', 'cal_target', 'engineering'.
            If None, returns all scans (backward compatible).
        exclude_type: Optional exclusion — e.g. 'engineering' to skip engineering scans.
        science_only: If True, return mars_target scans + cal meteorite (SAU-008) scans.
            Overrides target_type and exclude_type.
        with_ids: If True, append each scan's row id, so a caller can reach a
            scan stored without a target (#175). Its target is then "".
        skip_sub_scans: If True, leave out every sub-scan whose parent scan
            is stored; primary and composite scans are kept. A sub-scan with
            no parent_scan_id, or one that names no stored scan, is kept
            (see ``_sub_scans_without_parent``). Combined with the other
            filters.
    """
    from sherloc_pipeline.database.connection import get_engine, get_session
    from sherloc_pipeline.database.models import ScanORM
    from sqlalchemy import and_, or_

    engine = get_engine(database_path)
    with get_session(engine) as session:
        query = (
            session.query(
                ScanORM.sol_number, ScanORM.target, ScanORM.scan_name, ScanORM.id
            )
            .order_by(ScanORM.sol_number, ScanORM.target, ScanORM.scan_name)
        )
        if science_only:
            # SQL-level equivalent of models.spectra.is_fittable() — mars_target
            # ∪ (cal_target ∧ meteorite). The cal_target guard is load-bearing:
            # it drops engineering scans (e.g. power_on) on a dedicated
            # meteorite sol whose sol-wide target is "ext cal meteorite" (which
            # would otherwise match `target contains meteorite`). ilike() makes
            # the case-insensitivity match is_fittable()'s .lower(). Keep in sync
            # with that single-source predicate.
            query = query.filter(or_(
                ScanORM.target_type == "mars_target",
                and_(
                    ScanORM.target_type == "cal_target",
                    or_(
                        ScanORM.scan_name.ilike("%meteorite%"),
                        ScanORM.target.ilike("%meteorite%"),
                    ),
                ),
            ))
        else:
            if target_type is not None:
                query = query.filter(ScanORM.target_type == target_type)
            if exclude_type is not None:
                query = query.filter(ScanORM.target_type != exclude_type)
        scans = query.all()
        if skip_sub_scans:
            sub_scans = _sub_scans_without_parent(session, every=True)
            scans = [row for row in scans if sub_scans.get(row[3], True)]
    # Normalize target names: DB stores spaces, filesystem/CLI uses underscores
    rows = [(sol, (tgt or "").replace(" ", "_"), scn, sid) for sol, tgt, scn, sid in scans]
    return rows if with_ids else [row[:3] for row in rows]


def _sub_scans_without_parent(session, every: bool = False):
    """Sub-scans whose parent scan is not stored.

    A sub-scan's parent is not stored when its parent_scan_id is NULL or
    names no row of ``scans``. Returns the set of those sub-scan ids, or with
    ``every`` a dict of every sub-scan id to whether its parent is missing.
    """
    from sherloc_pipeline.database.models import ScanORM

    stored = {sid for (sid,) in session.query(ScanORM.id)}
    missing = {
        sid: parent is None or parent not in stored
        for sid, parent in session.query(ScanORM.id, ScanORM.parent_scan_id)
        .filter(ScanORM.scan_class == "sub_scan")
    }
    return missing if every else {sid for sid, gone in missing.items() if gone}


def _refuse_shared_outputs(scans, all_scans=None):
    """Split bulk rows into (runnable, errors) by output identity (#175).

    Result artifacts live under ``<target>/<sol>_<scan>``, so two rows with the
    same sol, normalized target and scan name (e.g. two scans stored without a
    target) would overwrite each other's outputs, and persisting would read one
    artifact set for both. Every row in such a group is refused, not processed.
    Pass ``all_scans`` (every row in the database) when ``scans`` is filtered,
    so a row excluded by a filter still counts against the rows it shares with.
    """
    from collections import Counter

    counts = Counter(
        (sol, tgt, scn) for sol, tgt, scn, _ in (scans if all_scans is None else all_scans)
    )
    runnable, errors = [], []
    for sol_num, tgt, scn, scan_row_id in scans:
        n = counts[(sol_num, tgt, scn)]
        if n > 1:
            errors.append(
                f"Sol {sol_num} {tgt} {scn}: refused, {n} scans share this "
                f"output location (scan id {scan_row_id})"
            )
        else:
            runnable.append((sol_num, tgt, scn, scan_row_id))
    return runnable, errors


def _resolve_single_scan(
    database_path: Path, sol: str, target: Optional[str], scan: str,
) -> Tuple[str, Optional[str]]:
    """(target, scan id) for single-scan mode (#175).

    With ``--target`` the services look the scan up by name, as before.
    Without it, (sol, scan) must name exactly one scan; that scan's id is
    returned so a scan stored without a target is reachable.
    """
    if target:
        return target, None
    from sherloc_pipeline.database.connection import get_engine, get_session
    from sherloc_pipeline.database.models import ScanORM

    engine = get_engine(database_path)
    with get_session(engine) as session:
        rows = session.query(ScanORM.id, ScanORM.target).filter(
            ScanORM.sol_number == int(sol), ScanORM.scan_name == scan,
        ).all()
    if not rows:
        console.print(f"[red]No scan found for sol {sol}, scan {scan}[/red]")
        raise typer.Exit(code=1)
    if len(rows) > 1:
        console.print(
            f"[red]{len(rows)} scans match sol {sol}, scan {scan}; pass --target[/red]"
        )
        raise typer.Exit(code=1)
    scan_id, tgt = rows[0]
    return (tgt or "").replace(" ", "_"), scan_id


@app.command("fit-fluor")
def fit_fluor_cmd(
    ctx: typer.Context,
    sol: Optional[str] = typer.Option(None, "--sol", help="Sol number (e.g., 0293)"),
    target: Optional[str] = typer.Option(None, "--target", help="Target name (e.g., Quartier)"),
    scan: Optional[str] = typer.Option(None, "--scan", help="Scan identifier (e.g., HDR_1)"),
    all_scans: bool = typer.Option(False, "--all", help="Fit fluorescence for all scans in the database"),
    no_plots: bool = typer.Option(False, "--no-plots", help="Skip plot generation (faster for parameter tuning)"),
    database: Optional[Path] = typer.Option(
        None, "--database", "-d",
        help="Database path (defaults to ./phase.db)"
    ),
):
    """Fit fluorescence spectra and persist peaks to the database.

    Queries R2/R3 spectra from the database, fits multi-Gaussian fluorescence
    models, assigns group labels, and persists peaks to fitted_peaks table.

    SINGLE SCAN:
        sherloc fit-fluor --sol 293 --target Quartier --scan HDR_1
        sherloc fit-fluor --sol 293 --scan HDR_1   (when sol and scan name one scan)

    ALL SCANS:
        sherloc fit-fluor --all

    Fluorescence fitting parameters are read from config.yaml
    (fluorescence_fitting section).
    """
    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)

    try:
        # Validate mode
        if all_scans and any([sol, target, scan]):
            console.print("[red]--all is mutually exclusive with --sol/--target/--scan[/red]")
            raise typer.Exit(code=1)
        if not all_scans and not all([sol, scan]):
            console.print(
                "[red]Provide --sol and --scan (and --target unless they name one scan), "
                "or use --all[/red]"
            )
            raise typer.Exit(code=1)

        db_path = database or Path("./phase.db")
        if not db_path.exists():
            console.print(f"[red]Database not found: {db_path}[/red]")
            raise typer.Exit(code=1)

        from sherloc_pipeline.services.fitting import FittingService

        service = FittingService(console=console, database_path=db_path)

        if all_scans:
            scans = _iter_all_scans(db_path, console, with_ids=True)
            console.print(f"[bold]Fluorescence fitting[/bold] — {len(scans)} scan(s)")

            total_peaks = 0
            runnable, errors = _refuse_shared_outputs(scans)
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                console=console,
            ) as progress:
                task = progress.add_task("Fitting fluorescence...", total=len(runnable))
                for sol_num, tgt, scn, scan_row_id in runnable:
                    progress.update(task, description=f"Sol {sol_num} {tgt} {scn}")
                    try:
                        result = service.fit_fluorescence(
                            sol=f"{sol_num:04d}", target=tgt, scan=scn,
                            generate_plots=not no_plots, scan_id=scan_row_id,
                        )
                        total_peaks += (result.metadata or {}).get("peaks_inserted", 0)
                    except Exception as e:
                        total_peaks += _committed_peaks(e)
                        errors.append(f"Sol {sol_num} {tgt} {scn}: {e}")
                    progress.advance(task)

            if json_mode:
                import json as json_mod
                output = CLIResult(
                    pipeline_version=_pipeline_version,
                    command="fit-fluor",
                    result={
                        "total_peaks": total_peaks,
                        "scans_processed": len(scans),
                        "errors": errors,
                    },
                )
                print(json_mod.dumps(output.model_dump(), default=str))
            else:
                console.print(f"\n[green]Fitted {total_peaks} fluorescence peaks across {len(scans)} scan(s)[/green]")
                if errors:
                    console.print(f"\n[yellow]{len(errors)} error(s):[/yellow]")
                    for err in errors[:20]:
                        console.print(f"  - {err}")
                    if len(errors) > 20:
                        console.print(f"  ... and {len(errors) - 20} more")
            sys.exit(1 if errors else 0)
        else:
            target, scan_row_id = _resolve_single_scan(db_path, sol, target, scan)
            result = service.fit_fluorescence(
                sol=sol, target=target, scan=scan,
                generate_plots=not no_plots, scan_id=scan_row_id,
            )
            if json_mode:
                import json as json_mod
                output = CLIResult(
                    pipeline_version=_pipeline_version,
                    command="fit-fluor",
                    result={
                        "summary": result.summary,
                        "warnings": result.warnings or [],
                    },
                    metadata=result.metadata or {},
                )
                print(json_mod.dumps(output.model_dump(), default=str))
            else:
                console.print(f"\n[green]{result.summary}[/green]")
                if result.warnings:
                    console.print("\n[yellow]Warnings:[/yellow]")
                    for w in result.warnings:
                        console.print(f"  - {w}")
            sys.exit(0)

    except SherlocServiceError as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=e.message,
                exit_code=e.exit_code,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Fluorescence fitting failed: {e.message}[/red]")
        sys.exit(e.exit_code)
    except typer.Exit:
        raise
    except Exception as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Fluorescence fitting failed: {e}[/red]")
        sys.exit(1)


def _committed_peaks(exc: Exception) -> int:
    """Peaks committed before raising for unreadable Raman CSVs or fluorescence spectra."""
    context = getattr(exc, "context", None) or {}
    return context.get("peaks_inserted", 0) if (
        "unreadable_peak_csvs" in context or "unreadable_spectra" in context
    ) else 0


@app.command("persist-peaks")
def persist_peaks_cmd(
    ctx: typer.Context,
    domain: str = typer.Option(..., "--domain", help="Raman domain: minerals, organics, or hydration"),
    sol: Optional[str] = typer.Option(None, "--sol", help="Sol number (e.g., 0921)"),
    target: Optional[str] = typer.Option(None, "--target", help="Target name (e.g., Amherst_Point)"),
    scan: Optional[str] = typer.Option(None, "--scan", help="Scan identifier (e.g., detail_1)"),
    all_scans: bool = typer.Option(False, "--all", help="Persist peaks for all scans in the database"),
    database: Optional[Path] = typer.Option(
        None, "--database", "-d",
        help="Database path (defaults to ./phase.db)"
    ),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", help="Data directory (defaults to config)"),
    results_dir: Optional[Path] = typer.Option(None, "--results-dir", help="Results directory (defaults to config)"),
    store_min_snr: Optional[float] = typer.Option(
        None, "--store-min-snr",
        help="SNR a component needs to be stored, for this run (default: fitting.store_min_snr). "
             "Re-stores from the existing per-point peak tables without refitting; components below "
             "the fit's own floor (fitting.min_display_snr) are not in those tables.",
    ),
):
    """Persist Raman peak CSVs to the database for a specific domain.

    Discovers per-point peak CSV artifacts, applies quality filters, assigns
    feature labels (mineral names, D/G bands, OH/H2O bands), and writes
    peaks to the fitted_peaks table.

    SINGLE SCAN:
        sherloc persist-peaks --domain minerals --sol 921 --target Amherst_Point --scan detail_1
        sherloc persist-peaks --domain minerals --sol 921 --scan detail_1   (when sol and scan name one scan)

    ALL SCANS (backfill):
        sherloc persist-peaks --domain minerals --all
        sherloc persist-peaks --domain organics --all
        sherloc persist-peaks --domain hydration --all

    Idempotent: re-running replaces only the specified domain's peaks.
    """
    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)

    try:
        # Validate domain
        valid_domains = ("minerals", "organics", "hydration")
        if domain not in valid_domains:
            console.print(f"[red]Invalid domain: {domain}[/red]")
            console.print(f"  Valid options: {', '.join(valid_domains)}")
            console.print("  For fluorescence, use: sherloc fit-fluor")
            raise typer.Exit(code=1)

        # Validate mode
        if all_scans and any([sol, target, scan]):
            console.print("[red]--all is mutually exclusive with --sol/--target/--scan[/red]")
            raise typer.Exit(code=1)
        if not all_scans and not all([sol, scan]):
            console.print(
                "[red]Provide --sol and --scan (and --target unless they name one scan), "
                "or use --all[/red]"
            )
            raise typer.Exit(code=1)
        if store_min_snr is not None and not (math.isfinite(store_min_snr) and store_min_snr >= 0):
            console.print(f"[red]--store-min-snr must be a finite number >= 0, got {store_min_snr}[/red]")
            raise typer.Exit(code=1)

        db_path = database or Path("./phase.db")
        if not db_path.exists():
            console.print(f"[red]Database not found: {db_path}[/red]")
            raise typer.Exit(code=1)

        from sherloc_pipeline.services.fitting import FittingService

        service = FittingService(console=console, database_path=db_path)

        if all_scans:
            scans = _iter_all_scans(db_path, console, with_ids=True)
            console.print(f"[bold]Persisting {domain} peaks[/bold] — {len(scans)} scan(s)")

            total_peaks = 0
            runnable, errors = _refuse_shared_outputs(scans)
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                console=console,
            ) as progress:
                task = progress.add_task(f"Persisting {domain}...", total=len(runnable))
                for sol_num, tgt, scn, scan_row_id in runnable:
                    progress.update(task, description=f"Sol {sol_num} {tgt} {scn}")
                    try:
                        result = service.persist_raman_peaks(
                            sol=f"{sol_num:04d}", target=tgt, scan=scn,
                            domain=domain,
                            data_dir=data_dir,
                            results_dir=results_dir,
                            scan_id=scan_row_id,
                            store_min_snr=store_min_snr,
                        )
                        total_peaks += (result.metadata or {}).get("peaks_inserted", 0)
                    except Exception as e:
                        total_peaks += _committed_peaks(e)
                        errors.append(f"Sol {sol_num} {tgt} {scn}: {e}")
                    progress.advance(task)

            if json_mode:
                import json as json_mod
                output = CLIResult(
                    pipeline_version=_pipeline_version,
                    command="persist-peaks",
                    result={
                        "domain": domain,
                        "total_peaks": total_peaks,
                        "scans_processed": len(scans),
                        "errors": errors,
                    },
                )
                print(json_mod.dumps(output.model_dump(), default=str))
            else:
                console.print(f"\n[green]Persisted {total_peaks} {domain} peaks across {len(scans)} scan(s)[/green]")
                if errors:
                    console.print(f"\n[yellow]{len(errors)} error(s):[/yellow]")
                    for err in errors[:20]:
                        console.print(f"  - {err}")
                    if len(errors) > 20:
                        console.print(f"  ... and {len(errors) - 20} more")
            sys.exit(1 if errors else 0)
        else:
            target, scan_row_id = _resolve_single_scan(db_path, sol, target, scan)
            result = service.persist_raman_peaks(
                sol=sol, target=target, scan=scan, domain=domain,
                data_dir=data_dir, results_dir=results_dir, scan_id=scan_row_id,
                store_min_snr=store_min_snr,
            )
            if json_mode:
                import json as json_mod
                output = CLIResult(
                    pipeline_version=_pipeline_version,
                    command="persist-peaks",
                    result={
                        "domain": domain,
                        "summary": result.summary,
                        "warnings": result.warnings or [],
                    },
                    metadata=result.metadata or {},
                )
                print(json_mod.dumps(output.model_dump(), default=str))
            else:
                console.print(f"\n[green]{result.summary}[/green]")
                if result.warnings:
                    console.print("\n[yellow]Warnings:[/yellow]")
                    for w in result.warnings:
                        console.print(f"  - {w}")
            sys.exit(0)

    except SherlocServiceError as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=e.message,
                exit_code=e.exit_code,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Persist peaks failed: {e.message}[/red]")
        sys.exit(e.exit_code)
    except typer.Exit:
        raise
    except Exception as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Persist peaks failed: {e}[/red]")
        sys.exit(1)


@app.command("backfill")
def backfill_cmd(
    ctx: typer.Context,
    database: Optional[Path] = typer.Option(
        None, "--database", "-d",
        help="Database path (defaults to ./phase.db)"
    ),
    data_dir: Optional[Path] = typer.Option(None, "--data-dir", help="Data directory (defaults to config)"),
    results_dir: Optional[Path] = typer.Option(None, "--results-dir", help="Results directory (defaults to config)"),
    domains: Optional[str] = typer.Option(
        None, "--domains",
        help="Comma-separated domains to backfill (default: all). Options: minerals,organics,hydration,fluorescence"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show scan count without running backfill"),
    no_engineering: bool = typer.Option(False, "--no-engineering", help="Exclude engineering scans"),
    science: bool = typer.Option(False, "--science", help="Mars targets + cal meteorite (SAU-008) only"),
):
    """Backfill all peak domains across the full mission.

    Runs all 4 domains in sequence:
        1. persist-peaks --domain minerals --all
        2. persist-peaks --domain organics --all
        3. persist-peaks --domain hydration --all
        4. fit-fluor --all (fluorescence)

    Each domain is idempotent: re-running replaces only that domain's peaks.
    Domains always run in the order above, whatever the order given to --domains.

    Examples:
        # Backfill all domains
        sherloc backfill

        # Backfill only minerals and organics
        sherloc backfill --domains minerals,organics

        # Dry run to see scan count
        sherloc backfill --dry-run
    """
    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)

    try:
        db_path = database or Path("./phase.db")
        if not db_path.exists():
            console.print(f"[red]Database not found: {db_path}[/red]")
            raise typer.Exit(code=1)

        # Parse domains
        raman_domains = ["minerals", "organics", "hydration"]
        all_domains = raman_domains + ["fluorescence"]

        if domains:
            selected = [d.strip() for d in domains.split(",")]
            for d in selected:
                if d not in all_domains:
                    console.print(f"[red]Invalid domain: {d}[/red]")
                    console.print(f"  Valid options: {', '.join(all_domains)}")
                    raise typer.Exit(code=1)
            selected = [d for d in all_domains if d in selected]
        else:
            selected = all_domains

        # Discover scans
        scans = _iter_all_scans(
            db_path, console,
            exclude_type="engineering" if no_engineering else None,
            science_only=science,
            with_ids=True,
        )
        console.print(f"[bold]Backfill[/bold] — {len(scans)} scan(s), {len(selected)} domain(s): {', '.join(selected)}")

        if dry_run:
            console.print("\n[yellow]DRY RUN — no changes made[/yellow]")
            raise typer.Exit(code=0)

        from sherloc_pipeline.services.fitting import FittingService

        service = FittingService(console=console, database_path=db_path)

        runnable, refused = _refuse_shared_outputs(
            scans, all_scans=_iter_all_scans(db_path, console, with_ids=True),
        )

        # Track totals per domain
        domain_stats: dict = {}
        all_errors: List[str] = []

        for domain_name in selected:
            is_fluor = domain_name == "fluorescence"
            label = "Fitting fluorescence" if is_fluor else f"Persisting {domain_name}"

            domain_peaks = 0
            domain_errors: List[str] = list(refused)

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                console=console,
            ) as progress:
                task = progress.add_task(f"{label}...", total=len(runnable))
                for sol_num, tgt, scn, scan_row_id in runnable:
                    progress.update(task, description=f"{label}: Sol {sol_num} {tgt} {scn}")
                    try:
                        if is_fluor:
                            result = service.fit_fluorescence(
                                sol=f"{sol_num:04d}", target=tgt, scan=scn,
                                scan_id=scan_row_id,
                            )
                            domain_peaks += (result.metadata or {}).get("peaks_inserted", 0)
                        else:
                            result = service.persist_raman_peaks(
                                sol=f"{sol_num:04d}", target=tgt, scan=scn,
                                domain=domain_name,
                                data_dir=data_dir,
                                results_dir=results_dir,
                                scan_id=scan_row_id,
                            )
                            domain_peaks += (result.metadata or {}).get("peaks_inserted", 0)
                    except Exception as e:
                        domain_peaks += _committed_peaks(e)
                        domain_errors.append(f"Sol {sol_num} {tgt} {scn}: {e}")
                    progress.advance(task)

            domain_stats[domain_name] = {"peaks": domain_peaks, "errors": len(domain_errors)}
            all_errors.extend([f"[{domain_name}] {e}" for e in domain_errors])

            if domain_errors:
                console.print(f"  [yellow]{domain_name}: {domain_peaks} peaks, {len(domain_errors)} error(s)[/yellow]")
            else:
                console.print(f"  [green]{domain_name}: {domain_peaks} peaks[/green]")

        # Summary
        total_peaks = sum(s["peaks"] for s in domain_stats.values())
        total_errors = sum(s["errors"] for s in domain_stats.values())

        if json_mode:
            import json as json_mod
            output = CLIResult(
                pipeline_version=_pipeline_version,
                command="backfill",
                result={
                    "scans_processed": len(scans),
                    "total_peaks": total_peaks,
                    "domain_stats": domain_stats,
                    "errors": all_errors,
                },
            )
            print(json_mod.dumps(output.model_dump(), default=str))
        else:
            console.print(f"\n[bold]Backfill complete:[/bold]")
            console.print(f"  Scans: {len(scans)}")
            console.print(f"  Total peaks: {total_peaks}")
            for d, s in domain_stats.items():
                console.print(f"    {d}: {s['peaks']} peaks")
            if total_errors:
                console.print(f"  Errors: {total_errors}")

            if all_errors:
                console.print(f"\n[yellow]Errors ({len(all_errors)}):[/yellow]")
                for err in all_errors[:30]:
                    console.print(f"  - {err}")
                if len(all_errors) > 30:
                    console.print(f"  ... and {len(all_errors) - 30} more")

        sys.exit(1 if all_errors else 0)

    except SherlocServiceError as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=e.message,
                exit_code=e.exit_code,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Backfill failed: {e.message}[/red]")
        sys.exit(e.exit_code)
    except typer.Exit:
        raise
    except Exception as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Backfill failed: {e}[/red]")
        sys.exit(1)


@app.command("refit")
def refit_cmd(
    ctx: typer.Context,
    database: Optional[Path] = typer.Option(
        None, "--database", "-d",
        help="Database path (defaults to $SHERLOC_DB_PATH, else ./phase.db)",
    ),
    data_dir: Optional[Path] = typer.Option(
        None, "--data-dir", help="Data directory (default: config paths.data_root, or $SHERLOC_DATA_DIR)",
    ),
    results_dir: Optional[Path] = typer.Option(
        None, "--results-dir", help="Results directory (default: config paths.results_root, or $SHERLOC_RESULTS_DIR)",
    ),
    science: bool = typer.Option(False, "--science", help="Mars targets + cal meteorite (SAU-008) only"),
    no_engineering: bool = typer.Option(False, "--no-engineering", help="Exclude engineering scans"),
    target: Optional[str] = typer.Option(
        None, "--target",
        help="Only scans of this target (spaces or underscores). Refuses if no scan matches.",
    ),
    skip_sub_scans: bool = typer.Option(
        False, "--skip-sub-scans",
        help="Fit primary and composite scans only. A sub-scan is run only when its parent "
             "scan is not stored, and is then named in the journal and the result.",
    ),
    skip_multishot_reductions: bool = typer.Option(
        False, "--skip-multishot-reductions",
        help="Leave out multishot reductions (product role canonical or alternate); their raw "
             "scan is still fitted. The scans left out are named in the result.",
    ),
    journal: Optional[Path] = typer.Option(
        None, "--journal",
        help="Journal for a new batch (default: <results>/refit-<UTC time>.jsonl). Must not exist.",
    ),
    resume: Optional[Path] = typer.Option(
        None, "--resume",
        help="Continue the batch in this journal; skips the scans it lists.",
    ),
    trim_pct: Optional[float] = typer.Option(
        None, "--trim-pct",
        help="Override trim %% per tail (e.g., 8 for 8%%). Default: config.yaml (2%%).",
    ),
    model_selection: Optional[str] = typer.Option(
        None, "--model-selection",
        help="Peak-count model selection: 'aicc' or 'ftest'. Default: config.yaml (aicc).",
    ),
    despike_method: Optional[DespikeMethod] = typer.Option(
        None, "--despike-method",
        help="Cosmic-ray despike method: 'ml', 'modz', or 'none'. Default: config.yaml (ml).",
    ),
    allow_missing_background: bool = typer.Option(
        False, "--allow-missing-background",
        help="Run without background subtraction on averages when no background spectrum resolves.",
    ),
):
    """Run full-pipeline on every selected scan in the database, one at a time.

    Each scan that completes is appended to the journal. A scan counts as
    complete only when every pipeline stage ran, Raman persistence ran for
    all three domains and found a stored spectrum for every peak CSV,
    fluorescence found R1-R3 spectra for at least one point, and no stage recorded
    an error. Warnings alone do not fail a scan.

    --resume continues a stopped batch. It refuses unless the database,
    data and results directories, scan selection, effective configuration
    (config.yaml plus overrides), installed code, dependency versions and
    output-affecting SHERLOC_* environment variables are the same as when
    the batch started. It skips only the scans the journal lists; failed and
    unfinished scans run again. Do not run other writers against the
    database during a batch.

    --target limits the batch to one target's scans, combined with the
    other selection options; the target is part of the batch identity.

    --skip-sub-scans runs primary and composite scans and leaves out each
    sub-scan (a downlink part of a scan) whose parent scan is stored, since
    the parent holds the same spectra. A sub-scan whose parent is not stored
    is still run, so no stored spectra go unfitted; its journal line carries
    "sub_scan_without_parent": true and the result lists it. The option is
    part of the batch identity. Scans it leaves out are not run, and the
    rows they already hold are not changed.

    --skip-multishot-reductions leaves out each multishot reduction: a scan
    whose product_role is canonical or alternate (``*_sum_active_median_dark``,
    ``*_sum_active_sum_dark``, ``*_median_all``), a processing variant of one
    multishot acquisition. The raw scan they reduce is still fitted, and union
    composites (product_role NULL) are not affected. The scans it leaves out
    are listed in the --json result as "multishot_reductions_left_out" and in
    the text summary; they are not run, and the rows they already hold are not
    changed. The option is part of the batch identity.

    The --json result lists the selected scans and the completed ones
    (including those an earlier run of the batch journaled), each with its
    sol, target, scan name and the id of the scan row the run writes.

    Exit code 1 if any scan failed.

    Examples:
        sherloc refit --science
        sherloc refit --science --target Some_Target
        sherloc refit --science --skip-sub-scans
        sherloc refit --science --skip-sub-scans --skip-multishot-reductions
        sherloc refit --science --journal refit-science.jsonl
        sherloc refit --science --resume refit-science.jsonl
    """
    import contextlib

    from sherloc_pipeline.services.config import get_runtime_config
    from sherloc_pipeline.services.refit_journal import (
        BatchJournal, JournalError, batch_identity, config_digest, pending, run_failures,
        select_runnable,
    )

    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)
    out = Console(stderr=json_mode)

    def fail(message: str) -> None:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type="RefitError",
                message=message,
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            out.print(f"[red]{message}[/red]")
        raise typer.Exit(code=1)

    if journal is not None and resume is not None:
        fail("--journal and --resume are mutually exclusive")
    target_key = None
    if target is not None:
        target_key = target.strip().replace(" ", "_")
        if not target_key:
            fail("--target must name a target")
    db_path = Path(database or os.environ.get("SHERLOC_DB_PATH") or "./phase.db").resolve()
    if not db_path.exists():
        fail(f"Database not found: {db_path}")
    # A refit writes every scan it runs: the schema must be the code's head (#135).
    from sherloc_pipeline.database.connection import open_database as _open_checked
    try:
        _open_checked(db_path).dispose()
    except Exception as e:
        fail(str(e))

    if trim_pct is not None and not 0 <= trim_pct <= 50:
        fail(f"--trim-pct must be between 0 and 50, got {trim_pct}")
    if model_selection is not None and model_selection not in ("aicc", "ftest"):
        fail(f"--model-selection must be one of ['aicc', 'ftest'], got {model_selection!r}")
    # The override helpers print to stdout; keep stdout for the JSON document.
    with contextlib.redirect_stdout(sys.stderr) if json_mode else contextlib.nullcontext():
        _apply_trim_pct_override(trim_pct)
        _apply_model_selection_override(model_selection)
        _apply_despike_method_override(despike_method)
        _apply_allow_missing_background(allow_missing_background)

    config = get_runtime_config()
    paths_cfg = config.paths if isinstance(getattr(config, "paths", None), dict) else {}
    data_dir = data_dir or Path(paths_cfg.get("data_root") or "./data")
    results_dir = results_dir or Path(paths_cfg.get("results_root") or "./results")
    context = RuntimeContext.bootstrap(data_dir=data_dir, results_dir=results_dir)
    rows = _iter_all_scans(
        db_path, out,
        exclude_type="engineering" if no_engineering else None,
        science_only=science,
        with_ids=True,
        skip_sub_scans=skip_sub_scans,
    )
    if target_key is not None:
        rows = [row for row in rows if row[1] == target_key]
        if not rows:
            fail(f"No selected scan has target {target!r}")
    reductions_left_out: List[Tuple[int, str, str, str]] = []
    if skip_multishot_reductions:
        from sherloc_pipeline.database.connection import get_engine, get_session
        from sherloc_pipeline.database.models import ScanORM
        _engine = get_engine(db_path)
        with get_session(_engine) as _session:
            reduction_ids = {
                sid for (sid,) in _session.query(ScanORM.id)
                .filter(ScanORM.product_role.in_(("canonical", "alternate")))
            }
        reductions_left_out = [row for row in rows if row[3] in reduction_ids]
        rows = [row for row in rows if row[3] not in reduction_ids]
    scans = [row[:3] for row in rows]
    selection: Dict[str, Any] = {"science": science, "no_engineering": no_engineering}
    if target_key is not None:
        # Only when given, so journals of batches without --target resume as before.
        selection["target"] = target_key
    orphan_ids: Set[str] = set()
    if skip_sub_scans:
        # Only when given, as --target, so earlier journals resume unchanged.
        selection["skip_sub_scans"] = True
        from sherloc_pipeline.database.connection import get_engine, get_session
        _engine = get_engine(db_path)
        with get_session(_engine) as _session:
            orphan_ids = _sub_scans_without_parent(_session) & {row[3] for row in rows}
    if skip_multishot_reductions:
        # Only when given, as --skip-sub-scans, so earlier journals resume unchanged.
        selection["skip_multishot_reductions"] = True
    orphan_keys = {
        (int(sol_num), tgt, scn) for sol_num, tgt, scn, sid in rows if sid in orphan_ids
    }
    identity = batch_identity(
        database=db_path,
        data_root=context.data_root,
        results_root=context.results_root,
        selection=selection,
        config_digest=config_digest(config),
    )
    try:
        if resume is not None:
            batch = BatchJournal.resume(resume, identity)
        else:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            batch = BatchJournal.create(journal or context.results_root / f"refit-{stamp}.jsonl", identity)
    except JournalError as e:
        fail(str(e))

    runnable, no_target, duplicates = select_runnable(scans)
    # Name only the sub-scans the batch can run; one without a target is
    # reported with the other scans that have none.
    orphan_keys &= {(int(sol_num), tgt, scn) for sol_num, tgt, scn in runnable}
    unrunnable = [f"{sol_num:04d} {scn}: no target" for sol_num, _, scn in no_target]
    duplicate_labels = [f"{sol_num:04d} {tgt} {scn}" for sol_num, tgt, scn in duplicates]
    to_run, skipped = pending(runnable, batch.done)
    skipped_keys = set(skipped)
    from sherloc_pipeline.services.scan_processing import written_scan_ids
    scan_ids = written_scan_ids(db_path, runnable)
    out.print(
        f"[bold]Refit[/bold]: {len(scans)} scan(s), {len(skipped)} already in the journal, "
        f"{len(unrunnable)} without a target, {len(duplicates)} duplicate key(s), "
        f"{len(to_run)} to run. Journal: {batch.path}"
    )

    def listed(keys) -> List[Dict[str, Any]]:
        return [
            {"sol": int(sol_num), "target": tgt, "scan": scn,
             "scan_id": scan_ids.get((int(sol_num), tgt or "", scn))}
            for sol_num, tgt, scn in keys
        ]

    processed: List[str] = []
    done_now: Set[Tuple[int, str, str]] = set()
    failed: List[str] = []
    previous_db = os.environ.get("SHERLOC_DB_PATH")
    os.environ["SHERLOC_DB_PATH"] = str(db_path)
    try:
        service = PipelineService(console=out, context=context)
        for i, (sol_num, tgt, scn) in enumerate(to_run, start=1):
            label = f"{sol_num:04d} {tgt or ''} {scn}"
            out.print(f"\n[bold]({i}/{len(to_run)}) {label}[/bold]")
            try:
                result = service.run_full_pipeline(
                    sol=f"{sol_num:04d}", target=tgt or "", scan=scn,
                    data_dir=data_dir, results_dir=results_dir,
                )
                reasons = run_failures(result.metadata or {})
            except Exception as e:
                reasons = [str(e)]
            if reasons:
                failed.append(f"{label}: {'; '.join(reasons)}")
                out.print(f"  [red]Not recorded: {'; '.join(reasons)}[/red]")
                continue
            try:
                batch.record(
                    sol_num, tgt or "", scn,
                    **({"sub_scan_without_parent": True}
                       if (int(sol_num), tgt, scn) in orphan_keys else {}),
                )
            except OSError as e:
                fail(f"{label} completed but could not be recorded in {batch.path}: {e}. Batch stopped.")
            processed.append(label)
            done_now.add((sol_num, tgt, scn))
    finally:
        batch.close()
        if previous_db is None:
            os.environ.pop("SHERLOC_DB_PATH", None)
        else:
            os.environ["SHERLOC_DB_PATH"] = previous_db

    if json_mode:
        import json as json_mod
        output = CLIResult(
            pipeline_version=_pipeline_version,
            command="refit",
            result={
                "journal": str(batch.path),
                "scans": len(scans),
                "processed": len(processed),
                "skipped": len(skipped),
                "failed": len(failed),
                "errors": failed,
                "unrunnable": unrunnable,
                "duplicates": duplicate_labels,
                "selected": listed(runnable),
                **({"sub_scans_without_parent": listed(sorted(orphan_keys))}
                   if skip_sub_scans else {}),
                **({"multishot_reductions_left_out": [
                    {"sol": int(sol_num), "target": tgt, "scan": scn, "scan_id": sid}
                    for sol_num, tgt, scn, sid in reductions_left_out]}
                   if skip_multishot_reductions else {}),
                "completed": listed([k for k in runnable if k in done_now or k in skipped_keys]),
            },
        )
        print(json_mod.dumps(output.model_dump(), default=str))
    else:
        out.print(
            f"\n[bold]Refit:[/bold] {len(processed)} processed, {len(skipped)} skipped, "
            f"{len(failed)} failed. Journal: {batch.path}"
        )
        for err in failed:
            out.print(f"  - {err}")
        if unrunnable:
            out.print(f"[yellow]Not run (no target): {len(unrunnable)}[/yellow]")
            for item in unrunnable:
                out.print(f"  - {item}")
        if duplicate_labels:
            out.print(f"[yellow]Duplicate scan keys, run once: {len(duplicate_labels)}[/yellow]")
            for item in duplicate_labels:
                out.print(f"  - {item}")
        if orphan_keys:
            out.print(f"[yellow]Sub-scans selected because their parent scan is not stored: {len(orphan_keys)}[/yellow]")
            for sol_num, tgt, scn in sorted(orphan_keys):
                out.print(f"  - {sol_num:04d} {tgt} {scn}")
        if reductions_left_out:
            out.print(f"[yellow]Multishot reductions left out: {len(reductions_left_out)}[/yellow]")
            for sol_num, tgt, scn, _sid in reductions_left_out:
                out.print(f"  - {int(sol_num):04d} {tgt} {scn}")
    sys.exit(1 if failed else 0)


@app.command("backfill-masks")
def backfill_masks_cmd(
    ctx: typer.Context,
    database: Optional[Path] = typer.Option(
        None, "--database", "-d",
        help="Database path (defaults to ./phase.db)"
    ),
    data_dir: Optional[Path] = typer.Option(
        None, "--data-dir",
        help="Loupe workspace root containing sol_XXXX folders (run off NAS). Defaults to config."
    ),
    results_dir: Optional[Path] = typer.Option(
        None, "--results-dir",
        help="Scratch dir for preprocessing artifacts. Defaults to a throwaway temp dir "
             "(masks-only backfill does not write the science results tree)."
    ),
    sol: Optional[str] = typer.Option(
        None, "--sol",
        help="Limit to a single sol (e.g. 0921), for example to try the backfill on one sol first."
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show scan count without running backfill"),
    no_engineering: bool = typer.Option(False, "--no-engineering", help="Exclude engineering scans"),
    science: bool = typer.Option(False, "--science", help="Mars targets + cal meteorite (SAU-008) only"),
):
    """Backfill ML cosmic-ray despike masks for already-processed scans.

    Masks-only: runs the certified ML despike detector over each scan's
    normalized spectra and persists the per-(point, region) channel masks to
    the cosmic_ray_masks table — the table the web despike toggle reads. Does
    NOT re-fit: fitted_peaks, mineral IDs, fluorescence groups, and manual
    review decisions are left untouched (preprocessing performs no DB writes;
    the only write is to cosmic_ray_masks). Idempotent — re-running replaces a
    scan's masks for the same method in place.

    Requires the Loupe workspace for each scan to be present under --data-dir,
    and onnxruntime installed (provided by the ml-despike extra).

    The masks produced here are identical to those full-pipeline would persist
    (same certified despike path, same provenance/method string), so the web
    toggle behaves exactly as on a freshly full-pipeline'd scan.

    Examples:
        # One sol first
        sherloc backfill-masks --sol 0921 --data-dir /path/to/loupe

        # Full mission (science scans only)
        sherloc backfill-masks --science --data-dir /path/to/loupe

        # Count scans without running
        sherloc backfill-masks --science --dry-run
    """
    import tempfile

    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)

    try:
        db_path = database or Path("./phase.db")
        if not db_path.exists():
            console.print(f"[red]Database not found: {db_path}[/red]")
            raise typer.Exit(code=1)

        # Discover scans (same selectors as `backfill`), then optionally
        # narrow to a single sol.
        scans = _iter_all_scans(
            db_path, console,
            exclude_type="engineering" if no_engineering else None,
            science_only=science,
        )
        if sol is not None:
            sol_int = int(sol)
            scans = [s for s in scans if s[0] == sol_int]

        scope = f", sol {int(sol):04d}" if sol is not None else ""
        console.print(f"[bold]Backfill masks[/bold] (ML despike) — {len(scans)} scan(s){scope}")

        if dry_run:
            console.print("\n[yellow]DRY RUN — no changes made[/yellow]")
            raise typer.Exit(code=0)

        if not scans:
            console.print("[yellow]No scans matched.[/yellow]")
            raise typer.Exit(code=0)

        from sherloc_pipeline.services.preprocessing import PreprocessingService
        from sherloc_pipeline.services.cr_masks import CRMaskService

        # Preprocessing writes CSV/plot artifacts to a results tree; a
        # masks-only backfill must not disturb the science results, so default
        # to a throwaway scratch dir that is removed afterward.
        scratch = None
        if results_dir is None:
            scratch = tempfile.TemporaryDirectory(prefix="sherloc-backfill-masks-")
            eff_results_dir: Optional[Path] = Path(scratch.name)
        else:
            eff_results_dir = results_dir

        pre_service = PreprocessingService(console=console)
        cr_service = CRMaskService(console=console)

        total_masks = 0
        total_skipped = 0
        scans_ok = 0
        last_method: Optional[str] = None
        all_errors: List[str] = []

        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                console=console,
            ) as progress:
                task = progress.add_task("Backfilling masks...", total=len(scans))
                for sol_num, tgt, scn in scans:
                    progress.update(task, description=f"Masks: Sol {sol_num} {tgt} {scn}")
                    try:
                        # Preprocess through the certified ML despike step only;
                        # generate_plots=False keeps it lean. No DB writes here.
                        pre_result = pre_service.run_scan(
                            sol=f"{sol_num:04d}", target=tgt or "", scan=scn,
                            data_dir=data_dir,
                            results_dir=eff_results_dir,
                            generate_plots=False,
                            despike_method="ml",
                            # Masks only: background subtraction on averages
                            # is not this command's output.
                            allow_missing_background=True,
                        )
                        despike_md = (pre_result.metadata or {}).get("despike") or {}
                        if not despike_md.get("masks"):
                            all_errors.append(
                                f"Sol {sol_num} {tgt} {scn}: despike produced no masks"
                            )
                            progress.advance(task)
                            continue
                        cr_result = cr_service.persist_masks(
                            sol=f"{sol_num:04d}", target=tgt or "", scan=scn,
                            despike_metadata=despike_md,
                            database_path=db_path,
                        )
                        meta = cr_result.metadata or {}
                        total_masks += meta.get("masks_inserted", 0)
                        total_skipped += meta.get("regions_skipped", 0)
                        last_method = meta.get("method", last_method)
                        scans_ok += 1
                    except Exception as e:
                        all_errors.append(f"Sol {sol_num} {tgt} {scn}: {e}")
                    progress.advance(task)
        finally:
            if scratch is not None:
                scratch.cleanup()

        method_label = last_method or "ml"
        if json_mode:
            import json as json_mod
            output = CLIResult(
                pipeline_version=_pipeline_version,
                command="backfill-masks",
                result={
                    "scans_matched": len(scans),
                    "scans_persisted": scans_ok,
                    "masks_inserted": total_masks,
                    "regions_skipped": total_skipped,
                    "method": method_label,
                    "errors": all_errors,
                },
            )
            print(json_mod.dumps(output.model_dump(), default=str))
        else:
            console.print(f"\n[bold]Backfill masks complete:[/bold]")
            console.print(f"  Scans persisted: {scans_ok}/{len(scans)}")
            console.print(f"  Masks inserted: {total_masks}")
            console.print(f"  Method: {method_label}")
            if total_skipped:
                console.print(f"  Regions skipped (no parent spectrum row): {total_skipped}")
            if all_errors:
                console.print(f"\n[yellow]Errors ({len(all_errors)}):[/yellow]")
                for err in all_errors[:30]:
                    console.print(f"  - {err}")
                if len(all_errors) > 30:
                    console.print(f"  ... and {len(all_errors) - 30} more")

        sys.exit(1 if all_errors else 0)

    except SherlocServiceError as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=e.message,
                exit_code=e.exit_code,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Backfill masks failed: {e.message}[/red]")
        sys.exit(e.exit_code)
    except typer.Exit:
        raise
    except Exception as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Backfill masks failed: {e}[/red]")
        sys.exit(1)


@app.command("backfill-fluor-inputs")
def backfill_fluor_inputs_cmd(
    source_db: Path = typer.Option(
        ..., "--source-db", help="Database whose stored ML masks are used"
    ),
    out_db: Optional[Path] = typer.Option(
        None, "--out-db",
        help="New file: the source is copied here (SQLite backup) and the copy is backfilled",
    ),
    in_place: bool = typer.Option(
        False, "--in-place", help="Write the source database itself (needs --allow-live)"
    ),
    allow_live: bool = typer.Option(
        False, "--allow-live",
        help="Confirms an in-place write to the source database (no copy is made)",
    ),
    sol: Optional[int] = typer.Option(None, "--sol", help="Limit to one sol"),
    dry_run: bool = typer.Option(False, "--dry-run", help="List the scan count only"),
):
    """Build ML-despiked fluorescence input rows from stored masks.

    For every scan with stored ML cosmic-ray masks, writes one
    ``dark_sub_despiked`` row per (point, region) whose dark-subtracted
    spectrum has a mask (docs/METHODS.md §2.2.3). No reprocessing and no
    re-fit: run fit-fluor afterwards to fit on the new input.

    Fails closed. By default the source is never written: it is copied to
    --out-db and the copy is backfilled. In place needs --in-place and
    --allow-live, and is refused while another backfill holds the lock or a
    SHERLOC process that writes the database is running against it.

    Examples:
        sherloc backfill-fluor-inputs --source-db phase.db --out-db /scratch/phase-fluor.db
        sherloc backfill-fluor-inputs --source-db phase.db --out-db copy.db --sol 921
        sherloc backfill-fluor-inputs --source-db phase.db --dry-run
    """
    from sherloc_pipeline.config import load_config
    from sherloc_pipeline.services import fluor_backfill

    try:
        if dry_run:
            scans = fluor_backfill.scans_with_masks(source_db, sol)
            console.print(f"{len(scans)} scan(s) with stored masks in {source_db}")
            raise typer.Exit(code=0)

        def progress(scan_sol, target, scan, counts):
            console.print(
                f"  {scan_sol:04d} {target} {scan}: "
                f"{counts['despiked_rows_written']} row(s) written"
            )

        result = fluor_backfill.backfill(
            source_db, load_config(), out=out_db, in_place=in_place,
            allow_live=allow_live, sol=sol, on_scan=progress,
        )
    except fluor_backfill.BackfillRefused as exc:
        console.print(f"[red]Refused: {exc}[/red]")
        raise typer.Exit(code=2)

    console.print(
        f"[green]{result.scans} scan(s), {result.rows_written} row(s) written, "
        f"{result.rows_removed} replaced, {result.regions_without_mask} region(s) "
        f"without a mask; database {result.database}[/green]"
    )
    for scan_sol, target, scan, error in result.failed_scans:
        console.print(f"[yellow]  failed: {scan_sol:04d} {target} {scan}: {error}[/yellow]")
    if result.stopped:
        console.print(f"[red]Stopped early ({result.stopped}); the scans above are committed.[/red]")
        raise typer.Exit(code=2)
    raise typer.Exit(code=1 if result.failed_scans else 0)


@app.command("reclassify-targets")
def reclassify_targets_cmd(
    ctx: typer.Context,
    database: Optional[Path] = typer.Option(
        None, "--database", "-d",
        help="Database path (defaults to ./phase.db)"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show changes without writing"),
):
    """Re-run target classification on all scans.

    Updates the target_type column for every scan by re-applying
    classify_target_type(target, scan_name). Use this after updating
    classification rules in models/spectra.py.

    Examples:
        sherloc reclassify-targets
        sherloc reclassify-targets --dry-run
    """
    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)

    try:
        from sherloc_pipeline.database.connection import get_engine, get_session
        from sherloc_pipeline.database.models import ScanORM
        from sherloc_pipeline.models.spectra import classify_target_type

        db_path = database or Path("./phase.db")
        if not db_path.exists():
            console.print(f"[red]Database not found: {db_path}[/red]")
            raise typer.Exit(code=1)

        engine = get_engine(db_path)
        changed = 0
        total = 0

        with get_session(engine) as session:
            scans = session.query(ScanORM).all()
            total = len(scans)

            for scan_orm in scans:
                new_type = classify_target_type(scan_orm.target, scan_orm.scan_name)
                if scan_orm.target_type != new_type:
                    if not dry_run:
                        scan_orm.target_type = new_type
                    changed += 1

        if json_mode:
            import json as json_mod
            output = CLIResult(
                pipeline_version=_pipeline_version,
                command="reclassify-targets",
                result={
                    "changed": changed,
                    "total": total,
                    "dry_run": dry_run,
                },
            )
            print(json_mod.dumps(output.model_dump(), default=str))
        elif dry_run:
            console.print(f"[yellow]DRY RUN — {changed}/{total} scans would change[/yellow]")
        else:
            console.print(f"[green]Reclassified {changed}/{total} scans[/green]")

        sys.exit(0)

    except typer.Exit:
        raise
    except Exception as e:
        if json_mode:
            import json as json_mod
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json_mod.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Reclassify failed: {e}[/red]")
        sys.exit(1)


def _run_scan_reclassify(
    ctx: typer.Context,
    axis: str,
    command_name: str,
    database: Optional[Path],
    apply: bool,
    snapshot: Optional[Path],
    i_have_a_backup: bool,
) -> None:
    """Shared driver for the scan-classification reclassify commands.

    Re-derives one classification axis in place under one operational
    contract: dry-run by default, value-blind transition diff, single
    transaction, snapshot/backup gate before --apply, schema preflight, and a
    measurement-table no-mutation assertion. Value-blind: only names / counts /
    ids / error tokens are read or reported.
    """
    import os as _os

    json_mode = (ctx.obj or {}).get("json", False)
    if json_mode:
        import logging as _logging
        _logging.basicConfig(stream=sys.stderr)

    try:
        from sherloc_pipeline.database.connection import get_engine
        from sherloc_pipeline.services.scan_reclassification import (
            run_reclassification,
            ScanReclassificationError,
        )

        db_path = database or Path(_os.getenv("SHERLOC_DB", "./phase.db"))
        if not db_path.exists():
            console.print(f"[red]Database not found: {db_path}[/red]")
            raise typer.Exit(code=1)

        engine = get_engine(db_path)
        snap = Path(snapshot) if snapshot else None
        try:
            if apply:
                # engine.begin() owns the transaction: a measurement-mutation
                # assertion (or any error) rolls the whole run back.
                with engine.begin() as conn:
                    result = run_reclassification(
                        conn, [axis], apply=True, snapshot_path=snap,
                        db_path=db_path, have_backup=i_have_a_backup,
                    )
            else:
                with engine.connect() as conn:
                    result = run_reclassification(conn, [axis], apply=False)
        except ScanReclassificationError as exc:
            if json_mode:
                err = CLIError(
                    pipeline_version=_pipeline_version,
                    error_type=type(exc).__name__,
                    message=exc.message,
                    context=exc.context,
                    exit_code=exc.exit_code,
                )
                print(json.dumps(err.model_dump(), default=str), file=sys.stderr)
            else:
                console.print(f"\n[red]{exc.message}[/red]")
            sys.exit(exc.exit_code)

        plan = result.plans[axis]
        payload = {
            "axis": axis,
            "apply": apply,
            "dry_run": not apply,
            "total_scans": result.total_scans,
            "changed": plan.n_changed,
            "transitions": plan.transitions,
            "quarantined": len(plan.quarantined),
            "snapshot": result.snapshot_path,
        }
        if json_mode:
            output = CLIResult(
                pipeline_version=_pipeline_version,
                command=command_name,
                result=payload,
            )
            print(json.dumps(output.model_dump(), default=str))
        else:
            header = "APPLIED" if apply else "DRY RUN (use --apply to write)"
            color = "green" if apply else "yellow"
            console.print(
                f"[{color}]{header} — {plan.n_changed}/{result.total_scans} "
                f"scans change ({axis})[/{color}]"
            )
            for transition, count in sorted(plan.transitions.items()):
                console.print(f"  {transition}: {count}")
            if plan.quarantined:
                console.print(f"  quarantined (no guessed value): {len(plan.quarantined)}")
            if result.snapshot_path:
                console.print(f"  snapshot written: {result.snapshot_path}")

        sys.exit(0)

    except typer.Exit:
        raise
    except Exception as e:
        if json_mode:
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"\n[red]Reclassify failed: {e}[/red]")
        sys.exit(1)


_RECLASSIFY_DB_OPTION = typer.Option(
    None, "--database", "-d",
    help="Database path (default: $SHERLOC_DB or ./phase.db)",
)
_RECLASSIFY_APPLY_OPTION = typer.Option(
    False, "--apply",
    help="Write changes (default is a dry-run that only reports the diff).",
)
_RECLASSIFY_SNAPSHOT_OPTION = typer.Option(
    None, "--snapshot",
    help="Copy the DB to this path before --apply (required unless "
    "--i-have-a-backup is given).",
)
_RECLASSIFY_BACKUP_OPTION = typer.Option(
    False, "--i-have-a-backup",
    help="Assert an external backup exists, allowing --apply without --snapshot.",
)


@app.command("reclassify-scan-types")
def reclassify_scan_types_cmd(
    ctx: typer.Context,
    database: Optional[Path] = _RECLASSIFY_DB_OPTION,
    apply: bool = _RECLASSIFY_APPLY_OPTION,
    snapshot: Optional[Path] = _RECLASSIFY_SNAPSHOT_OPTION,
    i_have_a_backup: bool = _RECLASSIFY_BACKUP_OPTION,
):
    """Re-derive name-authoritative scan_type for every scan (in place).

    Defaults to a dry-run. Informative-unknown names are quarantined
    (scan_type left NULL) rather than guessed.

    Examples:
        sherloc reclassify-scan-types                       # dry-run diff
        sherloc reclassify-scan-types --apply --snapshot phase.db.bak
    """
    _run_scan_reclassify(
        ctx, "scan_type", "reclassify-scan-types",
        database, apply, snapshot, i_have_a_backup,
    )


@app.command("reclassify-scan-classes")
def reclassify_scan_classes_cmd(
    ctx: typer.Context,
    database: Optional[Path] = _RECLASSIFY_DB_OPTION,
    apply: bool = _RECLASSIFY_APPLY_OPTION,
    snapshot: Optional[Path] = _RECLASSIFY_SNAPSHOT_OPTION,
    i_have_a_backup: bool = _RECLASSIFY_BACKUP_OPTION,
):
    """Re-derive scan_class + lineage (parent_scan_id / source_scan_ids).

    Catches the bare trailing-underscore unions (detail_, line_) the historical
    backfill missed and (re)populates composite source_scan_ids. Defaults to a
    dry-run.
    """
    _run_scan_reclassify(
        ctx, "scan_class", "reclassify-scan-classes",
        database, apply, snapshot, i_have_a_backup,
    )


@app.command("reclassify-product-roles")
def reclassify_product_roles_cmd(
    ctx: typer.Context,
    database: Optional[Path] = _RECLASSIFY_DB_OPTION,
    apply: bool = _RECLASSIFY_APPLY_OPTION,
    snapshot: Optional[Path] = _RECLASSIFY_SNAPSHOT_OPTION,
    i_have_a_backup: bool = _RECLASSIFY_BACKUP_OPTION,
):
    """Assign multishot product_role (raw / canonical / alternate).

    Tags a recognized reduction (canonical=*_sum_active_median_dark,
    alternate=*_median_all) and its raw base scan, only when the raw sibling
    exists. Run after reclassify-scan-classes. Defaults to a dry-run.
    """
    _run_scan_reclassify(
        ctx, "product_role", "reclassify-product-roles",
        database, apply, snapshot, i_have_a_backup,
    )


@app.command("init")
def init_cmd(
    ctx: typer.Context,
    database: Optional[Path] = typer.Option(
        None, "--database", "-d",
        help="Database path (default: $SHERLOC_DB or ./phase.db; with --mode pds, "
             "$SHERLOC_PDS_DB or ./phase_pds.db)",
    ),
    mode: str = typer.Option(
        "empty", "--mode",
        help="pds | loupe | empty. Next-step guidance; pds also creates the PDS "
             "unique index and defaults the database to phase_pds.db",
    ),
    sherloc_home: Optional[Path] = typer.Option(
        None, "--sherloc-home",
        help="Base directory to scaffold (default: $SHERLOC_HOME or .)",
    ),
) -> None:
    """Bootstrap a SHERLOC working directory and database.

    Creates the SHERLOC_HOME directory tree (data/, outputs/,
    .cache/sherloc/), runs Alembic migrations against the target
    database (creating it if missing), validates the home directory
    is writable, and prints next-step guidance.

    Examples:
        sherloc init
        sherloc init --mode pds
        sherloc init --database ./phase.db --mode loupe
    """
    import os
    from sherloc_pipeline.database import init_database

    json_mode = (ctx.obj or {}).get("json", False)

    accepted_modes = {"pds", "loupe", "empty"}
    if mode not in accepted_modes:
        console.print(
            f"[red]--mode must be one of {sorted(accepted_modes)}, got '{mode}'[/red]"
        )
        raise typer.Exit(code=1)

    home_root = Path(
        sherloc_home or os.environ.get("SHERLOC_HOME") or "."
    ).resolve()

    if mode == "pds":
        # The database pds-ingest writes by default (#135: it no longer creates one).
        db_path = Path(
            database
            or os.environ.get("SHERLOC_PDS_DB")
            or os.environ.get("SHERLOC_PDS_DB_PATH")
            or (home_root / "phase_pds.db")
        )
    else:
        db_path = Path(
            database or os.environ.get("SHERLOC_DB") or (home_root / "phase.db")
        )

    subdirs = [
        home_root / "data",
        home_root / "outputs",
        home_root / ".cache" / "sherloc",
    ]

    try:
        home_root.mkdir(parents=True, exist_ok=True)
        for sub in subdirs:
            sub.mkdir(parents=True, exist_ok=True)

        # Writability probe — Alembic itself would fail later, but a
        # dedicated check produces a clearer error.
        probe = home_root / ".cache" / "sherloc" / ".sherloc-init-probe"
        try:
            probe.write_text("ok")
            probe.unlink()
        except OSError as exc:
            console.print(
                f"[red]SHERLOC_HOME is not writable: {home_root} ({exc})[/red]"
            )
            raise typer.Exit(code=1)

        init_database(db_path)
        if mode == "pds":
            # The PDS unique index is not a migration; PDS ingestion requires
            # it on an existing database and never adds it itself (#135).
            from sherloc_pipeline.database.connection import PDS_UNIQUE_INDEX_SQL, get_engine
            from sqlalchemy import text as _text

            _engine = get_engine(db_path)
            try:
                with _engine.begin() as _conn:
                    _conn.execute(_text(PDS_UNIQUE_INDEX_SQL))
            finally:
                _engine.dispose()

    except typer.Exit:
        raise
    except Exception as e:
        if json_mode:
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"[red]sherloc init failed: {e}[/red]")
        sys.exit(1)

    next_step_hints = {
        "pds": "sherloc pds-download --sol 921",
        "loupe": "sherloc ingest <path/to/loupe-export.zip>",
        "empty": "sherloc --help",
    }
    next_step = next_step_hints[mode]

    if json_mode:
        output = CLIResult(
            pipeline_version=_pipeline_version,
            command="init",
            result={
                "sherloc_home": str(home_root),
                "database": str(db_path),
                "mode": mode,
                "created": [str(p) for p in subdirs],
                "next_step": next_step,
            },
        )
        print(json.dumps(output.model_dump(), default=str))
    else:
        console.print(f"[green]Initialized SHERLOC_HOME at {home_root}[/green]")
        console.print(f"[green]Database ready at {db_path}[/green]")
        console.print(f"\nNext: [cyan]{next_step}[/cyan]")


@app.command("pds-download")
def pds_download_cmd(
    ctx: typer.Context,
    sol: Optional[int] = typer.Option(
        None, "--sol",
        help="Single sol number to download",
    ),
    sol_range: Optional[Tuple[int, int]] = typer.Option(
        None, "--sol-range",
        help="Sol range START END (inclusive)",
    ),
    auto: bool = typer.Option(
        False, "--auto",
        help="Download all sols available in the PDS inventory",
    ),
    output_dir: Optional[Path] = typer.Option(
        None, "--output-dir", "-o",
        help="PDS cache directory (default: config pds.cache_dir, ./pds)",
    ),
    force: bool = typer.Option(
        False, "--force", "-f",
        help="Re-download even if files exist locally",
    ),
) -> None:
    """Download SHERLOC processed products from the PDS Geosciences Node.

    Wraps the PDSDownloader. Requires the 'pds' install extra.

    Modes (mutually exclusive, exactly one required):

        --sol N            Download a single sol
        --sol-range S E    Download all sols in [S, E] (intersected with PDS inventory)
        --auto             Download all sols listed in the PDS inventory

    Examples:
        sherloc pds-download --sol 921
        sherloc pds-download --sol-range 100 1000
        sherloc pds-download --auto --output-dir ./data/pds
    """
    json_mode = (ctx.obj or {}).get("json", False)

    modes = sum([sol is not None, sol_range is not None, auto])
    if modes == 0:
        console.print("[red]Specify one of --sol, --sol-range, or --auto[/red]")
        raise typer.Exit(code=1)
    if modes > 1:
        console.print("[red]--sol, --sol-range, and --auto are mutually exclusive[/red]")
        raise typer.Exit(code=1)

    cache_dir = Path(output_dir) if output_dir else Path(get_config().pds.cache_dir)

    try:
        from sherloc_pipeline.services.pds_ingestion import PDSDownloader
    except ImportError as exc:
        console.print(
            r"[red]PDS extras not installed. "
            r"Install with: pip install 'sherloc-pipeline\[pds]'[/red]"
        )
        if json_mode:
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type="ImportError",
                message=str(exc),
                exit_code=1,
            )
            print(json.dumps(err.model_dump(), default=str), file=sys.stderr)
        raise typer.Exit(code=1)

    try:
        with PDSDownloader(cache_dir=cache_dir) as downloader:
            # Probe httpx early so a missing extra surfaces before we
            # spin a Progress UI.
            try:
                _ = downloader.client
            except ImportError as exc:
                from rich.markup import escape
                console.print(f"[red]{escape(str(exc))}[/red]")
                raise typer.Exit(code=1)

            if sol is not None:
                sol_numbers: List[int] = [sol]
            elif sol_range is not None:
                start, end = sol_range
                if start > end:
                    console.print(
                        f"[red]Invalid range: start ({start}) > end ({end})[/red]"
                    )
                    raise typer.Exit(code=1)
                available = downloader.discover_available_sols()
                sol_numbers = [s for s in available if start <= s <= end]
                if not sol_numbers:
                    console.print(
                        f"[yellow]No sols in PDS inventory match range {start}-{end}[/yellow]"
                    )
                    raise typer.Exit(code=0)
            else:  # auto
                sol_numbers = downloader.discover_available_sols()
                if not sol_numbers:
                    console.print("[yellow]No sols found in PDS inventory[/yellow]")
                    raise typer.Exit(code=0)

            console.print(
                f"[bold]PDS Download[/bold] — {len(sol_numbers)} sol(s) → {cache_dir}"
            )
            if force:
                console.print("[yellow]FORCE — re-downloading existing files[/yellow]")

            t0 = time.monotonic()
            total_downloaded = 0
            total_skipped = 0
            total_errors = 0

            for s in sol_numbers:
                result = downloader.download_sol(s, force=force)
                total_downloaded += result.n_downloaded
                total_skipped += result.n_skipped
                total_errors += len(result.errors)
                console.print(
                    f"  sol {s}: downloaded={result.n_downloaded} "
                    f"skipped={result.n_skipped} errors={len(result.errors)}"
                )

            elapsed = time.monotonic() - t0

    except typer.Exit:
        raise
    except Exception as e:
        if json_mode:
            err = CLIError(
                pipeline_version=_pipeline_version,
                error_type=type(e).__name__,
                message=str(e),
                exit_code=1,
            )
            print(json.dumps(err.model_dump(), default=str), file=sys.stderr)
        else:
            console.print(f"[red]sherloc pds-download failed: {e}[/red]")
        sys.exit(1)

    if json_mode:
        output = CLIResult(
            pipeline_version=_pipeline_version,
            command="pds-download",
            result={
                "sols": sol_numbers,
                "output_dir": str(cache_dir),
                "downloaded": total_downloaded,
                "skipped": total_skipped,
                "errors": total_errors,
                "elapsed_seconds": round(elapsed, 3),
            },
        )
        print(json.dumps(output.model_dump(), default=str))
    else:
        console.print(
            f"\n[bold]Total:[/bold] {total_downloaded} downloaded, "
            f"{total_skipped} skipped, {total_errors} errors "
            f"in {elapsed:.1f}s"
        )

    if total_errors > 0:
        sys.exit(1)


@app.command("serve")
def serve(
    ctx: typer.Context,
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8002, help="Bind port"),
    database: Optional[Path] = typer.Option(None, help="Database path"),
    reload: bool = typer.Option(False, help="Auto-reload on code changes"),
) -> None:
    """Start the SHERLOC web interface."""
    try:
        import uvicorn
        from sherloc_pipeline.web.app import create_app
    except ImportError:
        console.print(
            "[red]Web extras not installed. Install with: pip install sherloc-pipeline[web][/red]"
        )
        sys.exit(1)

    console.print(f"Starting SHERLOC Web API on {host}:{port}")
    if database:
        console.print(f"Database: {database}")

    web_app = create_app(database_path=database)
    uvicorn.run(web_app, host=host, port=port, reload=reload)


def main():
    """Entry point for the sherloc CLI."""
    app()


if __name__ == "__main__":
    main()
