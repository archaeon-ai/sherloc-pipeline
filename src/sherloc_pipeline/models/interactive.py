"""Validated inputs and results shared by interactive spectrum calculations."""

from typing import Any, List, Literal, Optional

from pydantic import BaseModel, Field, StrictInt, ValidationInfo, field_validator

API_SCHEMA_VERSION = "1.0.0"


class BaselineParamsSchema(BaseModel):
    """Baseline correction parameters."""

    method: str = Field(default="aspls", description="Baseline algorithm.")
    lam: float = Field(default=1_000_000.0, description="Smoothness parameter.")
    max_iter: int = Field(default=10, ge=1, le=50, description="Maximum iterations.")
    wavenumber_range: Optional[List[float]] = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="Optional baseline fit/subtraction ROI [lo, hi] in cm-1.",
    )

    @field_validator("wavenumber_range")
    @classmethod
    def validate_wavenumber_range(cls, value: Optional[List[float]]) -> Optional[List[float]]:
        if value is not None and value[0] >= value[1]:
            raise ValueError("wavenumber_range must be in ascending order")
        return value


class FitParamsSchema(BaseModel):
    """Peak fitting parameters."""

    domain: Literal["minerals", "organics", "hydration", "fluorescence"] = Field(
        default="minerals", description="Fitting domain."
    )
    wavenumber_range: List[float] = Field(
        default=[700.0, 1200.0], description="Fit ROI [lo, hi] in cm-1."
    )
    max_peaks: int = Field(default=5, ge=1, le=20, description="Max Gaussian components.")
    min_snr: float = Field(default=3.0, ge=0, description="Minimum peak SNR.")
    fwhm_bounds: List[float] = Field(
        default=[22.0, 90.0], description="FWHM bounds [min, max] in cm-1."
    )
    model_selection: Literal["f-test", "aicc"] = Field(
        default="aicc", description="Model selection method."
    )


class ProcessingParamsSchema(BaseModel):
    """Full processing chain parameters."""

    baseline: Optional[BaselineParamsSchema] = None
    fitting: Optional[FitParamsSchema] = None


class BaselineRequest(BaseModel):
    wavenumber: List[float]
    intensity: List[float]
    params: Optional[BaselineParamsSchema] = None


class BaselineResponse(BaseModel):
    schema_version: str = API_SCHEMA_VERSION
    raw: List[float]
    baseline: List[float]
    corrected: List[float]
    wavenumber: List[float]
    params_used: BaselineParamsSchema


class DespikeParamsSchema(BaseModel):
    """Despiking parameters exposed to the web API."""

    window_size: int = Field(default=7, ge=3, le=15, description="Rolling window size (odd).")
    zscore_threshold: float = Field(
        default=6.0, ge=2.0, le=10.0, description="Robust z-score threshold."
    )
    max_iterations: int = Field(default=1, ge=1, le=5, description="Despiking passes.")
    sulfate_guard: bool = Field(default=True, description="Enable sulfate guard protection.")

    @field_validator("window_size")
    @classmethod
    def must_be_odd(cls, v: int) -> int:
        if v % 2 == 0:
            raise ValueError("window_size must be odd")
        return v


class DespikeRequest(BaseModel):
    wavenumber: List[float]
    intensity: List[float]
    params: Optional[DespikeParamsSchema] = None


class DespikeResponse(BaseModel):
    schema_version: str = API_SCHEMA_VERSION
    despiked: List[float]
    spike_mask: List[bool]
    n_spikes: int
    params_used: DespikeParamsSchema


class BackgroundRequest(BaseModel):
    wavenumber: List[float]
    intensity: List[float]
    bg_type: Literal["as", "fs"]
    scale: Any = Field(default="auto", description="Scale factor or 'auto'.")
    scan_ppp: int = Field(default=900, ge=1, description="Scan pulses per point.")

    @field_validator("scale")
    @classmethod
    def validate_scale(cls, v: Any) -> Any:
        if isinstance(v, str):
            if v != "auto":
                raise ValueError("scale must be 'auto' or a numeric value")
            return v
        if isinstance(v, (int, float)):
            if v <= 0:
                raise ValueError("scale must be positive")
            return float(v)
        raise ValueError("scale must be 'auto' or a numeric value")


class BackgroundResponse(BaseModel):
    schema_version: str = API_SCHEMA_VERSION
    subtracted: List[float]
    background_scaled: List[float]
    scale_used: float
    bg_type: Literal["as", "fs"]


class FitRequest(BaseModel):
    wavenumber: List[float]
    intensity: List[float]
    params: Optional[ProcessingParamsSchema] = None
    # Hydration only: the fit input before the Workbench's baseline step, read by the
    # rising-baseline rule. Omit it when ``intensity`` has no baseline subtracted.
    unbaselined_intensity: Optional[List[float]] = None
    # Zero-based positions on the submitted axis. [] means screened, none excluded.
    hydration_masked_positions: Optional[List[StrictInt]] = None

    @field_validator("hydration_masked_positions")
    @classmethod
    def validate_positions(cls, positions, info: ValidationInfo):
        if positions:
            size = len(info.data.get("wavenumber", []))
            if positions != sorted(set(positions)) or positions[0] < 0 or positions[-1] >= size:
                raise ValueError("Hydration mask positions must be distinct, increasing indices into wavenumber")
        return positions


class PeakDTO(BaseModel):
    center_cm1: Optional[float] = None
    center_uncertainty: Optional[float] = None
    amplitude: float
    amplitude_uncertainty: Optional[float] = None
    fwhm_cm1: Optional[float] = None
    fwhm_uncertainty: Optional[float] = None
    area: Optional[float] = None
    snr: Optional[float] = None
    fit_quality: Optional[float] = None
    mineral_assignment: Optional[str] = None
    assignment_confidence: Optional[float] = None
    fit_modality: str = "minerals"
    sharpness_ratio: Optional[float] = None
    pass_sharpness: Optional[bool] = None
    # Tri-state display label set by services.quality.classify_fit_quality.
    # Workbench Peak Results "Quality" column renders this. None only when a
    # caller bypasses classifier population (no current production path).
    quality: Optional[Literal["pass", "review", "fail"]] = None


class FitProvenance(BaseModel):
    params_used: ProcessingParamsSchema
    calibration_version: Optional[str] = None
    config_hash: Optional[str] = None
    wavenumber_unit: str = "cm-1"
    intensity_unit: Optional[str] = None


class RisingBaselineCheckDTO(BaseModel):
    """The rising-baseline rule (core.rising_baseline) at one point."""

    status: Literal["flagged", "not_flagged", "not_computed", "off"]
    rise_rel: Optional[float] = None
    rise_noise: Optional[float] = None
    b_lowA: Optional[float] = None
    rr_cut: float
    rise_noise_min: float
    note: str = ""


class BatchGateDTO(BaseModel):
    """One point-level batch gate: its value, threshold and result.

    ``comparison`` is how the value must compare with the threshold to pass: ``">="`` (at
    least) or ``">"`` (must exceed). ``note`` says why there is no value, when there is none.
    """

    name: str
    value: Optional[float] = None
    threshold: float
    comparison: Literal[">=", ">"] = ">="
    passes: bool
    note: str = ""


class BandBatchCheckDTO(BaseModel):
    """One fitted band (same order as ``FitResponse.peaks``): would the batch store it?"""

    center_cm1: Optional[float] = None
    kept: bool
    reasons: List[str] = Field(default_factory=list)
    fitted_channels: Optional[BatchGateDTO] = None
    height_over_error: Optional[BatchGateDTO] = None


class HydrationBatchCheckDTO(BaseModel):
    """What the batch's hydration rules would do with this fit. The fit itself is unchanged."""

    outcome: Literal["not_assessed", "not_fitted", "not_measured", "no_band", "stored"]
    screening_note: Optional[str] = None
    summary: str
    rising_baseline: RisingBaselineCheckDTO
    prefit_snr: BatchGateDTO
    r2: BatchGateDTO
    r2_storage_floor: BatchGateDTO
    bands: List[BandBatchCheckDTO]
    setting_differences: List[str] = Field(default_factory=list)
    input_note: str
    store_note: str


class FitResponse(BaseModel):
    schema_version: str = API_SCHEMA_VERSION
    peaks: List[PeakDTO]
    n_peaks: int
    r_squared: Optional[float] = None
    model_selection_method: str = "aicc"
    residual: List[float]
    baseline: List[float]
    corrected: List[float]
    wavenumber: List[float]
    provenance: FitProvenance
    # Hydration fits only.
    hydration_batch_check: Optional[HydrationBatchCheckDTO] = None
