"""Strict selection and recipe inputs for read-only comparison requests."""

import math
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, computed_field, model_validator

from sherloc_pipeline.models.comparison import (
    ARTWORK,
    SHA,
    FigureOptions,
    Key,
    PeakMatch,
    Pos,
    Record,
)
from sherloc_pipeline.models.interactive import (
    BaselineParamsSchema,
    DespikeParamsSchema,
    FitParamsSchema,
)

RowKey = Annotated[Key, Field(max_length=48)]
Index = Annotated[int, Field(ge=0, le=2**31 - 1)]


class ReferenceSource(Record):
    kind: Literal["reference"]
    release_id: SHA
    trace_revision_id: SHA


class PointSource(Record):
    kind: Literal["point"]
    id: UUID = Field(strict=False)
    point_index: Index


class Average(Record):
    method: Literal["mean", "median", "trim_mean"]
    trim_pct: float | None = Field(default=None, ge=0, le=0.49)

    @model_validator(mode="after")
    def check_trim(self):
        if self.method != "trim_mean" and self.trim_pct is not None:
            raise ValueError("Only a trimmed mean accepts a trim fraction")
        return self


class ScanSource(Record):
    kind: Literal["scan"]
    id: UUID = Field(strict=False)
    average: Average


class SubsetSource(Record):
    kind: Literal["subset"]
    id: UUID = Field(strict=False)
    point_indices: list[Index] = Field(min_length=1, max_length=16_384)
    average: Average

    @model_validator(mode="after")
    def unique_indices(self):
        if len(set(self.point_indices)) != len(self.point_indices):
            raise ValueError("Point indices must be unique")
        return self


class WholeScan(Record):
    id: UUID = Field(strict=False)


class AllPoints(Record):
    kind: Literal["group"]
    option: Literal["all_points"]
    members: list[WholeScan] = Field(min_length=2, max_length=64)
    average: Average


class ScanAverages(Record):
    kind: Literal["group"]
    option: Literal["scan_averages"]
    members: list[ScanSource] = Field(min_length=2, max_length=64)


GroupSource = Annotated[AllPoints | ScanAverages, Field(discriminator="option")]


class Background(Record):
    bg_type: Literal["as", "fs"]
    scale: Literal["auto"] | Annotated[float, Field(ge=0.1, le=5, multiple_of=0.05)]


class Despike(DespikeParamsSchema, Record):
    @model_validator(mode="after")
    def threshold_step(self):
        if not (2 * self.zscore_threshold).is_integer():
            raise ValueError("Choose a threshold in steps of 0.5")
        return self


class Baseline(BaselineParamsSchema, Record):
    @model_validator(mode="after")
    def workbench_range(self):
        if self.method != "aspls" or not 1e4 <= self.lam <= 1e8:
            raise ValueError("Use asPLS with smoothness from 10⁴ to 10⁸")
        step = 10 * math.log10(self.lam)
        if not math.isclose(step, round(step), abs_tol=1e-9):
            raise ValueError("Choose smoothness in steps of 0.1 in log base 10")
        return self


class Fitting(FitParamsSchema, Record):
    """Require an explicit Workbench profile. No comparison-specific fitter defaults."""

    @model_validator(mode="after")
    def interactive_limits(self):
        if self.model_fields_set != set(type(self).model_fields):
            raise ValueError("Supply all interactive fit settings")
        if len(self.wavenumber_range) != 2 or self.wavenumber_range[0] >= self.wavenumber_range[1]:
            raise ValueError("Use ordered fit bounds")
        if len(self.fwhm_bounds) != 2 or not 0 < self.fwhm_bounds[0] < self.fwhm_bounds[1]:
            raise ValueError("Use increasing positive width bounds")
        if (
            not 1 <= self.max_peaks <= 10
            or not 1 <= self.min_snr <= 20
            or not (2 * self.min_snr).is_integer()
        ):
            raise ValueError("Choose 1 to 10 peaks and a minimum SNR of 1 to 20 in steps of 0.5")
        if self.domain in ("hydration", "fluorescence") and self.model_selection != "aicc":
            raise ValueError("Hydration and fluorescence require AICc")
        return self


class Recipe(Record):
    region: Literal["R1", "R123"]
    despike_method: Literal["none", "ml", "modz"]
    despike_params: Despike | None = None
    level: Literal["norm", "base", "bkg_base", "supplied"]
    background: Background | None = None
    baseline: Baseline | None = None
    fitting: Fitting | None = None

    @model_validator(mode="after")
    def ordered_steps(self):
        if self.fitting and (self.region == "R123") != (self.fitting.domain == "fluorescence"):
            raise ValueError("Fit domain does not match the spectral quantity")
        if (self.despike_method == "modz") != (self.despike_params is not None):
            raise ValueError("Only modz takes live despike settings")
        if self.region != "R1" and self.despike_method == "modz":
            raise ValueError("modz requires R1")
        if (self.level == "bkg_base") != (self.background is not None):
            raise ValueError("The background must match the selected level")
        if (self.level in ("base", "bkg_base")) != (self.baseline is not None):
            raise ValueError("The baseline must match the selected level")
        if self.region != "R1" and self.baseline and self.baseline.wavenumber_range:
            raise ValueError("Current zoom requires R1")
        return self

    def starting_recipe(self):
        return Recipe(
            region=self.region,
            level="norm",
            despike_method="ml" if self.despike_method == "ml" else "none",
        )


class RowRequest(Record):
    row_id: RowKey
    revision: Index
    source: PointSource | ScanSource | SubsetSource | GroupSource | ReferenceSource = Field(
        discriminator="kind"
    )
    recipe: Recipe
    expected_source_digest: SHA | None = None
    expected_native_digest: SHA | None = None
    expected_input_digest: SHA | None = None
    membership_reviewed: bool = False

    @model_validator(mode="after")
    def check_members(self):
        if self.source.kind == "reference":
            if (
                self.recipe.despike_method != "none"
                or self.recipe.fitting
                or self.recipe.background
                or self.recipe.level == "bkg_base"
            ):
                raise ValueError(
                    "Only documented laboratory processing is available for references"
                )
        elif self.recipe.level == "supplied":
            raise ValueError("As supplied is a reference level")
        if bool(self.expected_input_digest) != bool(self.recipe.fitting):
            raise ValueError("A fit, and only a fit, names the digest of its processed input")
        if self.source.kind == "group":
            members = self.source.members
            if len({s.id for s in members}) != len(members):
                raise ValueError("Choose each scan only once")
        elif self.membership_reviewed:
            raise ValueError("Only a group has scan membership")
        return self


class VerifiedRow(Record):
    request: RowRequest
    result_digest: SHA


class DisplaySettings(Record):
    options: FigureOptions = Field(default_factory=FigureOptions)

    @computed_field
    @property
    def artwork(self) -> dict:
        return ARTWORK

    mode: Literal["stack", "overlay"] = "stack"
    manual_offsets: dict[RowKey, float] = Field(default_factory=dict, max_length=32)
    manual_scales: dict[RowKey, Pos] = Field(default_factory=dict, max_length=32)
    peak_match: PeakMatch | None = None
    active_id: RowKey
    keep_own_settings: list[RowKey] = Field(default_factory=list, max_length=32)
    x_limits: list[float] | None = Field(default=None, min_length=2, max_length=2)
    palette_slots: dict[RowKey, Annotated[int, Field(ge=0, lt=32)]] | None = None


class FigureOutput(Record):
    format: Literal["png", "svg", "pdf", "eps", "tiff"]
    dpi: int | None = Field(default=None, ge=72, le=1200)

    @model_validator(mode="after")
    def check_density(self):
        if (self.format in ("png", "tiff")) != (self.dpi is not None):
            raise ValueError("Specify a density for each raster and omit it for vectors")
        return self


class ExportRequest(Record):
    mode: Literal["proof", "download"]
    revision: Index
    rows: list[VerifiedRow] = Field(min_length=1, max_length=32)
    display: DisplaySettings
    outputs: list[FigureOutput] = Field(min_length=1, max_length=5)
    expected_proof_digest: SHA | None = None

    @model_validator(mode="after")
    def validate_export(self):
        if len({f.format for f in self.outputs}) != len(self.outputs):
            raise ValueError("Choose each figure format once")
        ids = [r.request.row_id for r in self.rows]
        if len(set(ids)) != len(ids) or self.display.active_id not in ids:
            raise ValueError("Each row must have a unique ID and the active ID must be present")
        if len({row.request.recipe.region for row in self.rows}) != 1:
            raise ValueError("Choose one spectral quantity")
        if (self.display.manual_offsets.keys() | self.display.manual_scales.keys()) - set(ids):
            raise ValueError("Unknown display row")
        options = self.display.options
        if options.styles.keys() - set(ids):
            raise ValueError("Unknown style row")
        if options.reverse_x and self.rows[0].request.recipe.region != "R1":
            raise ValueError("Reverse X is available only for Raman shift")
        if self.display.x_limits and (
            options.x_axis.minimum is not None or options.x_axis.maximum is not None
        ):
            raise ValueError("Use one set of horizontal limits")
        match = self.display.peak_match
        if match:
            if self.display.manual_scales:
                raise ValueError("Reset scale before using a manual factor")
            if len(ids) < 2 or match.anchor_id not in ids or match.participants != ids:
                raise ValueError("Include every row in the peak comparison")
            if match.interval[0] >= match.interval[1]:
                raise ValueError("Order the peak interval from minimum to maximum")
        protected = self.display.keep_own_settings
        samples = {r.request.row_id for r in self.rows if r.request.source.kind != "reference"}
        if len(set(protected)) != len(protected) or not set(protected) <= samples:
            raise ValueError("Unknown or repeated protected row")
        if self.display.x_limits and self.display.x_limits[0] >= self.display.x_limits[1]:
            raise ValueError("Order the horizontal bounds from minimum to maximum")
        slots = self.display.palette_slots
        if slots is not None and (set(slots) != set(ids) or len(set(slots.values())) != len(ids)):
            raise ValueError("Each displayed row needs a distinct palette slot")
        if any(not r.request.expected_source_digest for r in self.rows):
            raise ValueError("A source digest is required for every row")
        if (self.mode == "download") != bool(self.expected_proof_digest):
            raise ValueError("Only a download requires the reviewed proof digest")
        return self
