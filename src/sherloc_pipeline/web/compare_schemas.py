"""Strict selection and recipe inputs for read-only comparison requests."""

import math
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, model_validator

from sherloc_pipeline.models.comparison import SHA, Key, Record
from sherloc_pipeline.models.interactive import BaselineParamsSchema, DespikeParamsSchema

RowKey = Annotated[Key, Field(max_length=48)]
Index = Annotated[int, Field(ge=0, le=2**31 - 1)]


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


class Recipe(Record):
    region: Literal["R1", "R123"]
    despike_method: Literal["none", "ml", "modz"]
    despike_params: Despike | None = None
    level: Literal["norm", "base", "bkg_base"]
    background: Background | None = None
    baseline: Baseline | None = None

    @model_validator(mode="after")
    def ordered_steps(self):
        if (self.despike_method == "modz") != (self.despike_params is not None):
            raise ValueError("Only modz takes live despike settings")
        if self.region != "R1" and self.despike_method == "modz":
            raise ValueError("modz requires R1")
        if (self.level == "bkg_base") != (self.background is not None):
            raise ValueError("The background must match the selected level")
        if (self.level != "norm") != (self.baseline is not None):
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
    source: PointSource | ScanSource | SubsetSource | GroupSource = Field(discriminator="kind")
    recipe: Recipe
    expected_source_digest: SHA | None = None
    expected_native_digest: SHA | None = None
    membership_reviewed: bool = False

    @model_validator(mode="after")
    def check_members(self):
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
    active_id: RowKey
    keep_own_settings: list[RowKey] = Field(default_factory=list, max_length=32)
    x_limits: list[float] | None = Field(default=None, min_length=2, max_length=2)
    palette_slots: dict[RowKey, Annotated[int, Field(ge=0, lt=32)]] | None = None


class FigureOutput(Record):
    format: Literal["svg"]


class ExportRequest(Record):
    mode: Literal["proof", "download"]
    revision: Index
    rows: list[VerifiedRow] = Field(min_length=1, max_length=32)
    display: DisplaySettings
    outputs: list[FigureOutput] = Field(min_length=1, max_length=1)
    expected_proof_digest: SHA | None = None

    @model_validator(mode="after")
    def validate_export(self):
        ids = [r.request.row_id for r in self.rows]
        if len(set(ids)) != len(ids) or self.display.active_id not in ids:
            raise ValueError("Each row must have a unique ID and the active ID must be present")
        if len({row.request.recipe.region for row in self.rows}) != 1:
            raise ValueError("Choose one spectral quantity")
        protected = self.display.keep_own_settings
        if len(set(protected)) != len(protected) or not set(protected) <= set(ids):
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
