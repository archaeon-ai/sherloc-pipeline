"""Strict selection and recipe inputs for read-only comparison requests."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, model_validator

from sherloc_pipeline.models.comparison import SHA, Key, Record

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


class Recipe(Record):
    region: Literal["R1"]
    despike_method: Literal["none", "ml"]
    level: Literal["norm"]


class RowRequest(Record):
    row_id: RowKey
    revision: Index
    source: PointSource | ScanSource | SubsetSource = Field(discriminator="kind")
    recipe: Recipe
    expected_source_digest: SHA | None = None


class VerifiedRow(Record):
    request: RowRequest
    result_digest: SHA


class DisplaySettings(Record):
    active_id: RowKey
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
        slots = self.display.palette_slots
        if slots is not None and (set(slots) != set(ids) or len(set(slots.values())) != len(ids)):
            raise ValueError("Each displayed row needs a distinct palette slot")
        if any(not r.request.expected_source_digest for r in self.rows):
            raise ValueError("A source digest is required for every row")
        if (self.mode == "download") != bool(self.expected_proof_digest):
            raise ValueError("Only a download requires the reviewed proof digest")
        return self
