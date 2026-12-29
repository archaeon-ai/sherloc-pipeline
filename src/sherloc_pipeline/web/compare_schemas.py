"""Strict selection and recipe inputs for read-only comparison requests."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field

from sherloc_pipeline.models.comparison import SHA, Key, Record

RowKey = Annotated[Key, Field(max_length=48)]
Index = Annotated[int, Field(ge=0, le=2**31 - 1)]


class PointSource(Record):
    kind: Literal["point"]
    id: UUID = Field(strict=False)
    point_index: Index


class Recipe(Record):
    region: Literal["R1"]
    despike_method: Literal["none", "ml"]
    level: Literal["norm"]


class RowRequest(Record):
    row_id: RowKey
    revision: Index
    source: PointSource
    recipe: Recipe
    expected_source_digest: SHA | None = None
