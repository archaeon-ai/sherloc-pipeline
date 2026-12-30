"""Typed evidence that an approved reference release can disclose for comparison."""

from pydantic import Field

from sherloc_pipeline.models.references import Digest, ReferenceModel


class Resolution(ReferenceModel):
    value: float = Field(gt=0, allow_inf_nan=False)
    unit: str
    evidence: str


class ComparisonEvidence(ReferenceModel):
    """Disclosed fields for one approved comparison trace."""

    numeric_export: bool
    synthetic: bool = False
    citation_export: bool
    institution: str | None = None
    formula: str | None = None
    acquisition: str | None = None
    processing_field: str | None = None
    y_evidence: str | None = None
    resolution: Resolution | None = None
    parse_notes: list[str] = Field(default_factory=list)
    saturated: bool | None = None
    quality_evidence: str | None = None
    break_before: list[int] = Field(default_factory=list)
    normalization_basis: str | None = None
    normalization_evidence: str | None = None
    baseline_removed: bool | None = None
    baseline_evidence: str | None = None
    strictly_increasing: bool = False


class ComparisonApproval(ComparisonEvidence):
    """A release producer's explicit, trace-specific data and citation permissions.

    The catalog's existing serving decision remains necessary. Neither a known
    license nor a permitted read supplies these additional permissions.
    """

    release_id: Digest
    trace_revision_id: Digest
    subset_id: Digest
    serving_policy_version: Digest
