"""Tier-aware reference serving checks; shared by web adapters and services."""

import json
import math
import re
import unicodedata
from collections.abc import Callable

from sherloc_pipeline.database.reference_models import (
    ReferenceFileORM,
    ReferenceReleaseORM,
    ReferenceTemplateORM,
    ReferenceTraceORM,
)
from sherloc_pipeline.models.feature_policy import FeaturePolicy
from sherloc_pipeline.models.reference_comparison import ComparisonApproval
from sherloc_pipeline.models.references import (
    ReferenceTrace,
    known_rights,
    trace_key,
)


def can_serve_trace(
    trace: ReferenceTraceORM,
    release: ReferenceReleaseORM,
    policy: FeaturePolicy,
    tier: str,
) -> bool:
    refs = policy.references
    if (
        tier != "team"
        or refs.mode == "off"
        or release.status != "ready"
        or refs.release_id != release.release_id
        or trace.release_id != release.release_id
        or refs.serving_policy_version != release.serving_policy_sha256
        or not trace.rights_known
        or trace.serving_status != "approved"
        or "team" not in trace.permitted_tiers
        or refs.mode == "allowlist"
        and trace.trace_revision_id not in refs.allowed_trace_ids
    ):
        return False
    try:
        return known_rights(ReferenceTrace.model_validate(trace.metadata_json))
    except ValueError:
        return False


def can_serve_template(
    template: ReferenceTemplateORM,
    members: list[ReferenceTraceORM],
    release: ReferenceReleaseORM,
    policy: FeaturePolicy,
    tier: str,
    trace_check: Callable[..., bool] = can_serve_trace,
) -> bool:
    return (
        template.release_id == release.release_id
        and "team" in template.permitted_tiers
        and bool(members)
        and [member.trace_revision_id for member in members] == template.member_trace_ids
        and all(trace_check(member, release, policy, tier) for member in members)
    )


def comparison_access(
    row: ReferenceTraceORM,
    release: ReferenceReleaseORM,
    policy: FeaturePolicy,
    tier: str,
    approval: ComparisonApproval | None,
) -> bool:
    """Apply both permissions and scientific eligibility before exposing a result."""
    if (
        not policy.comparison_enabled
        or not isinstance(approval, ComparisonApproval)
        or approval.release_id != release.release_id
        or approval.trace_revision_id != row.trace_revision_id
        or approval.subset_id != policy.references.subset_id
        or approval.serving_policy_version != release.serving_policy_sha256
        or approval.numeric_export is not True
        or approval.citation_export is not True
        or approval.saturated is True
        or row.exclusions
        or not can_serve_trace(row, release, policy, tier)
    ):
        return False
    trace = ReferenceTrace.model_validate(row.metadata_json)
    return bool(
        trace.trace_index == row.trace_index
        and trace.column_role in ("source_mean", "measurement")
        and not trace.qa_flags
        and not trace.qa_evidence.get("saturated")
        and (trace.excitation_value is None or math.isfinite(trace.excitation_value))
        and (trace.modality, trace.x_quantity, trace.x_unit)
        in {("raman", "raman_shift", "cm-1"), ("fluorescence", "wavelength", "nm")}
        and trace.x_evidence
        and trace.x_evidence.strip()
        and ((trace.citation_text or "").strip() or (trace.citation_doi or "").strip())
        and approval.break_before == sorted(set(approval.break_before))
        and all(0 < i < row.point_count for i in approval.break_before)
    )


def comparison_levels(trace: ReferenceTrace, approval: ComparisonApproval, count: int) -> list[str]:
    """Expose only levels supported by the declared starting basis and native sampling."""
    levels = ["supplied"]
    if (
        trace.source_processing_state == "baseline_corrected"
        or approval.baseline_removed is True
        or not (approval.normalization_basis or "").strip()
        or not (approval.normalization_evidence or "").strip()
    ):
        return levels
    levels.append("norm")
    if (
        trace.modality == "raman"
        and approval.baseline_removed is False
        and approval.strictly_increasing
        and count >= 3
        and not approval.break_before
        and (approval.baseline_evidence or "").strip()
    ):
        levels.append("base")
    return levels


def names_local_path(text: str) -> bool:
    """Whether a path starts at the beginning of the text, after a space or after punctuation
    that opens something. A slash inside a unit or between two words is no path."""
    for found in re.finditer(r"~?/[^\s]|\.{1,2}/", text):
        before = text[found.start() - 1] if found.start() else " "
        if (
            before.isspace()
            or before in ":=,;|<\"'`"
            or unicodedata.category(before) in ("Ps", "Pi", "Pf")
        ):
            return True
    return False


def safe_projection(value) -> bool:
    """Keep locators and local paths out of both the search result and its citation."""
    if isinstance(value, dict):
        return all(safe_projection(item) for item in value.values())
    if isinstance(value, list):
        return all(safe_projection(item) for item in value)
    if not isinstance(value, str):
        return True
    if len(value) > 8192 or not value.isprintable() or "\\" in value:
        return False
    # A DOI link in approved citation text is a publication identifier.
    # It stays plain text and is never followed by the service.
    value = re.sub(r"https://doi[.]org/10[.][0-9]{4,9}/[-._;()/:a-z0-9]+", "DOI", value, flags=re.I)
    return not names_local_path(value) and not re.search(
        r"file:|s3:|r2:|sherloc-references/sha256/", value, re.I
    )


def comparison_metadata(
    row: ReferenceTraceORM, file: ReferenceFileORM, approval: ComparisonApproval
) -> dict | None:
    """Project selected fields for an authorized trace. Never merge file metadata."""
    if (
        file.release_id != row.release_id
        or file.file_revision_id != row.file_revision_id
        or row.source_key != trace_key(file.record_id, file.file_id, row.trace_index)
    ):
        return None
    trace = ReferenceTrace.model_validate(row.metadata_json)
    data = {
        "release_id": row.release_id,
        "file_revision_id": file.file_revision_id,
        "trace_revision_id": row.trace_revision_id,
        "record_id": file.record_id,
        "file_id": file.file_id,
        "trace_index": row.trace_index,
        "source_sha256": file.raw_sha256,
        "axis_sha256": row.axis_sha256,
        "intensity_sha256": row.intensity_sha256,
        "point_count": row.point_count,
        "source_label": trace.source_label,
        "sample_name": trace.species_name or trace.source_label,
        "instrument": trace.instrument,
        "sample_form": trace.sample_form,
        "column_role": trace.column_role,
        "modality": trace.modality,
        "x_quantity": trace.x_quantity,
        "x_unit": trace.x_unit,
        "x_evidence": trace.x_evidence,
        "y_unit": trace.y_unit,
        "excitation_value": trace.excitation_value,
        "excitation_unit": trace.excitation_unit,
        "excitation_evidence": trace.excitation_evidence,
        "source_processing": trace.source_processing,
        "source_processing_state": trace.source_processing_state,
        "source_processing_evidence": trace.source_processing_evidence,
        "qa_flags": trace.qa_flags,
        "citation_text": trace.citation_text,
        "citation_doi": trace.citation_doi,
        "citation_source": trace.citation_source,
        "license_identifier": trace.license_identifier,
        "license_text": trace.license_text,
        "license_source": trace.license_source,
        "rights_status": trace.rights_status,
        "available_levels": comparison_levels(trace, approval, row.point_count),
        "evidence": approval.model_dump(
            mode="json",
            exclude={"release_id", "trace_revision_id", "serving_policy_version", "subset_id"},
        ),
    }
    if not safe_projection(data) or len(json.dumps(data).encode()) > 65536:
        return None
    return data


def matches_reference(data: dict, filters: dict) -> bool:
    """Sample text is literal, including wildcard characters. Source IDs are exact."""

    def same(field, term):
        return not term or (data[field] or "").casefold() == term.casefold()

    q = filters["q"].casefold()
    return (
        same("instrument", filters["instrument"])
        and same("sample_form", filters["form"])
        and same("column_role", filters["role"])
        and same("modality", filters["modality"])
        and (
            not q
            or q in data["sample_name"].casefold()
            or q
            in {
                data["trace_revision_id"],
                data["record_id"].casefold(),
                data["file_id"].casefold(),
                f"{data['file_id']}:{data['trace_index']}".casefold(),
                trace_key(data["record_id"], data["file_id"], data["trace_index"]).casefold(),
            }
        )
    )
