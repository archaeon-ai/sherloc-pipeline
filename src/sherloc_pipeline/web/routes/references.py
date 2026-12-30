"""Authenticated, policy-filtered reference metadata and native traces."""

import base64
import json
import math
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from sqlalchemy import LargeBinary, String, cast, func, or_, select

from sherloc_pipeline.database.reference_models import (
    ReferenceFileORM,
    ReferenceReleaseORM,
    ReferenceTraceORM,
)
from sherloc_pipeline.models.references import Digest, ReferenceTrace
from sherloc_pipeline.runtime.worker import ExecutionFailed, WorkRejected, run_process
from sherloc_pipeline.services.reference_import import array_digest, digest, read_arrays
from sherloc_pipeline.services.reference_serving import (
    comparison_access,
    comparison_metadata,
    matches_reference,
)
from sherloc_pipeline.web.schemas import BaselineParamsSchema, ComparisonReference
from sherloc_pipeline.services.reference_store import MAX_OBJECT_BYTES, LocalReferenceStore
from sherloc_pipeline.web.reference_storage import R2ReferenceStore, can_serve_trace

router = APIRouter(prefix="/api/references", tags=["references"])

MAX_NATIVE_POINTS = 16384


def require_references(request):
    policy = request.app.state.feature_policy
    if request.app.state.access_mode != "internal" or policy.references.mode == "off":
        raise HTTPException(404, "References are disabled")
    return policy


def reject_query(request, allowed):
    if set(request.query_params) - allowed:
        raise HTTPException(422, "Unsupported query parameter")


def permitted_release(request, release_id):
    policy = require_references(request)
    if release_id != policy.references.release_id:
        raise HTTPException(404, "Reference release unavailable")
    release = request.state.db.get(ReferenceReleaseORM, release_id)
    if (
        release is None
        or release.status != "ready"
        or release.serving_policy_sha256 != policy.references.serving_policy_version
    ):
        raise HTTPException(404, "Reference release unavailable")
    return policy, release


def reference_store(request):
    require_references(request)
    injected = getattr(request.app.state, "reference_store", None)
    if injected is not None:
        return injected
    if request.app.state.feature_policy.references.storage_backend == "r2":
        return R2ReferenceStore("team")
    root = os.environ.get("SHERLOC_REFERENCE_OBJECT_ROOT")
    if not root:
        raise HTTPException(503, "Reference storage unavailable")
    return LocalReferenceStore(Path(root))


def trace_metadata(row):
    metadata = ReferenceTrace.model_validate(row.metadata_json).model_dump(mode="json")
    # Array keys are internal storage details; identities and provenance suffice.
    for key in ("x_key", "y_key"):
        metadata.pop(key)
    return {
        "trace_revision_id": row.trace_revision_id,
        "release_id": row.release_id,
        "axis_sha256": row.axis_sha256,
        "intensity_sha256": row.intensity_sha256,
        "point_count": row.point_count,
        "provenance": metadata,
    }


SEARCH_FIELDS = {"q", "instrument", "form", "role"}


def comparison_request(request, allowed, search=False):
    """Existing reference clients retain their original request and response shape."""
    params = request.query_params
    if not request.app.state.feature_policy.comparison_enabled or "comparison" not in params:
        reject_query(request, allowed)
        return False
    reject_query(request, allowed | {"comparison"} | (SEARCH_FIELDS if search else set()))
    if params["comparison"] != "1" or any(len(params.getlist(k)) != 1 for k in params):
        raise HTTPException(422, "Invalid comparison reference query")
    return True


def approvals(request):
    # A separate release producer supplies this projection. A catalog entry
    # with known rights alone gives no permission to export numerical data.
    source = getattr(request.app.state, "comparison_reference_approvals", None)
    if source is None:
        raise HTTPException(404, "Comparison references unavailable")
    return source


def within_limits(row, file):
    size = (file.metadata_json or {}).get("arrays_size")
    return (
        0 < row.point_count <= MAX_NATIVE_POINTS
        and type(size) is int
        and 0 < size <= MAX_OBJECT_BYTES
    )


def projected(row, file, policy, release, permissions):
    try:
        entry = permissions.get((release.release_id, row.trace_revision_id))
        if not comparison_access(row, release, policy, "team", entry):
            return None
        if not within_limits(row, file):
            raise HTTPException(422, "Reference admission limit exceeded")
        data = comparison_metadata(row, file, entry)
        if data is None:
            return None
        data["baseline_defaults"] = (
            BaselineParamsSchema().model_dump() if "base" in data["available_levels"] else None
        )
        return ComparisonReference.model_validate({**data, "source_digest": digest(data)})
    except (TypeError, ValueError):
        return None


def comparison_candidates(query, filters):
    """Narrow the catalog before paging. Recheck literal matches after authorization.

    SQLite lower() folds ASCII only. Keep non-ASCII candidates for the full
    casefold comparison, and never interpret the search term as a LIKE pattern.
    """
    trace = ReferenceTraceORM
    metadata = trace.metadata_json
    query = query.filter(metadata["modality"].as_string() == filters["modality"])
    # Only traces this tier may view can take a place on a page.
    tiers = func.json_each(trace.permitted_tiers).table_valued("value")
    query = query.filter(select(tiers.c.value).where(tiers.c.value == "team").exists())
    if filters["role"]:
        role = func.coalesce(metadata["column_role"].as_string(), "measurement")
        query = query.filter(role == filters["role"])

    def non_ascii(column):
        return func.length(cast(column, LargeBinary)) != func.length(column)

    for field, term in (("instrument", filters["instrument"]), ("sample_form", filters["form"])):
        if term:
            column = metadata[field].as_string()
            query = query.filter(or_(func.lower(column) == term.casefold(), non_ascii(column)))
    if filters["q"]:
        term = filters["q"].casefold()
        file = ReferenceFileORM
        query = query.join(
            file,
            (trace.file_revision_id == file.file_revision_id)
            & (trace.release_id == file.release_id),
        )
        name = func.coalesce(
            func.nullif(metadata["species_name"].as_string(), ""),
            metadata["source_label"].as_string(),
        )
        short_id = file.file_id + ":" + cast(trace.trace_index, String)
        query = query.filter(
            or_(
                func.instr(func.lower(name), term) > 0,
                non_ascii(name),
                trace.trace_revision_id == term,
                func.lower(trace.source_key) == term,
                func.lower(file.record_id) == term,
                func.lower(file.file_id) == term,
                func.lower(short_id) == term,
                non_ascii(trace.source_key),
            )
        )
    return query


def comparison_page(request, policy, release, query, modality, cursor, limit):
    permissions = approvals(request)
    fields = {key: request.query_params.get(key, "") for key in SEARCH_FIELDS}
    if any(len(v) > 160 or (v and not v.isprintable()) for v in fields.values()):
        raise HTTPException(422, "Search fields must have at most 160 printable characters")
    if fields["role"] not in ("", "measurement", "source_mean") or modality not in (
        "raman",
        "fluorescence",
    ):
        raise HTTPException(422, "Choose a physical quantity and a measurement or source mean")
    filters = {k: v.strip() for k, v in fields.items()}
    filters["modality"] = modality
    scope = digest(
        ["comparison", "team", policy.model_dump(mode="json"), release.release_id, filters, limit]
    )
    # An immutable release has a fixed order. An ordinal cursor avoids disclosing
    # a filtered-out trace's identifier at the end of a sparse page.
    offset = 0
    if cursor:
        try:
            token = json.loads(base64.b64decode(cursor, altchars=b"-_", validate=True))
            offset = token["offset"]
            if token["scope"] != scope or type(offset) is not int or not 0 < offset <= 100_000_000:
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(422, "Invalid reference cursor") from exc
    candidates = comparison_candidates(query, filters)
    rows = (
        candidates.order_by(ReferenceTraceORM.trace_revision_id)
        .offset(offset)
        .limit(limit + 1)
        .all()
    )
    keys = {r.file_revision_id for r in rows[:limit]}
    files = (
        {
            f.file_revision_id: f
            for f in request.state.db.query(ReferenceFileORM)
            .filter(
                ReferenceFileORM.release_id == release.release_id,
                ReferenceFileORM.file_revision_id.in_(keys),
            )
            .all()
        }
        if keys
        else {}
    )
    items = []
    for row in rows[:limit]:
        file = files.get(row.file_revision_id)
        if file is None or not within_limits(row, file):
            continue
        metadata = projected(row, file, policy, release, permissions)
        if metadata is not None and matches_reference(metadata.model_dump(), filters):
            items.append(metadata)
    next_cursor = None
    if len(rows) > limit:
        token = {"scope": scope, "offset": offset + limit}
        next_cursor = base64.urlsafe_b64encode(json.dumps(token).encode()).decode()
    return {"items": items, "next_cursor": next_cursor}


@router.get("")
def list_references(
    request: Request,
    release_id: Digest,
    modality: Literal["raman", "fluorescence", "unknown"] | None = None,
    cursor: Annotated[str | None, Query(max_length=512)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
):
    comparing = comparison_request(
        request, {"release_id", "modality", "cursor", "limit"}, search=True
    )
    policy, release = permitted_release(request, release_id)
    scope = digest(["team", policy.model_dump(mode="json"), release_id, modality])
    after = ""
    if cursor and not comparing:
        try:
            token = json.loads(base64.urlsafe_b64decode(cursor))
            after = token["after"]
            if (
                token["scope"] != scope
                or len(after) != 64
                or any(c not in "0123456789abcdef" for c in after)
            ):
                raise ValueError
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(422, "Invalid reference cursor") from exc
    query = request.state.db.query(ReferenceTraceORM).filter(
        ReferenceTraceORM.release_id == release_id,
        ReferenceTraceORM.trace_revision_id > after,
        ReferenceTraceORM.rights_known.is_(True),
        ReferenceTraceORM.serving_status == "approved",
    )
    if policy.references.mode == "allowlist":
        query = query.filter(
            ReferenceTraceORM.trace_revision_id.in_(policy.references.allowed_trace_ids)
        )
    if comparing:
        return comparison_page(request, policy, release, query, modality, cursor, limit)
    # Bound both the database page and returned page, including sparse permissions.
    rows = query.order_by(ReferenceTraceORM.trace_revision_id).limit(limit + 1).all()
    items = [
        trace_metadata(row)
        for row in rows[:limit]
        if can_serve_trace(row, release, policy, "team")
        and (modality is None or row.metadata_json.get("modality") == modality)
    ]
    next_cursor = None
    if len(rows) > limit:
        next_cursor = base64.urlsafe_b64encode(
            json.dumps({"scope": scope, "after": rows[limit - 1].trace_revision_id}).encode()
        ).decode()
    return {"items": items, "next_cursor": next_cursor}


def load_reference(store, locator, sha256, trace):
    return read_arrays(store.read_verified(locator, sha256), [trace])


def native_values(request, policy, row, file, *, comparison=False):
    """Use the shared checked native loader after access and admission checks."""
    key = (
        "team",
        digest(policy.model_dump(mode="json")),
        row.release_id,
        row.trace_revision_id,
        row.point_count,
        row.axis_sha256,
        row.intensity_sha256,
        file.array_sha256,
    )
    cache = request.app.state.reference_cache
    cached = cache.get(key)
    if cached is not None:
        return cached
    try:
        trace = ReferenceTrace.model_validate(row.metadata_json)
        slots = request.app.state.reference_slots
        if not slots.acquire(blocking=False):
            raise HTTPException(
                429,
                "Reference concurrency limit reached",
                headers={"Retry-After": "2"} if comparison else None,
            )
        try:
            arrays = run_process(
                load_reference,
                (reference_store(request), file.array_locator, file.array_sha256, trace),
                policy.references.timeout_seconds,
            )
        finally:
            slots.release()
        x, y = arrays[trace.x_key], arrays[trace.y_key]
        if (
            len(x) != row.point_count
            or len(y) != row.point_count
            or array_digest(x) != row.axis_sha256
            or array_digest(y) != row.intensity_sha256
        ):
            raise ValueError("reference digest mismatch")
        result = {"x": x.tolist(), "y": y.tolist()}
    except WorkRejected as exc:
        if comparison:
            raise HTTPException(429, "Reference busy", headers={"Retry-After": "2"}) from exc
        raise HTTPException(429, str(exc)) from exc
    except (ExecutionFailed, ValueError, OSError) as exc:
        if comparison:
            raise HTTPException(503, "Reference execution failed") from exc
        raise HTTPException(
            503, {"code": "execution_failed", "detail": "Reference execution failed"}
        ) from exc
    cache.put(key, result)
    return result


def comparison_reference(
    request, release_id, trace_revision_id, *, region=None, level=None, expected_digest=None
):
    """Authorize citation and numerical export on every access, including a cache hit."""
    policy, release = permitted_release(request, release_id)
    if not policy.comparison_enabled:
        raise HTTPException(404, "Comparison references unavailable")
    permissions = approvals(request)
    db = request.state.db
    row = db.get(ReferenceTraceORM, trace_revision_id)
    if row is None or row.release_id != release_id:
        raise HTTPException(404, "Reference trace unavailable")
    file = db.get(ReferenceFileORM, row.file_revision_id)
    metadata = projected(row, file, policy, release, permissions) if file is not None else None
    if metadata is None:
        raise HTTPException(404, "Reference trace unavailable")
    if expected_digest is not None and metadata.source_digest != expected_digest:
        raise HTTPException(409, "Reference changed. Refresh the selection.")
    if region is not None and ((region == "R1") != (metadata.modality == "raman")):
        raise HTTPException(422, "Reference and comparison use different spectral quantities")
    if level is not None and level not in metadata.available_levels:
        raise HTTPException(422, "This level is unavailable for the selected reference")
    values = native_values(request, policy, row, file, comparison=True)
    x = values["x"]
    if not all(math.isfinite(v) for vector in values.values() for v in vector) or (
        metadata.evidence.strictly_increasing and any(a >= b for a, b in zip(x, x[1:]))
    ):
        raise HTTPException(422, "Reference sampling differs from the approved record")
    return metadata, values


@router.get("/{trace_revision_id}")
def get_reference(request: Request, trace_revision_id: Digest, release_id: Digest):
    if comparison_request(request, {"release_id"}):
        metadata, values = comparison_reference(request, release_id, trace_revision_id)
        return {**metadata.model_dump(mode="json"), **values}
    policy, release = permitted_release(request, release_id)
    row = request.state.db.get(ReferenceTraceORM, trace_revision_id)
    if row is None or not can_serve_trace(row, release, policy, "team"):
        raise HTTPException(404, "Reference trace unavailable")
    file = request.state.db.get(ReferenceFileORM, row.file_revision_id)
    if file is None or file.release_id != release_id:
        raise HTTPException(404, "Reference file unavailable")
    if (
        row.point_count > MAX_NATIVE_POINTS
        or (file.metadata_json or {}).get("arrays_size", MAX_OBJECT_BYTES + 1) > MAX_OBJECT_BYTES
    ):
        raise HTTPException(422, "Reference admission limit exceeded")
    return {**trace_metadata(row), **native_values(request, policy, row, file)}
