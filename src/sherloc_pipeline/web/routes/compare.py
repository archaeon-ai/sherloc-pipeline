"""Read-only spectrum comparisons within the current access tier."""

import os
from contextlib import contextmanager
from dataclasses import replace
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from sherloc_pipeline.models.comparison import Account
from sherloc_pipeline.models.interactive import BaselineParamsSchema, DespikeParamsSchema
from sherloc_pipeline.models.spectra import resolve_spectrum_type
from sherloc_pipeline.services import comparison_export
from sherloc_pipeline.services.comparison import ResolvedRow, average_row, point_row
from sherloc_pipeline.services.comparison_processing import process_row
from sherloc_pipeline.services.interactive_processing import StepError
from sherloc_pipeline.web.routes.processing import interactive_steps
from sherloc_pipeline.web.auth import TokenClaims, require_authenticated_request
from sherloc_pipeline.web.compare_schemas import ExportRequest, RowRequest
from sherloc_pipeline.web.routes.scans import ordered_points, read_scan_detail
from sherloc_pipeline.web.routes.spectra import (
    average_contributors,
    average_spectrum,
    collect_average_inputs,
    load_point_spectrum,
    resolve_trim_fraction,
)
from sherloc_pipeline.web.schemas import API_SCHEMA_VERSION


def require_comparison(request: Request) -> None:
    if not request.app.state.feature_policy.comparison_enabled:
        raise HTTPException(404, "Comparison is disabled")


router = APIRouter(
    prefix="/api/compare", tags=["compare"], dependencies=[Depends(require_comparison)]
)
UNREADABLE = "Invalid native samples or metadata for this selection"
OMITTED_SCAN_FIELDS = {"colorized_aci_available", "processing_error"}
DISPLAY_FIELDS = {"x_aci_pixel", "y_aci_pixel", "x_aci_pixel_colorized", "y_aci_pixel_colorized"}


@contextmanager
def read_snapshot(request: Request):
    """Keep all contributors in one SQLite snapshot. Return pooled connections as found."""
    session = request.state.db
    connection = session.connection()
    was_read_only = connection.exec_driver_sql("PRAGMA query_only").scalar()
    try:
        if not was_read_only:
            connection.exec_driver_sql("PRAGMA query_only = ON")
        # SQLite's legacy transaction mode does not begin a transaction on SELECT.
        if not connection.connection.driver_connection.in_transaction:
            connection.exec_driver_sql("BEGIN")
        yield session
    finally:
        if not was_read_only:
            connection.exec_driver_sql("PRAGMA query_only = OFF")
        session.rollback()


def scan_metadata(scan, detail):
    # Processing errors can include local storage paths, even on the team tier.
    return {
        **detail.model_dump(exclude=OMITTED_SCAN_FIELDS),
        "product_role": scan.product_role,
        "synthetic": (scan.loupe_metadata or {}).get("synthetic") is True,
    }


@router.get("/scans/{scan_id}")
def comparison_scan(request: Request, scan_id: UUID):
    """Selection metadata only. Never resolve ACI coordinates or inspect image storage."""
    with read_snapshot(request) as session:
        scan, detail = read_scan_detail(request, str(scan_id))
        points = ordered_points(session, scan.id)
        if len({point.point_index for point in points}) != len(points):
            raise HTTPException(422, "Duplicate point indices in this scan")
        return {
            "schema_version": API_SCHEMA_VERSION,
            "scan": scan_metadata(scan, detail),
            "points": [point.model_dump(exclude=DISPLAY_FIELDS) for point in points],
            "n_points": len(points),
        }


def admit(request: Request, count: int):
    if request.app.state.access_mode == "public":
        peer = request.client.host if request.client else "unknown"
        delay = request.app.state.processing_rate_limiter.retry_after(peer, count)
        if delay:
            raise HTTPException(
                429, "Too many requests. Try again later.", headers={"Retry-After": str(delay)}
            )


def identify_by_evidence(row: ResolvedRow) -> ResolvedRow:
    # The same samples processed differently must remain separate export nodes.
    node = row.node.model_copy(update={"id": "P" + row.result_digest})
    return replace(row, node=node)


def resolve_average(request: Request, body: RowRequest, scan, metadata):
    source = body.source
    subset = source.point_indices if source.kind == "subset" else None
    records = ordered_points(request.state.db, scan.id, subset)
    points = {p.point_index: p.model_dump(exclude=DISPLAY_FIELDS) for p in records}
    if len(points) != len(records):
        raise HTTPException(422, "Duplicate point indices in this scan")
    if len(points) * scan.n_channels > 5_000_000:
        raise HTTPException(413, "Selection exceeds 5 million contributor samples")
    config = request.app.state.config
    cleaning = body.recipe.despike_method
    inputs = collect_average_inputs(
        request.state.db,
        scan,
        body.recipe.region,
        cleaning,
        config,
        subset,
    )
    keys = [(idx, sp.region) for sp, idx in inputs.axis_rows]
    if len(keys) != len(set(keys)):
        raise HTTPException(422, "Duplicate spectra for a contributor")
    spectrum = average_spectrum(
        scan,
        inputs,
        cleaning,
        source.average.method,
        source.average.trim_pct,
        config,
    ).model_dump()
    recipe = body.recipe.model_dump(exclude_none=True)
    parents = tuple(
        identify_by_evidence(
            point_row(
                "P",
                {"kind": "point", "id": scan.id, "point_index": idx},
                recipe,
                metadata,
                points[idx],
                data,
            )
        )
        for idx, data in average_contributors(scan, inputs, spectrum)
    )
    return average_row(
        body.row_id,
        source.model_dump(mode="json", exclude_none=True),
        recipe,
        metadata,
        points,
        spectrum,
        parents,
        resolve_trim_fraction(source.average.trim_pct, config)
        if source.average.method == "trim_mean"
        else None,
    )


def resolve_point(request: Request, body: RowRequest, scan, metadata):
    idx = body.source.point_index
    points = ordered_points(request.state.db, scan.id, [idx])
    if len(points) > 1:
        raise HTTPException(422, "Duplicate point indices in this scan")
    if not points:
        raise HTTPException(404, f"Point index {idx} not found")
    spectrum = load_point_spectrum(
        request.state.db,
        scan,
        idx,
        body.recipe.region,
        resolve_spectrum_type(scan),
        body.recipe.despike_method,
        request.app.state.config,
    )
    return point_row(
        body.row_id,
        body.source.model_dump(mode="json"),
        body.recipe.model_dump(exclude_none=True),
        metadata,
        points[0].model_dump(exclude=DISPLAY_FIELDS),
        spectrum.model_dump(),
    )


def resolve_row(request: Request, body: RowRequest) -> ResolvedRow:
    scan, detail = read_scan_detail(request, str(body.source.id))
    metadata = scan_metadata(scan, detail)
    if body.recipe.despike_method == "ml" and resolve_spectrum_type(scan) != "dark_subtracted":
        raise HTTPException(422, "Stored masks require dark-subtracted spectra")
    starting = body.model_copy(update={"recipe": body.recipe.starting_recipe()})
    try:
        if body.source.kind == "point":
            result = resolve_point(request, starting, scan, metadata)
        else:
            result = resolve_average(request, starting, scan, metadata)
    except HTTPException as exc:
        # The shared loader answers 422 with the text of the underlying library error.
        if exc.status_code == 422 and exc.__cause__ is not None:
            raise HTTPException(422, UNREADABLE) from exc
        if exc.status_code == 400:
            raise HTTPException(422, exc.detail) from exc
        raise
    except ValueError as exc:
        raise HTTPException(422, UNREADABLE) from exc
    if body.expected_source_digest and body.expected_source_digest != result.source_digest:
        raise HTTPException(409, "Source changed. Refresh the selection.")
    if body.expected_native_digest and body.expected_native_digest != result.native_digest:
        raise HTTPException(409, "Source changed. Refresh the selection.")
    try:
        return process_row(
            result,
            body.recipe.model_dump(mode="json", exclude_none=True),
            interactive_steps(request.app.state.config),
        )
    except StepError as exc:
        if exc.status_code in (400, 422):
            raise HTTPException(422, exc.detail) from exc
        detail = "Background unavailable" if exc.status_code == 404 else "Processing unavailable"
        raise HTTPException(503, detail) from exc
    except ValueError as exc:
        raise HTTPException(422, "Invalid processing input") from exc


@router.post("/row")
def comparison_row(request: Request, body: RowRequest):
    admit(request, 1)
    with read_snapshot(request):
        result = resolve_row(request, body)
    return {
        "schema_version": API_SCHEMA_VERSION,
        **result.response(body.revision),
        "defaults": {
            "modz": DespikeParamsSchema().model_dump(),
            "baseline": BaselineParamsSchema().model_dump(exclude_none=True),
        },
    }


def verified_account(request: Request, claims: TokenClaims):
    provider = os.environ.get("SHERLOC_AUTH_MODE", "cf-access")
    if not claims.sub or not claims.sub.strip():
        raise HTTPException(403, "A verified subject is required for download")
    return Account(
        provider=provider,
        subject=claims.sub,
        tier="public" if request.app.state.access_mode == "public" else "team",
        synthetic=provider == "dev",
    )


@router.post("/export")
def comparison_export_file(
    request: Request,
    body: ExportRequest,
    claims: TokenClaims = Depends(require_authenticated_request),
):
    """Replay with fresh authorization. The reviewed figure and account must still match."""
    actor = verified_account(request, claims)
    admit(request, len(body.rows))
    slots = request.app.state.comparison_slots
    if not slots.acquire(blocking=False):
        raise HTTPException(429, "Figure renderer busy", headers={"Retry-After": "2"})
    try:
        started = comparison_export.utc_now()
        rows = []
        with read_snapshot(request):
            for item in body.rows:
                result = resolve_row(request, item.request)
                if result.result_digest != item.result_digest:
                    raise HTTPException(409, "Result changed. Refresh the selection.")
                rows.append(result)
        completed = comparison_export.utc_now()
        proof = comparison_export.render(
            rows,
            body.display.active_id,
            body.revision,
            actor,
            body.display.palette_slots,
            body.display.keep_own_settings,
            body.display.x_limits,
        )
        if body.mode == "proof":
            return {
                "schema_version": API_SCHEMA_VERSION,
                "revision": body.revision,
                "proof_digest": proof.digest,
                "account": actor,
                "display": proof.display,
                "preview_svg": proof.svg,
                "warnings": [w for row in rows for w in row.node.warnings],
            }
        if proof.digest != body.expected_proof_digest:
            raise HTTPException(409, "Figure or account changed. Review the proof again.")
        archive = comparison_export.download(rows, proof, actor, started, completed)
        return Response(
            archive,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="comparison.zip"'},
        )
    except comparison_export.RenderUnavailable as exc:
        raise HTTPException(503, "Figure renderer unavailable") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        slots.release()
