"""Read-only spectrum comparisons within the current access tier."""

from contextlib import contextmanager
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request

from sherloc_pipeline.models.spectra import resolve_spectrum_type
from sherloc_pipeline.services.comparison import ResolvedRow, point_row
from sherloc_pipeline.web.compare_schemas import RowRequest
from sherloc_pipeline.web.routes.scans import ordered_points, read_scan_detail
from sherloc_pipeline.web.routes.spectra import load_point_spectrum
from sherloc_pipeline.web.schemas import API_SCHEMA_VERSION


def require_comparison(request: Request) -> None:
    if not request.app.state.feature_policy.comparison_enabled:
        raise HTTPException(404, "Comparison is disabled")


router = APIRouter(
    prefix="/api/compare", tags=["compare"], dependencies=[Depends(require_comparison)]
)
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
    return {**detail.model_dump(exclude=OMITTED_SCAN_FIELDS), "product_role": scan.product_role}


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


def resolve_row(request: Request, body: RowRequest) -> ResolvedRow:
    scan, detail = read_scan_detail(request, str(body.source.id))
    idx = body.source.point_index
    points = ordered_points(request.state.db, scan.id, [idx])
    if len(points) > 1:
        raise HTTPException(422, "Duplicate point indices in this scan")
    if not points:
        raise HTTPException(404, f"Point index {idx} not found")
    try:
        spectrum = load_point_spectrum(
            request.state.db,
            scan,
            idx,
            body.recipe.region,
            resolve_spectrum_type(scan),
            body.recipe.despike_method,
            request.app.state.config,
        )
        result = point_row(
            body.row_id,
            body.source.model_dump(mode="json"),
            body.recipe.model_dump(),
            scan_metadata(scan, detail),
            points[0].model_dump(exclude=DISPLAY_FIELDS),
            spectrum.model_dump(),
        )
    except ValueError as exc:
        raise HTTPException(422, "Invalid native samples or metadata for this point") from exc
    if body.expected_source_digest and body.expected_source_digest != result.source_digest:
        raise HTTPException(409, "Source changed. Refresh the selection.")
    return result


@router.post("/row")
def comparison_row(request: Request, body: RowRequest):
    admit(request, 1)
    with read_snapshot(request):
        result = resolve_row(request, body)
    return {"schema_version": API_SCHEMA_VERSION, **result.response(body.revision)}
