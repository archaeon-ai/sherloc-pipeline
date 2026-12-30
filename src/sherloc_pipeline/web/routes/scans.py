"""Scan-related endpoints: list, detail, points."""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from sqlalchemy.exc import DatabaseError, OperationalError

from sherloc_pipeline.core.coordinates import (
    CoordinatesUnavailableError,
    resolve_display_coordinates,
)
from sherloc_pipeline.core.hydration_mask import HYDRATION_METHODS
from sherloc_pipeline.database.models import (
    CosmicRayMaskORM,
    FittedPeakORM,
    ScanORM,
    ScanPointORM,
    SpectrumORM,
)
from sherloc_pipeline.web.adapters import (
    point_orm_to_dto,
    scan_orm_to_detail,
    scan_orm_to_list_item,
)
from sherloc_pipeline.web.data_access import DataAccessService
from sherloc_pipeline.web.peak_display import display_min_snr, shown_peak_clause
from sherloc_pipeline.web.r2_reader import (
    colorized_variant_exists,
    get_working_file,
    is_r2_mode,
)
from sherloc_pipeline.web.routes.images import select_served_aci
from sherloc_pipeline.web.schemas import (
    PointItem,
    PointsResponse,
    ScanDetail,
    ScanDetailResponse,
    ScanListResponse,
)

logger = logging.getLogger(__name__)


def _has_fitted_peaks_expr(min_snr: float, scan_id=ScanORM.id):
    """Correlated EXISTS: the scan has at least one shown fitted_peaks row.

    A Raman component stored below the display threshold ``min_snr`` does not count
    (``peak_display.shown_peak_clause``).

    fitted_peaks -> spectra -> scan_points -> scans. Derived at read time
    because ``scans.processing_status`` is written only by runs since the
    processing-fields writer (NULL on scans no run has touched since); that
    column is reported unchanged. With the default ``scan_id`` the EXISTS correlates
    to the enclosing scans query; pass a value for a single scan.
    """
    return (
        select(FittedPeakORM.id)
        .join(SpectrumORM, FittedPeakORM.spectrum_id == SpectrumORM.id)
        .join(ScanPointORM, SpectrumORM.scan_point_id == ScanPointORM.id)
        .where(ScanPointORM.scan_id == scan_id)
        .where(shown_peak_clause(min_snr))
        .exists()
    )


router = APIRouter(prefix="/api", tags=["scans"])

VALID_SCAN_CLASSES = {"primary", "sub_scan", "composite"}
VALID_SCAN_SORT_FIELDS = {"sol", "target"}
VALID_SORT_ORDERS = {"asc", "desc"}


def _get_session(request: Request) -> Session:
    return request.state.db


def _get_data_access(request: Request) -> DataAccessService:
    """Resolve the DataAccessService from app state."""
    access_mode = getattr(request.app.state, "access_mode", "internal")
    return DataAccessService(
        access_mode=access_mode,
        public_release_index=getattr(request.app.state, "public_release_index", None),
    )


def _count_ml_masks(session: Session, scan_id: str) -> int:
    """COUNT stored cosmic-ray mask rows for a scan (issue #6).

    Single COUNT joined cosmic_ray_masks → spectra → scan_points; no mask
    rows are loaded. Stored masks are optional at read time
    (§4.7): a pre-migration database (no ``cosmic_ray_masks`` table) or any
    SQLite read error yields 0, never a 500 — mirroring the tolerance of the
    stored-mask read path the despike toggle uses. The frontend gates its
    "ML" despike selector option on this being > 0.
    """
    try:
        return (
            session.query(func.count(CosmicRayMaskORM.id))
            .join(SpectrumORM, CosmicRayMaskORM.spectrum_id == SpectrumORM.id)
            .join(ScanPointORM, SpectrumORM.scan_point_id == ScanPointORM.id)
            .filter(ScanPointORM.scan_id == scan_id, CosmicRayMaskORM.method.notin_(HYDRATION_METHODS))
            .scalar()
        ) or 0
    except (OperationalError, DatabaseError) as exc:
        logger.debug(
            "ml_mask_count query for scan %s failed (%s) — reporting 0",
            scan_id,
            type(exc).__name__,
        )
        return 0


@router.get("/scans", response_model=ScanListResponse)
def list_scans(
    request: Request,
    sol: Optional[int] = Query(None),
    scan_name: Optional[str] = Query(None, min_length=1),
    sol_from: Optional[int] = Query(None),
    sol_to: Optional[int] = Query(None),
    target: Optional[str] = Query(None),
    scan_class: Optional[str] = Query(None),
    scan_type: Optional[str] = Query(None),
    processing_status: Optional[str] = Query(None),
    has_fitted_peaks: Optional[bool] = Query(None),
    sort_by: Optional[str] = Query(None),
    sort_order: str = Query("asc"),
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    literal_target: bool = Query(False),
) -> ScanListResponse:
    """List visible scans; scan_name is exact and combines with sol for deep links."""
    if scan_class is not None and scan_class not in VALID_SCAN_CLASSES:
        raise HTTPException(status_code=400, detail=f"Invalid scan_class: {scan_class}")
    if sol_from is not None and sol_to is not None and sol_from > sol_to:
        raise HTTPException(status_code=400, detail="sol_from must be less than or equal to sol_to")
    if sort_by is not None and sort_by not in VALID_SCAN_SORT_FIELDS:
        raise HTTPException(status_code=400, detail=f"Invalid sort_by: {sort_by}")
    if sort_order not in VALID_SORT_ORDERS:
        raise HTTPException(status_code=400, detail=f"Invalid sort_order: {sort_order}")

    session = _get_session(request)
    data_access = _get_data_access(request)

    q = session.query(ScanORM)

    # Apply access-mode filtering (allows only PDS4 data in public mode)
    q = data_access.filter_scans_query(q)

    if sol is not None:
        q = q.filter(ScanORM.sol_number == sol)
    if scan_name is not None:
        # Shared viewer identity: exact name + sol, without target normalization.
        q = q.filter(ScanORM.scan_name == scan_name)
    if sol_from is not None:
        q = q.filter(ScanORM.sol_number >= sol_from)
    if sol_to is not None:
        q = q.filter(ScanORM.sol_number <= sol_to)
    if target is not None:
        # Case-insensitive substring match, treating spaces/underscores as equivalent
        column = func.replace(func.lower(ScanORM.target), "_", " ")
        text = target.replace("_", " ").lower()
        # The comparison picker treats percent signs literally. Keep the
        # original LIKE syntax available to existing Scan Browser queries.
        q = q.filter(column.contains(text, autoescape=True) if literal_target else column.like(f"%{text}%"))
    if scan_class is not None:
        q = q.filter(ScanORM.scan_class == scan_class)
    if scan_type is not None:
        q = q.filter(ScanORM.scan_type == scan_type)
    if processing_status is not None:
        if processing_status == "null":
            q = q.filter(ScanORM.processing_status.is_(None))
        else:
            q = q.filter(ScanORM.processing_status == processing_status)
    if has_fitted_peaks is not None:
        fitted = _has_fitted_peaks_expr(display_min_snr(getattr(request.app.state, "config", None)))
        q = q.filter(fitted if has_fitted_peaks else ~fitted)

    total = q.count()
    if sort_by == "target":
        # Match target filtering's space/underscore and case normalization.
        sort_column = func.lower(func.replace(ScanORM.target, "_", " "))
    else:
        sort_column = ScanORM.sol_number

    if sort_by is None:
        order_columns = (
            ScanORM.sol_number.asc(),
            ScanORM.scan_name.asc(),
            ScanORM.id.asc(),
        )
    else:
        primary_order = sort_column.desc() if sort_order == "desc" else sort_column.asc()
        # Stable tie-breakers prevent rows moving between paginated requests.
        order_columns = (
            primary_order,
            ScanORM.sol_number.asc(),
            ScanORM.scan_name.asc(),
            ScanORM.id.asc(),
        )

    # The fit status rides along in the same SELECT (no per-scan query).
    rows = (
        q.add_columns(_has_fitted_peaks_expr(display_min_snr(getattr(request.app.state, "config", None))).label("has_fitted_peaks"))
        .order_by(*order_columns)
        .offset(offset)
        .limit(limit)
        .all()
    )

    # Per spec §12.2: when the DB is empty (zero scans visible to this
    # access mode) AND the caller applied no filters, surface a hint
    # instead of letting the SPA show a generic "no scans found" state.
    message: Optional[str] = None
    has_filters = any(
        v is not None
        for v in (
            sol, scan_name, sol_from, sol_to, target, scan_class, scan_type,
            processing_status, has_fitted_peaks,
        )
    )
    if total == 0 and not has_filters:
        message = "No data ingested yet. See 'sherloc init --help' to bootstrap."

    return ScanListResponse(
        scans=[scan_orm_to_list_item(s, has_fitted_peaks=bool(f)) for s, f in rows],
        total=total,
        offset=offset,
        limit=limit,
        message=message,
    )


def read_scan_detail(request: Request, scan_id: str) -> tuple[ScanORM, ScanDetail]:
    """Authorize and project a scan without probing image storage."""
    session = _get_session(request)
    scan = session.query(ScanORM).filter(ScanORM.id == scan_id).first()
    if scan is None:
        raise HTTPException(status_code=404, detail="Scan not found")
    data_access = _get_data_access(request)
    data_access.validate_scan_access(scan)

    has_fits = session.query(_has_fitted_peaks_expr(
        display_min_snr(getattr(request.app.state, "config", None)), scan_id)).scalar()
    detail = scan_orm_to_detail(scan, has_fitted_peaks=bool(has_fits))
    if data_access.is_public:
        # Linked scans can be team-tier; raw error text can contain internal locations.
        detail.parent_scan_id = None
        detail.source_scan_ids = None
        detail.processing_error = None

    # Stored ML cosmic-ray mask availability signal (issue #6). The frontend
    # despike selector enables its "ML" option only when this is > 0.
    detail.ml_mask_count = _count_ml_masks(session, scan_id)

    return scan, detail


def ordered_points(
    session: Session, scan_id: str, indices: list[int] | None = None,
) -> list[PointItem]:
    """Read an authorized scan's own point records, without display coordinates."""
    points = session.query(ScanPointORM).filter(ScanPointORM.scan_id == scan_id)
    if indices is not None:
        points = points.filter(ScanPointORM.point_index.in_(indices))
    return [point_orm_to_dto(p) for p in points.order_by(ScanPointORM.point_index)]


@router.get("/scans/{scan_id}", response_model=ScanDetailResponse)
def get_scan(request: Request, scan_id: str) -> ScanDetailResponse:
    """Retrieve full metadata for a single scan."""
    session = _get_session(request)
    _, detail = read_scan_detail(request, scan_id)

    # Probe R2 for a sol_NNNN_colorized/ sibling so the Workbench AciViewer
    # can gate its "Colorized" button instead of silently falling back to
    # grayscale when the variant is missing. Mirrors routes/map.py:198
    # which uses the same predicate to decide whether to advertise the
    # aci_colorized map layer. One R2 HEAD per scan-detail fetch — same
    # cost as the map-layers endpoint already pays.
    #
    # The selection MUST match the served ACI: scans with multiple
    # context_images rows (e.g. base + angle-range _145-185 variants)
    # would otherwise see the button disagree with the actual image
    # bytes the route serves.
    aci_row = select_served_aci(session, scan_id)
    if aci_row is not None:
        detail.colorized_aci_available = colorized_variant_exists(aci_row.r2_rel_key)

    return ScanDetailResponse(scan=detail)


@router.get("/scans/{scan_id}/points", response_model=PointsResponse)
def get_scan_points(request: Request, scan_id: str) -> PointsResponse:
    """List all measurement points for a scan."""
    session = _get_session(request)
    scan = session.query(ScanORM).filter(ScanORM.id == scan_id).first()
    if scan is None:
        raise HTTPException(status_code=404, detail="Scan not found")
    data_access = _get_data_access(request)
    data_access.validate_scan_access(scan)

    dtos = ordered_points(session, scan_id)

    # Resolve ACI pixel coordinates so the Workbench overlay (issue #15) and
    # any other consumer of `/api/scans/{id}/points` sees the same coords as
    # Map mode. Delegates to core.coordinates.resolve_display_coordinates,
    # which computes them, reading the workspace through the R2 reader for
    # Loupe scanner_workspace scans. CoordinatesUnavailableError is the
    # graceful-degradation path: the endpoint still returns raw x_pixel/y_pixel
    # so PDS aci_pixel scans render via the frontend's null-frame branch,
    # and Loupe scans that cannot be resolved (e.g. missing workspace files)
    # simply lack the overlay rather than erroring the entire endpoint.
    reader = get_working_file if is_r2_mode() else None
    try:
        coords = resolve_display_coordinates(session, scan_id, workspace_reader=reader)
    except CoordinatesUnavailableError as exc:
        logger.info(
            "ACI pixel resolution unavailable for scan %s: %s",
            scan_id,
            exc,
        )
        coords = []

    pixel_map = {c.point_index: (c.aci_x, c.aci_y) for c in coords}
    for dto in dtos:
        pix = pixel_map.get(dto.point_index)
        if pix is not None:
            dto.x_aci_pixel, dto.y_aci_pixel = pix

    # Colorized-variant coords (issue #8): when a sol_NNNN_colorized/ ACI
    # exists, resolve a second coord set against the colorized workspace so
    # the Workbench AciViewer overlay stays registered when the user toggles
    # Colorized (the colorized PNG is a pure crop of grayscale). Best-effort:
    # any resolution failure leaves the *_colorized fields null and the viewer
    # falls back to the grayscale coords. Mirrors the colorized gate used by
    # get_scan() (colorized_aci_available) and map.py's point_set_colorized.
    aci_row = select_served_aci(session, scan_id)
    if aci_row is not None and colorized_variant_exists(aci_row.r2_rel_key):
        try:
            colorized_coords = resolve_display_coordinates(
                session, scan_id, workspace_reader=reader, colorized=True
            )
        except CoordinatesUnavailableError as exc:
            logger.info(
                "Colorized ACI pixel resolution unavailable for scan %s: %s",
                scan_id,
                exc,
            )
            colorized_coords = []
        colorized_map = {c.point_index: (c.aci_x, c.aci_y) for c in colorized_coords}
        for dto in dtos:
            pix = colorized_map.get(dto.point_index)
            if pix is not None:
                dto.x_aci_pixel_colorized, dto.y_aci_pixel_colorized = pix

    return PointsResponse(
        scan_id=scan_id,
        points=dtos,
        n_points=len(dtos),
    )
