"""Read-only spectrum comparisons within the current access tier."""

import asyncio
import math
import os
from contextlib import contextmanager, suppress
from dataclasses import replace
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from sherloc_pipeline.database.models import ScanORM, ScanPointORM, SpectrumORM
from sherloc_pipeline.models.comparison import ARTWORK, Account
from sherloc_pipeline.models.interactive import BaselineParamsSchema, DespikeParamsSchema
from sherloc_pipeline.models.spectra import resolve_spectrum_type
from sherloc_pipeline.services import comparison_export
from sherloc_pipeline.services.comparison import ResolvedRow, average_row, point_row
from sherloc_pipeline.services.comparison_fit import PointScreening, fit_row
from sherloc_pipeline.services.comparison_groups import (
    Member,
    check_compatibility,
    compare_plain_mean,
    group_row,
    instrument_settings,
)
from sherloc_pipeline.services.comparison_processing import process_row
from sherloc_pipeline.services.comparison_references import reference_row
from sherloc_pipeline.services.interactive_processing import StepError
from sherloc_pipeline.web.routes.processing import interactive_steps
from sherloc_pipeline.web.auth import TokenClaims, require_authenticated_request
from sherloc_pipeline.web.compare_schemas import ExportRequest, RowRequest
from sherloc_pipeline.web.routes import spectra
from sherloc_pipeline.web.routes.references import comparison_reference
from sherloc_pipeline.web.routes.scans import _get_data_access, ordered_points, read_scan_detail
from sherloc_pipeline.web.routes.spectra import (
    average_contributors,
    average_spectrum,
    collect_average_inputs,
    load_point_with_mask,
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
RESULT_CHANGED = "Result changed. Refresh the selection."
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


def point_metadata(point):
    """Unavailable measurements have a JSON null, including nonfinite photodiodes."""
    return {
        key: None if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in point.model_dump(exclude=DISPLAY_FIELDS).items()
    }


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
            "points": [point_metadata(point) for point in points],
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
    node = row.node.model_copy(update={"id": row.node.id + row.result_digest})
    return replace(row, node=node)


def prepare_inputs(request, scan, metadata, recipe, subset=None, missing_regions=()):
    records = ordered_points(request.state.db, scan.id, subset)
    points = {p.point_index: point_metadata(p) for p in records}
    if len(points) != len(records):
        raise HTTPException(422, "Duplicate point indices in this scan")
    if len(points) * scan.n_channels > 5_000_000:
        raise HTTPException(413, "Selection exceeds 5 million contributor samples")
    if recipe.despike_method == "ml" and resolve_spectrum_type(scan) != "dark_subtracted":
        raise HTTPException(422, "Stored masks require dark-subtracted spectra")
    inputs = collect_average_inputs(
        request.state.db,
        scan,
        recipe.region,
        recipe.despike_method,
        request.app.state.config,
        subset,
        missing_regions,
    )
    keys = [(idx, sp.region) for sp, idx in inputs.axis_rows]
    if len(keys) != len(set(keys)):
        raise HTTPException(422, "Duplicate spectra for a contributor")
    parents = tuple(
        identify_by_evidence(
            point_row(
                "P",
                {"kind": "point", "id": scan.id, "point_index": idx},
                recipe.model_dump(exclude_none=True),
                metadata,
                points[idx],
                data,
            )
        )
        for idx, data in average_contributors(scan, inputs)
    )
    return inputs, points, parents


def reduce_inputs(config, scan, metadata, recipe, source, prepared, row_id=None):
    inputs, points, parents = prepared
    average = source.average
    spectrum = average_spectrum(
        scan,
        inputs,
        recipe.despike_method,
        average.method,
        average.trim_pct,
        config,
    ).model_dump()
    row = average_row(
        row_id or "S",
        source.model_dump(mode="json", exclude_none=True),
        recipe.model_dump(exclude_none=True),
        metadata,
        points,
        spectrum,
        parents,
        resolve_trim_fraction(average.trim_pct, config) if average.method == "trim_mean" else None,
    )
    mean = None
    if average.method != "mean":
        mean = spectra._compute_average(inputs.stacked, "mean", None, config)[0]
        row = compare_plain_mean(row, mean)
    return row if row_id else identify_by_evidence(row), mean


def resolve_average(request: Request, body: RowRequest, scan, metadata):
    source = body.source
    subset = source.point_indices if source.kind == "subset" else None
    prepared = prepare_inputs(request, scan, metadata, body.recipe, subset)
    return reduce_inputs(
        request.app.state.config, scan, metadata, body.recipe, source, prepared, body.row_id
    )[0]


def check_lineage(request: Request, scans):
    """Reject shared ancestry and require authorization for every recorded ancestor."""
    access = _get_data_access(request)
    db = request.state.db
    seen = set()
    incomplete = False
    cache = {s.id: s for s in scans}
    complete = {}

    def lineage(scan, path):
        nonlocal incomplete
        if scan.id in path or len(path) > 64 or len(cache) > 256:
            raise HTTPException(422, "Scan membership cannot be resolved.")
        if scan.id in complete:
            return complete[scan.id]
        ids = {scan.id}
        sources = scan.source_scan_ids
        if sources is not None and not isinstance(sources, list):
            raise HTTPException(422, "Scan membership cannot be resolved.")
        related = list(sources or [])
        if scan.parent_scan_id:
            related.append(scan.parent_scan_id)
        if not related and scan.scan_class in ("sub_scan", "composite"):
            incomplete = True
        for parent in related:
            if not isinstance(parent, str) or not parent:
                raise HTTPException(422, "Scan membership cannot be resolved.")
            if parent not in cache:
                permitted = (
                    access.filter_scans_query(db.query(ScanORM))
                    .filter(ScanORM.id == parent)
                    .first()
                )
                if permitted is None:
                    # Not an access refusal of the page: the scans chosen are permitted.
                    raise HTTPException(422, "A related scan is unavailable in this tier.")
                cache[parent] = permitted
            ids.update(lineage(cache[parent], path | {scan.id}))
        complete[scan.id] = ids
        return ids

    for scan in scans:
        linked = lineage(scan, set())
        if seen.intersection(linked):
            raise HTTPException(422, "Shared source. Choose each acquisition only once.")
        seen.update(linked)
    return incomplete


def group_mask_gaps(db, scans, recipe):
    if recipe.region != "R123" or recipe.despike_method != "ml":
        return ()
    points = [
        r[0]
        for r in db.query(ScanPointORM.id).filter(ScanPointORM.scan_id.in_([s.id for s in scans]))
    ]
    spectra_ids = [
        r[0]
        for r in db.query(SpectrumORM.id).filter(
            SpectrumORM.scan_point_id.in_(points),
            SpectrumORM.region.in_(spectra.R123_CONTRIBUTORS),
            SpectrumORM.spectrum_type == "dark_subtracted",
        )
    ]
    masks = spectra._fetch_stored_masks(db, spectra_ids)
    return tuple(spectra._r123_missing_regions(db, points, masks))


def resolve_group(request: Request, body: RowRequest):
    source = body.source
    config = request.app.state.config
    scans = []
    metadata = []
    for member in source.members:
        scan, detail = read_scan_detail(request, str(member.id))
        scans.append(scan)
        metadata.append(scan_metadata(scan, detail))
    if sum(s.n_points * s.n_channels for s in scans) > 5_000_000:
        raise HTTPException(413, "Selection exceeds 5 million contributor samples")
    incomplete = check_lineage(request, scans)
    gaps = group_mask_gaps(request.state.db, scans, body.recipe)
    prepared = []
    members = []
    for scan, info in zip(scans, metadata, strict=True):
        values = prepare_inputs(request, scan, info, body.recipe, missing_regions=gaps)
        inputs, points, parents = values
        prepared.append(values)
        members.append(
            Member(
                info,
                instrument_settings(scan),
                parents,
                inputs.stacked,
                list(points),
                inputs.despike.missing_regions,
            )
        )
    check_compatibility(members)
    resolved_trim = None
    if source.option == "scan_averages":
        for i, selection in enumerate(source.members):
            row, plain = reduce_inputs(
                config,
                scans[i],
                metadata[i],
                body.recipe,
                selection,
                prepared[i],
            )
            members[i] = replace(members[i], average=row, plain=plain)
    elif source.average.method == "trim_mean":
        resolved_trim = resolve_trim_fraction(source.average.trim_pct, config)
    return group_row(
        body.row_id,
        source.model_dump(mode="json", exclude_none=True),
        body.recipe.model_dump(exclude_none=True),
        members,
        config,
        spectra._compute_average,
        resolved_trim,
        incomplete=incomplete,
        reviewed=body.membership_reviewed,
    )


def resolve_point(request: Request, body: RowRequest, scan, metadata):
    idx = body.source.point_index
    points = ordered_points(request.state.db, scan.id, [idx])
    if len(points) > 1:
        raise HTTPException(422, "Duplicate point indices in this scan")
    if not points:
        raise HTTPException(404, f"Point index {idx} not found")
    spectrum, stored = load_point_with_mask(
        request.state.db,
        scan,
        idx,
        body.recipe.region,
        resolve_spectrum_type(scan),
        body.recipe.despike_method,
        request.app.state.config,
    )
    row = point_row(
        body.row_id,
        body.source.model_dump(mode="json"),
        body.recipe.model_dump(exclude_none=True),
        metadata,
        point_metadata(points[0]),
        spectrum.model_dump(),
    )
    if stored is None:
        return row, None
    source_id, mask = stored
    return row, PointScreening(source_id, mask, spectrum.hydration_masked_positions)


def resolve_row(request: Request, body: RowRequest) -> ResolvedRow:
    starting = body.model_copy(update={"recipe": body.recipe.starting_recipe()})
    screening = None
    try:
        if body.source.kind == "reference":
            metadata, vectors = comparison_reference(
                request,
                body.source.release_id,
                body.source.trace_revision_id,
                region=body.recipe.region,
                level=body.recipe.level,
                expected_digest=body.expected_source_digest,
            )
            try:
                result = reference_row(
                    body.row_id,
                    body.source.model_dump(),
                    body.recipe.model_dump(exclude_none=True),
                    metadata.model_dump(mode="json"),
                    vectors,
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        elif body.source.kind == "group":
            result = resolve_group(request, starting)
        else:
            scan, detail = read_scan_detail(request, str(body.source.id))
            metadata = scan_metadata(scan, detail)
            if body.source.kind == "point":
                if (
                    body.recipe.despike_method == "ml"
                    and resolve_spectrum_type(scan) != "dark_subtracted"
                ):
                    raise HTTPException(422, "Stored masks require dark-subtracted spectra")
                result, screening = resolve_point(request, starting, scan, metadata)
            else:
                result = resolve_average(request, starting, scan, metadata)
    except StepError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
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
    if body.source.kind == "reference" and body.recipe.level != "base":
        return result
    try:
        steps = interactive_steps(request.app.state.config)
        recipe = body.recipe.model_dump(mode="json", exclude_none=True)
        fitting = recipe.pop("fitting", None)
        prepared = process_row(result, recipe, steps)
        if body.expected_input_digest and prepared.result_digest != body.expected_input_digest:
            raise HTTPException(409, "Fit input changed. Review the processing steps.")
        return fit_row(prepared, fitting, steps, screening) if fitting else prepared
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
            "figure": ARTWORK,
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


def archive_chunks(archive):
    with archive:
        while chunk := archive.read(128 * 1024):
            yield chunk


@router.post("/export")
async def comparison_export_file(
    request: Request,
    body: ExportRequest,
    claims: TokenClaims = Depends(require_authenticated_request),
):
    """Replay with fresh authorization. The reviewed figure and account must still match."""
    actor = verified_account(request, claims)
    admit(request, len(body.rows))
    cancel = comparison_export.RenderJob()

    async def watch_client():
        # The body is decoded. A disconnect stops processing between rows,
        # during the child render or while writing the bounded CSV.
        while True:
            if (await request.receive())["type"] == "http.disconnect":
                cancel.set()
                return

    watcher = asyncio.create_task(watch_client())
    try:
        return await run_in_threadpool(prepare_export, request, body, actor, cancel)
    finally:
        cancel.set()
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher


def prepare_export(request, body, actor, cancel):
    slots = request.app.state.comparison_slots
    if not slots.acquire(blocking=False):
        raise HTTPException(429, "Figure renderer busy", headers={"Retry-After": "2"})
    try:
        cancel.start()
        started = comparison_export.utc_now()
        rows = []
        # The points whose O-H fit was reviewed. Any row of such a point reads
        # the mask, also one without a fit that comes first.
        reviewed = {
            (item.request.source.id, item.request.source.point_index)
            for item in body.rows
            if item.request.source.kind == "point"
            and item.request.recipe.fitting
            and item.request.recipe.fitting.domain == "hydration"
        }
        with read_snapshot(request):
            for item in body.rows:
                comparison_export.check_cancel(cancel)
                source = item.request.source
                hydration_point = (
                    source.kind == "point" and (source.id, source.point_index) in reviewed
                )
                try:
                    result = resolve_row(request, item.request)
                except HTTPException as exc:
                    # Only a successful row has a digest to review. A point
                    # that is now refused has changed, for example its mask.
                    if exc.status_code == 422 and hydration_point:
                        raise HTTPException(409, RESULT_CHANGED) from exc
                    raise
                if (
                    result.node.selection.get("membership_incomplete")
                    and not item.request.membership_reviewed
                ):
                    raise HTTPException(422, "Check membership before exporting this group.")
                if result.node.fit and result.node.fit.status == "failed":
                    # Replacing or removing a point's O-H mask can make the
                    # next fit fail. Ask to refresh before reporting that failure.
                    if (
                        source.kind != "point"
                        or item.request.recipe.fitting.domain != "hydration"
                        or result.result_digest == item.result_digest
                    ):
                        raise HTTPException(422, "Retry or cancel the failed fit before export.")
                if result.result_digest != item.result_digest:
                    raise HTTPException(409, RESULT_CHANGED)
                rows.append(result)
                comparison_export.check_graph(rows)
        comparison_export.check_cancel(cancel)
        completed = comparison_export.utc_now()
        download = body.mode == "download"
        proof = comparison_export.render(
            rows,
            body.revision,
            actor,
            body.display.model_dump(),
            [f.model_dump() for f in body.outputs],
            download,
            cancel,
        )
        if download and proof.digest != body.expected_proof_digest:
            raise HTTPException(409, "Figure or account changed. Review the proof again.")
        comparison_export.check_cancel(cancel)
        archive = comparison_export.bundle(rows, proof, actor, started, completed, cancel)
        if not download:
            return {
                "schema_version": API_SCHEMA_VERSION,
                "revision": body.revision,
                "proof_digest": proof.digest,
                "account": actor,
                "display": proof.display,
                "preview_svg": proof.svg,
                "preview_png": proof.png,
                "outputs": proof.outputs,
                "warnings": list(
                    dict.fromkeys(
                        [w for row in rows for w in row.node.warnings] + proof.display.warnings
                    )
                ),
            }
        return StreamingResponse(
            archive_chunks(archive),
            media_type="application/zip",
            headers={
                "Content-Disposition": 'attachment; filename="comparison.zip"',
                "Content-Length": str(archive.getbuffer().nbytes),
            },
        )
    except comparison_export.OutputLimit as exc:
        raise HTTPException(413, str(exc)) from exc
    except comparison_export.Canceled as exc:
        raise HTTPException(408, "Comparison canceled") from exc
    except comparison_export.RenderUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except comparison_export.Refused as exc:
        raise HTTPException(422, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(503, "Figure renderer unavailable") from exc
    finally:
        slots.release()
