"""Read route: the batch's stored Raman bands at one scan point."""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request

from sherloc_pipeline.database.models import (
    FittedPeakORM,
    ScanORM,
    ScanPointORM,
    SpectrumORM,
)
from sherloc_pipeline.web.data_access import DataAccessService
from sherloc_pipeline.web.peak_display import RAMAN_MODALITIES, display_min_snr
from sherloc_pipeline.web.schemas import StoredBandDTO, StoredBandsResponse

router = APIRouter(prefix="/api", tags=["stored-bands"])

STORED_BANDS_NOTE = (
    "Bands the batch stored at this point, down to the storage floor. The store does not "
    "record whether a domain was assessed at a point: a point the batch did not assess "
    "(for hydration, a rising baseline or a low pre-fit signal-to-noise ratio) and a point "
    "where it found no band both have no stored bands."
)


@router.get("/scans/{scan_id}/points/{idx}/stored-bands", response_model=StoredBandsResponse)
def get_stored_bands(
    request: Request,
    scan_id: str,
    idx: int,
    domain: Optional[str] = Query(None, description="minerals, organics or hydration; all three when absent"),
) -> StoredBandsResponse:
    """Return the stored ``fitted_peaks`` rows of the Raman domains at one point."""
    if domain is not None and domain not in RAMAN_MODALITIES:
        raise HTTPException(status_code=400, detail=f"domain must be one of {', '.join(RAMAN_MODALITIES)}")
    session = request.state.db
    scan = session.query(ScanORM).filter(ScanORM.id == scan_id).first()
    if scan is None:
        raise HTTPException(status_code=404, detail="Scan not found")
    DataAccessService(
        access_mode=getattr(request.app.state, "access_mode", "internal"),
        public_release_index=getattr(request.app.state, "public_release_index", None),
    ).validate_scan_access(scan)

    point = (
        session.query(ScanPointORM.id)
        .filter(ScanPointORM.scan_id == scan_id, ScanPointORM.point_index == idx)
        .first()
    )
    if point is None:
        raise HTTPException(status_code=404, detail=f"Point {idx} not found in this scan")

    modalities = (domain,) if domain is not None else RAMAN_MODALITIES
    rows = (
        session.query(FittedPeakORM)
        .join(SpectrumORM, FittedPeakORM.spectrum_id == SpectrumORM.id)
        .filter(SpectrumORM.scan_point_id == point.id, FittedPeakORM.fit_modality.in_(modalities))
        .order_by(FittedPeakORM.fit_modality, FittedPeakORM.center_cm1)
        .all()
    )
    floor = display_min_snr(getattr(request.app.state, "config", None))
    bands = [
        StoredBandDTO(
            fit_modality=r.fit_modality,
            center_cm1=r.center_cm1,
            amplitude=r.amplitude,
            fwhm_cm1=r.fwhm_cm1,
            area=r.area,
            snr=r.snr,
            fit_quality=r.fit_quality,
            mineral_assignment=r.mineral_assignment,
            kept_by=r.kept_by,
            aicc_gain=r.aicc_gain,
            step_p=r.step_p,
            fwhm_at_cap=r.fwhm_at_cap,
            cr_mask_review=r.cr_mask_review,
            shown=r.snr is None or r.snr >= floor,
        )
        for r in rows
    ]
    return StoredBandsResponse(
        scan_id=scan_id, point_index=idx, display_min_snr=floor, bands=bands, note=STORED_BANDS_NOTE,
    )
