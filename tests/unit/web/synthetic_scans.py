"""Synthetic detail scans for testing selection, normalization and averaging."""

import zlib
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from sqlalchemy.orm import Session

from sherloc_pipeline.core.calibration import calculate_loupe_wavelength_wavenumber
from sherloc_pipeline.database.models import ScanORM, ScanPointORM, SolORM, SpectrumORM

# Point counts and shots per point. The second target includes two scans
# without a recorded exposure and a scan with a gap in the point indices.
SCANS = (
    ("Synthetic rock A", 9000, 12, 300),
    ("Synthetic rock A", 9001, 9, 500),
    ("Synthetic rock A", 9002, 11, 900),
    ("Synthetic rock B", 9010, 10, None),
    ("Synthetic rock B", 9011, 8, None),
    ("Synthetic rock B", 9012, 7, 500),
)


def synthetic_id(sol: int, *keys: int | str) -> str:
    """Stable identifiers for the scan, its points and their detector regions."""
    return str(uuid5(NAMESPACE_URL, "/".join(map(str, ("synthetic", sol, *keys)))))


def _signals(sol, n, shots):
    wavelength, shift = calculate_loupe_wavelength_wavenumber(2148)
    rng = np.random.default_rng(sol)
    # Centers, amplitudes and widths are invented. Generate samples on the
    # native detector channels so every read uses the usual calibration.
    bands = (
        [(1015, 1, 38), (1135, 0.25, 45), (3420, 0.8, 260)]
        if sol < 9010
        else [(1086, 1, 36), (840, 0.45, 60), (1590, 0.35, 90)]
    )
    background = 0.6 * np.exp(-(((shift - 800) / 420) ** 2)) + 0.25
    for _ in range(n):
        raman = sum(
            rng.uniform(0.25, 1.3)
            * height
            * np.exp(-4 * np.log(2) * ((shift - center) / width) ** 2)
            for center, height, width in bands
        )
        slope = rng.uniform(0.2, 0.5) + rng.uniform(0.1, 0.4) * (shift - 600) / 3400
        fluorescence = 0.8 * np.exp(-(((wavelength - 307) / 12) ** 2))
        yield [
            zlib.compress(
                ((signal + rng.normal(0, 0.045, shift.size)) * shots).astype("f4").tobytes()
            )
            for signal in (raman + slope + background, fluorescence + 0.3, fluorescence + 0.2)
        ]


def add_synthetic_scans(session: Session, scans=SCANS) -> None:
    """Populate an empty test session. The caller owns its transaction."""
    for i, (target, sol, n, shots) in enumerate(scans):
        name = f"synthetic_detail_{i % 3 + 1}"
        scan = ScanORM(
            id=synthetic_id(sol),
            sol=SolORM(sol_number=sol, data_source="loupe"),
            scan_name=name,
            target=target,
            scan_id=f"{sol}_{name}",
            sclk_start=sol * 100,
            n_points=n,
            n_channels=2148,
            shots_per_point=shots,
            laser_wavelength_nm=248.5794,
            processing_applied="N" if i % 2 else None,
            data_source="loupe",
            loupe_metadata={"synthetic": True},
            target_type="mars_target",
            scan_class="primary",
            scan_type="detail",
        )
        session.add(scan)
        for j, signals in enumerate(_signals(sol, n, shots or 500)):
            index = j + 1 if sol == 9012 and j >= 2 else j
            point = ScanPointORM(
                id=synthetic_id(sol, index),
                scan=scan,
                point_index=index,
                photodiode_mean=1000 + 150 * i + 3 * j,
                photodiode_std=5,
                x_pixel=120 + j % 4 * 40,
                y_pixel=100 + j // 4 * 30,
            )
            session.add(point)
            for region, values in zip(("R1", "R2", "R3"), signals, strict=True):
                session.add(
                    SpectrumORM(
                        id=synthetic_id(sol, index, region),
                        scan_point=point,
                        region=region,
                        spectrum_type="dark_subtracted",
                        processing_level="dark_subtracted",
                        intensities=values,
                    )
                )
    session.flush()
