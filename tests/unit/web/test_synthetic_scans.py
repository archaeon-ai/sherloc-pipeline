"""Check the synthetic data against the spectrum service's native representation."""

import numpy as np

from sherloc_pipeline.database.connection import create_all_tables, get_engine, get_session_factory
from sherloc_pipeline.database.models import ScanORM
from sherloc_pipeline.services.spectrum_axes import resolve_spectrum_axes
from tests.unit.web.synthetic_scans import SCANS, add_synthetic_scans


def test_two_synthetic_targets_on_six_sols(tmp_path):
    engine = get_engine(tmp_path / "synthetic.db")
    create_all_tables(engine)
    factory = get_session_factory(engine)
    with factory.begin() as session:
        add_synthetic_scans(session)
    with factory() as session:
        scans = session.query(ScanORM).order_by(ScanORM.sol_number).all()
        assert (
            tuple((s.target, s.sol_number, len(s.scan_points), s.shots_per_point) for s in scans)
            == SCANS
        )
        assert len({max(p.photodiode_mean for p in s.scan_points) for s in scans}) == 6
        for scan in scans:
            assert len(scan.scan_points) == scan.n_points
            points = {p.point_index: p for p in scan.scan_points}
            assert len(points) == scan.n_points
            assert (2 in points) == (scan.sol_number != 9012)
            assert {sp.region for sp in points[0].spectra} == {"R1", "R2", "R3"}
            axes = resolve_spectrum_axes(scan, points[0].spectra, "R123")
            assert len(axes.wavelength) == 2148
            assert np.isfinite(axes.wavenumber).all()
    engine.dispose()
