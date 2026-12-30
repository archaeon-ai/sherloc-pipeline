"""Every consumer of a despike mask must ignore newer hydration rows."""

from datetime import datetime, timedelta, timezone

import numpy as np

from sherloc_pipeline.config import load_config
from sherloc_pipeline.core.hydration_mask import MASK_METHOD, NOT_MEASURED_METHOD
from sherloc_pipeline.database.connection import get_session_factory
from sherloc_pipeline.database.models import CosmicRayMaskORM, ScanORM
from sherloc_pipeline.services.cr_masks import CRMaskService
from sherloc_pipeline.services.fluor_backfill import scans_with_masks
from sherloc_pipeline.services.fluor_inputs import load_fluorescence_inputs, rebuild_despiked_rows
from sherloc_pipeline.services.map_hydration import stored_masks
from sherloc_pipeline.services.spectral import SpectralPlotRequest, SpectralService
from sherloc_pipeline.web.routes.scans import _count_ml_masks
from sherloc_pipeline.web.routes.spectra import collect_average_inputs, load_point_spectrum
from tests.unit.web.synthetic_scans import synthetic_id
from tests.unit.web.test_compare import SCAN, database as database


def test_latest_machine_mask_for_all_readers(database, tmp_path, monkeypatch):
    cfg = load_config()
    db = tmp_path / "synthetic.db"
    monkeypatch.setenv("SHERLOC_DB_PATH", str(db))
    request = SpectralPlotRequest(sol="9000", target="Synthetic_rock_A", scan="synthetic_detail_1")
    pid = synthetic_id(9000, 0)
    sid = synthetic_id(9000, 0, "R1")
    create = get_session_factory(database)
    channels = {"R1": [100], "R2": [620], "R3": [1800]}

    def write(session, region, method, indices, when):
        session.add(CosmicRayMaskORM(
            id=synthetic_id(9000, region, method), spectrum_id=synthetic_id(9000, 0, region),
            method=method, model_sha256="a"*64, tau=3, channel_indices=indices,
            n_flagged=len(indices), created_at=when,
        ))

    with create.begin() as session:
        then = datetime(2000, 1, 1, tzinfo=timezone.utc)
        for region, indices in channels.items():
            write(session, region, "ml_v2", indices, then + timedelta(days=1))
            write(session, region, "ml_v1", [indices[0] + 5], then)
        session.flush()
        assert rebuild_despiked_rows(session, SCAN, cfg)["despiked_rows_written"] == 3
        original = load_fluorescence_inputs(session, [pid])[pid]
        assert original["despiked"]

    with create.begin() as session:
        write(session, "R1", MASK_METHOD, [400], datetime.now(timezone.utc))
        write(session, "R1", NOT_MEASURED_METHOD, [399, 400], datetime.now(timezone.utc))

    with create.begin() as session:
        scan = session.get(ScanORM, SCAN)
        assert _count_ml_masks(session, SCAN) == 6
        assert {m.method for m in CRMaskService.get_masks_for_spectra(session, [sid])[sid]} == {"ml_v1", "ml_v2"}
        assert CRMaskService.get_masks_for_spectra(session, [sid], method=MASK_METHOD)[sid][0].channel_indices == [400]
        machine, hydration = stored_masks(session, {pid: sid})[pid]
        assert machine.method == "ml_v2" and hydration.channel_indices == [400]
        for region in ("R1", "R123"):
            point = load_point_spectrum(session, scan, 0, region, "dark_subtracted", "ml", cfg)
            avg = collect_average_inputs(session, scan, region, "ml", cfg, [0])
            assert point.despike_method == avg.despike.method == "ml_v2"
            assert point.masked_channels == avg.despike.masked_channels
            assert 100 in point.masked_channels and not {105, 399, 400}.intersection(point.masked_channels)

        # The new rows are newer than the despiked spectra as well. Their
        # timestamps must neither stale those spectra nor change a rebuild.
        for rebuild in (False, True):
            if rebuild:
                assert rebuild_despiked_rows(session, SCAN, cfg)["despiked_rows_written"] == 3
            current = load_fluorescence_inputs(session, [pid])[pid]
            assert current["despiked"]
            for region in channels:
                np.testing.assert_array_equal(current["arrays"][region], original["arrays"][region])

    read = SpectralService()._stored_masks_for_scan(request)
    assert read["masks"] == {region: {0: indices} for region, indices in channels.items()}
    assert [r[0] for r in scans_with_masks(db)] == [SCAN]


def test_compare_group_still_reports_an_unscreened_r1_parent(database):
    from types import SimpleNamespace

    from sherloc_pipeline.database.models import ScanPointORM, SpectrumORM
    from sherloc_pipeline.web.routes.compare import group_mask_gaps

    with get_session_factory(database).begin() as session:
        scan = session.get(ScanORM, SCAN)
        spectra = session.query(SpectrumORM).join(ScanPointORM).filter(ScanPointORM.scan_id == SCAN).all()
        missing = synthetic_id(9000, 1, "R1")
        for spectrum in spectra:
            session.add(CosmicRayMaskORM(
                id=synthetic_id(9000, "mask", spectrum.id), spectrum_id=spectrum.id,
                method=MASK_METHOD if spectrum.id == missing else "ml_test",
                model_sha256="a" * 64, tau=3, channel_indices=[], n_flagged=0,
            ))
        session.flush()
        recipe = SimpleNamespace(region="R123", despike_method="ml")
        assert group_mask_gaps(session, [scan], recipe) == ("R1",)
        session.add(CosmicRayMaskORM(
            id=synthetic_id(9000, "extra"), spectrum_id=missing, method="ml_test",
            model_sha256="a" * 64, tau=3, channel_indices=[], n_flagged=0,
        ))
        session.flush()
        assert group_mask_gaps(session, [scan], recipe) == ()
