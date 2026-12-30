"""A completed unscreened fit must not inherit a previous measurement status."""

import json
from uuid import uuid4

from sherloc_pipeline.core.hydration_mask import HYDRATION_METHODS
from sherloc_pipeline.database.connection import get_session
from sherloc_pipeline.database.models import CosmicRayMaskORM
from tests.unit.services.test_raman_persistence import (
    _call_persist_raman,
    _make_service,
    engine as engine,
    populated_db as populated_db,
    results_all as results_all,
)


def test_unmasked_run_retires_only_previous_hydration_rows(populated_db, results_all):
    db, spectra, _ = populated_db
    service = _make_service(db)
    methods = {"ml_test", *HYDRATION_METHODS}
    with get_session(db) as session:
        for method in methods:
            session.add(CosmicRayMaskORM(
                id=str(uuid4()), spectrum_id=spectra[0], method=method,
                model_sha256="a" * 64, tau=3, channel_indices=[401], n_flagged=1,
            ))

    def stored():
        with get_session(db) as session:
            return {row.method for row in session.query(CosmicRayMaskORM)}

    path = next((results_all / "hydration_fit").glob("*_fit_run.json"))
    marker = json.loads(path.read_text())
    for inputs in ({"despiked": True}, {"hydration_mask": "b" * 64}):
        path.write_text(json.dumps({**marker, "input": inputs}))
        _call_persist_raman(service, results_all, "hydration")
        assert stored() == methods
    path.write_text(json.dumps({**marker, "input": {"hydration_mask": None}}))
    _call_persist_raman(service, results_all, "hydration")
    assert stored() == {"ml_test"}


def test_replaying_mask_writes_repairs_a_partial_run(tmp_path):
    from sherloc_pipeline.core.hydration_mask import MASK_METHOD, NOT_MEASURED_METHOD, HydrationMaskConfig
    from sherloc_pipeline.database.connection import get_engine, create_all_tables, get_session_factory
    from sherloc_pipeline.services.cr_masks import CRMaskService
    from tests.unit.web.synthetic_scans import add_synthetic_scans

    db = tmp_path / "synthetic.db"
    db_engine = get_engine(db)
    create_all_tables(db_engine)
    factory = get_session_factory(db_engine)
    with factory.begin() as session:
        add_synthetic_scans(session, [("Synthetic", 1, 3, 50)])
    scan = dict(sol="0001", target="Synthetic", scan="synthetic_detail_1", database_path=db)
    cfg = HydrationMaskConfig()
    service = CRMaskService()

    def save(method, channels):
        tau = cfg.outlier_min if method == MASK_METHOD else cfg.band_channels_min
        service.persist_masks(**scan, despike_metadata={
            "method": method, "model_sha256": cfg.digest(), "tau": {"R1": tau},
            "masks": {str(i): {"R1": indices} for i, indices in enumerate(channels)},
        })

    def snapshot():
        with factory.begin() as session:
            rows = session.query(CosmicRayMaskORM).all()
            values = {
                (r.spectrum_id, r.method): (r.tau, r.model_sha256, r.channel_indices, r.n_flagged) for r in rows
            }
            assert len(values) == len(rows)
            return {r.id for r in rows}, values

    # The previous fit had assessed all three points. The next one skips the third.
    save(NOT_MEASURED_METHOD, [[410], [], [430]])
    for _ in range(2):
        save(MASK_METHOD, [[400, 401], [], [420]])
    assert service.get_masks_for_scan(**scan, method=NOT_MEASURED_METHOD)["R1"][2] == [430]
    save(NOT_MEASURED_METHOD, [[399, 400, 401], [], None])
    old_ids, first = snapshot()
    assert len(first) == 5 and all(val[1] == cfg.digest() for val in first.values())
    assert service.get_masks_for_scan(**scan, method=NOT_MEASURED_METHOD) == {"R1": {0: [399, 400, 401], 1: []}}
    save(MASK_METHOD, [[400, 401], [], [420]])
    save(NOT_MEASURED_METHOD, [[399, 400, 401], [], None])
    new_ids, second = snapshot()
    assert old_ids.isdisjoint(new_ids) and first == second
    db_engine.dispose()


def test_retirement_only_touches_selected_r1_parents(tmp_path):
    from sherloc_pipeline.core.hydration_mask import MASK_METHOD
    from sherloc_pipeline.database.connection import get_engine, create_all_tables, get_session_factory
    from sherloc_pipeline.database.models import SpectrumORM
    from sherloc_pipeline.services.cr_masks import CRMaskService
    from tests.unit.web.synthetic_scans import add_synthetic_scans, synthetic_id

    db_engine = get_engine(tmp_path / "synthetic.db")
    create_all_tables(db_engine)
    factory = get_session_factory(db_engine)
    with factory.begin() as session:
        add_synthetic_scans(session, [("Synthetic", 1, 3, 50)])
        pid = synthetic_id(1, 0)
        parent = synthetic_id(1, 0, "R1")
        active = SpectrumORM(id=str(uuid4()), scan_point_id=pid, region="R1",
                             spectrum_type="active", processing_level="raw", intensities=b"")
        session.add(active)
        session.flush()
        ids = {parent, synthetic_id(1, 1, "R1"), synthetic_id(1, 0, "R2"), active.id}
        for sid in ids:
            session.add(CosmicRayMaskORM(
                id=str(uuid4()), spectrum_id=sid, method=MASK_METHOD, model_sha256="a" * 64,
                tau=5, channel_indices=[], n_flagged=0,
            ))
        session.flush()
        CRMaskService.clear_hydration_rows(session, [pid])
        assert {row.spectrum_id for row in session.query(CosmicRayMaskORM)} == ids - {parent}
    CosmicRayMaskORM.__table__.drop(db_engine)
    with factory.begin() as session:
        CRMaskService.clear_hydration_rows(session, [pid])
    db_engine.dispose()
