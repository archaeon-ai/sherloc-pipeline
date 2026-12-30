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
