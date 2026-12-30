"""Re-resolving sources must distinguish changes of data and numerical version."""

import io
import json
import zipfile
import zlib

import numpy as np
import pytest

from sherloc_pipeline.database.connection import get_session_factory
from sherloc_pipeline.database.models import SpectrumORM
from sherloc_pipeline.models.comparison import Comparison
from sherloc_pipeline.services import spectrum_provenance
from sherloc_pipeline.services.comparison import array_sha256
from sherloc_pipeline.visualization.comparison import read_bundle
from tests.unit.web.synthetic_scans import synthetic_id
from tests.unit.web.test_compare import (
    api as api,
    database as database,
    enforce_reads as enforce_reads,
    point_request,
    resolved_export,
    reviewed_download,
)
from tests.unit.web.test_compare_averages import average_request
from tests.unit.web.test_compare_fit import fit_request
from tests.unit.web.test_compare_groups import group_request
from tests.unit.web.test_compare_processing import corrected_request, result


@pytest.mark.asyncio
async def test_native_and_signal_digests_survive_a_different_local_key_and_version(
    api, database, monkeypatch
):
    body = point_request()
    async with api() as client:
        original = await result(client, body)
        with get_session_factory(database).begin() as db:
            stored = db.get(SpectrumORM, synthetic_id(9000, 0, "R1"))
            stored.id = synthetic_id(9000, 0, "replacement")
        moved = await result(client, body)
        monkeypatch.setattr(spectrum_provenance, "__version__", "synthetic-version")
        upgraded = await result(client, body)
    assert original["identity"] == {
        "scan_name": "synthetic_detail_1",
        "sol": 9000,
        "point_index": 0,
    }
    assert len({row["source_digest"] for row in (original, moved, upgraded)}) == 3
    assert upgraded["provenance"]["application"]["version"] == "synthetic-version"
    for key in ("identity", "native_digest", "input_digest", "signal_digest"):
        assert original[key] == moved[key] == upgraded[key]


@pytest.mark.asyncio
async def test_changed_contributor_changes_the_group_source_even_if_trimmed_away(api, database):
    body = group_request(method="trim_mean")
    async with api() as client:
        previous = await result(client, body)
        with get_session_factory(database).begin() as db:
            stored = db.get(SpectrumORM, synthetic_id(9001, 2, "R1"))
            values = np.frombuffer(zlib.decompress(stored.intensities), dtype="f4").copy()
            values[123] += 21
            stored.intensities = zlib.compress(values.tobytes())
        current = await result(client, body)
    assert previous["native_digest"] != current["native_digest"]
    assert current["identity"] == previous["identity"]
    assert [m["sol"] for m in current["identity"]["members"]] == [9000, 9001, 9002]
    for i in range(3):
        before = previous["selection"]["members"][i]
        after = current["selection"]["members"][i]
        assert (before["native_digest"] != after["native_digest"]) == (i == 1)


@pytest.mark.asyncio
async def test_unscaled_output_can_be_compared_without_repeating_a_saved_fit(
    api, enforce_reads, tmp_path
):
    body = corrected_request(point_request())
    async with api() as client:
        base = await result(client, body)
        export, rows = await resolved_export(
            client, [fit_request(body, "minerals", base), average_request(row_id="second")]
        )
        _, data = await reviewed_download(client, export)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        doc = Comparison.model_validate_json(z.read("metadata.json"))
        for name in ("metadata.json", "spectra.csv"):
            (tmp_path / name).write_bytes(z.read(name))
    read_bundle(tmp_path)
    changed = doc.model_dump()
    changed["configuration"]["signal_digests"][rows[0]["row_id"]] = "0" * 64
    (tmp_path / "metadata.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="unscaled signal digest"):
        read_bundle(tmp_path)
    assert rows[0]["signal_digest"] == base["signal_digest"] == array_sha256(base["y"])
    assert rows[0]["result_digest"] != base["result_digest"]
    for row in rows:
        node = next(n for n in doc.nodes if n.id == row["row_id"])
        assert row["identity"] == node.source["identity"]
        assert doc.configuration["signal_digests"][node.id] == row["signal_digest"]
        assert doc.configuration["native_digests"][node.id] == row["native_digest"]
