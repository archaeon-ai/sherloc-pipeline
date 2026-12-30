"""One preparation and reduction path for Workbench and comparison averages."""

import csv
import io
import zipfile
import zlib
from collections import defaultdict

import numpy as np
import pytest

from sherloc_pipeline.core.calibration import calculate_loupe_wavelength_wavenumber
from sherloc_pipeline.database.connection import get_session_factory
from sherloc_pipeline.database.models import CosmicRayMaskORM, ScanORM, ScanPointORM, SpectrumORM
from sherloc_pipeline.models.comparison import Comparison
from tests.unit.web.synthetic_scans import add_synthetic_scans, synthetic_id
from tests.unit.web.test_compare import (
    ROW,
    SCAN,
    api as api,
    database as database,
    enforce_reads as enforce_reads,
    point_request,
    resolved_export,
    reviewed_download,
    check_svg_vertices,
)


def average_request(
    indices=None, method="trim_mean", trim=None, sol=9000, row_id="r1", cleaning="none"
):
    body = point_request(sol, 0, cleaning, row_id)
    source = {"kind": "scan", "id": synthetic_id(sol), "average": {"method": method}}
    if trim is not None:
        source["average"]["trim_pct"] = trim
    if indices is not None:
        source.update(kind="subset", point_indices=indices)
    body["source"] = source
    return body


async def compare_workbench(client, body):
    source = body["source"]
    params = {
        "averaging_method": source["average"]["method"],
        "region": body["recipe"]["region"],
        "despike_method": body["recipe"]["despike_method"],
    }
    if "trim_pct" in source["average"]:
        params["trim_pct"] = source["average"]["trim_pct"]
    path = "/api/spectra/" + source["id"]
    if source["kind"] == "scan":
        original = await client.get(path + "/average", params=params)
    else:
        original = await client.post(
            path + "/subset", json={**params, "point_indices": source["point_indices"]}
        )
    assert original.status_code == 200, original.text
    response = await client.post(ROW, json=body)
    assert response.status_code == 200, response.text
    row, expected = response.json(), original.json()
    assert row["source_digest"] == expected["provenance"]["source_digest"]
    assert row["provenance"] == expected["provenance"]
    assert row["y"] == expected["intensity"]
    assert row["x"] == expected["wavenumber"]
    assert row["wavelength"] == expected["wavelength"]
    assert row["channel_indices"] == expected["channel_indices"]
    assert row["selection"]["n_used"] == expected["n_points_averaged"]
    info = row["selection"]["average"]
    assert info["effective_trim_pct_per_tail"] == expected["effective_trim_pct_per_tail"]
    assert info["m_trimmed_per_tail"] == expected["m_trimmed_per_tail"]
    assert "masked_positions" not in row and "masked_channels" not in row
    return row


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "trim"),
    [
        ("mean", None),
        ("median", None),
        ("trim_mean", None),
        ("trim_mean", 0.0),
        ("trim_mean", 0.1),
        ("trim_mean", 0.49),
    ],
)
async def test_all_counts_and_cut_per_tail(database, api, method, trim):
    sizes = [1, 2, 3, 12, 49, 100]
    with get_session_factory(database).begin() as session:
        add_synthetic_scans(session, [("Synthetic size series", 9200 + n, n, 300) for n in sizes])
    async with api() as client:
        for n in sizes:
            for indices in (None, list(range(n))[::-1]):
                row = await compare_workbench(
                    client, average_request(indices, method, trim, 9200 + n)
                )
                selection = row["selection"]
                assert selection["n_used"] == selection["n_requested"] == n
                assert selection["omitted_indices"] == []
                if indices is not None:
                    assert selection["contributor_indices"] == indices
                info = selection["average"]
                expected = 0
                if method == "trim_mean" and n >= 3:
                    expected = max(1, int(n * (0.02 if trim is None else trim)))
                assert info["cut_per_tail"] == expected
                assert info["plain_mean_fallback"] == (method == "trim_mean" and n < 3)
                assert info["requested_trim_pct"] == trim
                assert info["resolved_trim_pct"] == (
                    (0.02 if trim is None else trim) if method == "trim_mean" else None
                )
                if trim == 0 and n >= 3:
                    assert any("Zero percent" in warning for warning in row["warnings"])
                if info["plain_mean_fallback"]:
                    assert row["path"][-1] == "Mean"


@pytest.mark.asyncio
async def test_trim_guard_reports_plain_mean_for_excessive_configured_cut(api, fake_config):
    fake_config.preprocessing["trim_mean_baseline_pct"] = 0.5
    async with api() as client:
        row = await compare_workbench(client, average_request())
        mean = await compare_workbench(client, average_request(method="mean"))
        assert row["y"] == mean["y"]
        info = row["selection"]["average"]
        assert info["m_trimmed_per_tail"] == 6
        assert info["cut_per_tail"] == 0 and info["plain_mean_fallback"]
        assert row["warnings"] == ["No values removed. Mean used."]


@pytest.mark.asyncio
async def test_auto_that_resolves_to_zero_trim_carries_the_zero_warning(api, fake_config):
    fake_config.preprocessing["trim_mean_baseline_pct"] = 0.0
    async with api() as client:
        row = await compare_workbench(client, average_request())
        info = row["selection"]["average"]
        assert info["requested_trim_pct"] is None and info["resolved_trim_pct"] == 0
        assert info["cut_per_tail"] == 1
        assert any("Zero percent" in warning for warning in row["warnings"])


@pytest.mark.asyncio
async def test_exact_mixed_laser_and_stored_empty_mask_coverage(api, database):
    with get_session_factory(database).begin() as session:
        session.get(ScanPointORM, synthetic_id(9000, 4)).photodiode_mean = None
        for idx, indices in ((0, []), (9, [155])):
            session.add(
                CosmicRayMaskORM(
                    id=synthetic_id(9000, "mask", idx),
                    spectrum_id=synthetic_id(9000, idx, "R1"),
                    method="ml_synthetic",
                    model_sha256="a" * 64,
                    tau=0.2,
                    channel_indices=indices,
                    n_flagged=len(indices),
                )
            )
    async with api() as client:
        row = await compare_workbench(client, average_request([9, 4, 0], cleaning="ml"))
        assert row["selection"]["ml_covered"] == 2
        assert row["selection"]["laser_normalized"] == 2
        assert row["path"] == ["ML 2/3", "Mixed · LN 2/3", "Trimmed mean"]
        assert row["level"] == "mixed"
        assert row["steps"][0]["status"] == row["steps"][1]["status"] == "partial"
        assert row["provenance"]["processing_chain"][1]["missing_indices"] == [4]
        assert row["provenance"]["processing_chain"][1]["max_photodiode"] == 1033


@pytest.mark.asyncio
async def test_archive_data_keeps_its_stored_basis(api, database):
    wl, _ = calculate_loupe_wavelength_wavenumber(2148)
    with get_session_factory(database).begin() as session:
        scan = session.get(ScanORM, SCAN)
        scan.data_source = "pds4"
        scan.shots_per_point = None
        scan.processing_applied = "laser_normalized"
        for point in scan.scan_points:
            point.photodiode_mean = None
            for sp in point.spectra:
                sp.spectrum_type = "laser_normalized"
                sp.processing_level = "laser_normalized"
                sp.wavelength_source = "pds_embedded"
                sp.wavelengths = zlib.compress(wl.astype("f4").tobytes())
    async with api(mode="public") as client:
        for indices in (None, [0, 1]):
            row = await compare_workbench(client, average_request(indices, method="mean"))
            assert row["path"] == ["norm", "Mean"]
            assert row["selection"]["stored_normalization"]
            assert row["selection"]["laser_normalized"] == row["selection"]["n_used"]
            assert row["steps"][0]["parameters"]["basis"] == "stored"
            assert row["axis"]["source"] == "pds_embedded"


@pytest.mark.asyncio
async def test_missing_spectrum_is_disclosed_and_invalid_membership_is_refused(api, database):
    with get_session_factory(database).begin() as session:
        session.get(SpectrumORM, synthetic_id(9000, 1, "R1")).spectrum_type = "active"
    async with api() as client:
        for indices, n in ((None, 12), ([0, 1, 2], 3)):
            row = await compare_workbench(client, average_request(indices))
            assert row["selection"]["n_requested"] == n
            assert row["selection"]["n_used"] == n - 1
            assert row["selection"]["omitted_indices"] == [1]
        assert (await client.post(ROW, json=average_request([1]))).status_code == 404
        for invalid in ([], [1, 1], [2, 200], [-1], [True]):
            assert (await client.post(ROW, json=average_request(invalid))).status_code == 422
        for invalid in (
            average_request(method="mean", trim=0),
            average_request(trim=0.5),
            average_request(trim=-0.1),
        ):
            assert (await client.post(ROW, json=invalid)).status_code == 422
        # A real point beyond the declared count is accessible on its own.
        # Workbench's subset rule still applies to an explicit average.
        assert (await client.post(ROW, json=point_request(9012, 7))).status_code == 200
        for sparse in ([2], [0, 7]):
            assert (
                await client.post(ROW, json=average_request(sparse, sol=9012))
            ).status_code == 422
        scan = await compare_workbench(client, average_request(sol=9012))
        assert scan["selection"]["omitted_indices"] == []
        assert scan["selection"]["contributor_indices"] == [0, 1, 3, 4, 5, 6, 7]


@pytest.mark.asyncio
async def test_export_has_only_actual_contributors_and_shares_identical_points(api, enforce_reads):
    async with api() as client:
        body, results = await resolved_export(
            client,
            [
                average_request([0, 4, 9], trim=0, row_id="subset"),
                point_request(index=0, row_id="single"),
                average_request([0], row_id="singleton"),
                average_request(row_id="scan"),
            ],
        )
        assert results[1]["y"] == results[2]["y"]
        assert results[1]["source_digest"] != results[2]["source_digest"]
        _, data = await reviewed_download(client, body)
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        metadata = Comparison.model_validate_json(bundle.read("metadata.json"))
        records = list(csv.DictReader(io.StringIO(bundle.read("spectra.csv").decode())))
        check_svg_vertices(bundle.read("figure.svg"), metadata, records)
    nodes = {n.id: n for n in metadata.nodes}
    assert len(nodes) == 15
    assert nodes["singleton"].parents == ["single"]
    assert len(nodes["scan"].parents) == 12
    assert nodes["subset"].parents[0] == "single"
    assert nodes["subset"].steps[-1].inputs == nodes["subset"].parents
    assert all(nodes[k].kind == "point" and not nodes[k].parents for k in nodes["scan"].parents)
    # despiked_y is reserved for the output of a later modz step. The CSV
    # never carries a spike marker or a per-channel union of stored masks.
    assert not any(
        "spike" in column or "mask" in column
        for column in metadata.csv.columns
        if column != "despiked_y"
    )
    assert all(not sample["despiked_y"] for sample in records)
    values = defaultdict(list)
    for sample in records:
        values[sample["node_id"]].append(float(sample["y"]))
        if not sample["trace_order"]:
            assert all(not sample[k] for k in ("plot_y", "scale", "offset", "plot_fit_y"))
            assert not nodes[sample["node_id"]].curve_sha256
    expected = np.median([values[k] for k in nodes["subset"].parents], axis=0)
    np.testing.assert_array_equal(values["subset"], expected)
    for key, row in zip(metadata.display.order, results, strict=True):
        assert values[key] == row["y"]


@pytest.mark.asyncio
async def test_export_keeps_each_recipe_of_shared_samples_in_either_order(api, database):
    wl, _ = calculate_loupe_wavelength_wavenumber(2148)
    with get_session_factory(database).begin() as session:
        scan = session.get(ScanORM, SCAN)
        scan.data_source = "pds4"
        scan.shots_per_point = None
        scan.processing_applied = "laser_normalized"
        for point in scan.scan_points:
            for sp in point.spectra:
                sp.spectrum_type = "laser_normalized"
                sp.processing_level = "laser_normalized"
                sp.wavelength_source = "pds_embedded"
                sp.wavelengths = zlib.compress(wl.astype("f4").tobytes())
    requests = [
        average_request([0, 1], cleaning="ml", row_id="cleaned"),
        average_request([0, 2], row_id="plain"),
    ]
    exports = []
    async with api() as client:
        for ordered in (requests, requests[::-1]):
            body, _ = await resolved_export(client, ordered)
            _, data = await reviewed_download(client, body)
            with zipfile.ZipFile(io.BytesIO(data)) as bundle:
                metadata = Comparison.model_validate_json(bundle.read("metadata.json"))
            exports.append({n.id: n.model_dump(exclude={"curve_sha256"}) for n in metadata.nodes})
    nodes = exports[0]
    assert exports[1] == nodes
    for row_id, method in (("cleaned", "ml"), ("plain", "none")):
        parents = [nodes[key] for key in nodes[row_id]["parents"]]
        assert [p["selection"]["recipe"]["despike_method"] for p in parents] == [method] * 2
        assert all(("Stored mask unavailable" in p["warnings"]) == (method == "ml") for p in parents)


@pytest.mark.asyncio
async def test_duplicate_stored_contributors_are_refused(database, api):
    with get_session_factory(database).begin() as session:
        original = session.get(SpectrumORM, synthetic_id(9000, 0, "R1"))
        session.add(
            SpectrumORM(
                id=synthetic_id(9000, 0, "duplicate"),
                scan_point_id=original.scan_point_id,
                region=original.region,
                spectrum_type=original.spectrum_type,
                processing_level=original.processing_level,
                intensities=original.intensities,
            )
        )
    async with api() as client:
        for indices in (None, [0, 1, 2]):
            response = await client.post(ROW, json=average_request(indices))
            assert response.status_code == 422
            assert "Duplicate spectra" in response.text


@pytest.mark.asyncio
async def test_actual_repaired_values_are_exported_without_an_independent_point_read(
    database, api, monkeypatch
):
    from sherloc_pipeline.web.routes import compare

    def forbid(*args, **kwargs):
        pytest.fail("Contributors must come from the original preparation")

    monkeypatch.setattr(compare, "load_point_spectrum", forbid)
    with get_session_factory(database).begin() as session:
        session.add(
            CosmicRayMaskORM(
                id=synthetic_id(9000, "mask", 0),
                spectrum_id=synthetic_id(9000, 0, "R1"),
                method="ml_synthetic",
                model_sha256="a" * 64,
                tau=0.2,
                channel_indices=[160],
                n_flagged=1,
            )
        )
        session.get(SpectrumORM, synthetic_id(9000, 1, "R1")).spectrum_type = "active"
    async with api() as client:
        expected = (await client.get(f"/api/spectra/{SCAN}/point/0?despike_method=ml")).json()
        body, results = await resolved_export(
            client, [average_request([4, 1, 0], method="mean", cleaning="ml")]
        )
        assert results[0]["selection"]["omitted_indices"] == [1]
        _, data = await reviewed_download(client, body)
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        metadata = Comparison.model_validate_json(bundle.read("metadata.json"))
        records = list(csv.DictReader(io.StringIO(bundle.read("spectra.csv").decode())))
    assert len(metadata.nodes) == 3
    assert [n.source["point"]["point_index"] for n in metadata.nodes[:-1]] == [4, 0]
    assert metadata.nodes[1].source["provenance"] == expected["provenance"]
    assert [
        float(s["input_y"]) for s in records if s["node_id"] == metadata.nodes[1].id
    ] == expected["intensity"]
