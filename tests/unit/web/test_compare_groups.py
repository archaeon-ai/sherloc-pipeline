"""Cross-scan reduction, exposure, lineage and replay on synthetic scans."""

import csv
import io
import zipfile
import zlib
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from sherloc_pipeline.core.calibration import calculate_loupe_wavelength_wavenumber
from sherloc_pipeline.database.connection import get_session_factory
from sherloc_pipeline.database.models import ScanORM, ScanPointORM, SpectrumORM
from sherloc_pipeline.models.comparison import Comparison
from sherloc_pipeline.services.comparison_groups import (
    CHECK_MEMBERSHIP,
    MIXED_SHOTS,
    UNKNOWN_SHOTS,
    reduce_members,
)
from sherloc_pipeline.web.routes import spectra
from tests.unit.web.synthetic_scans import add_synthetic_scans, synthetic_id
from tests.unit.web.test_compare import (
    EXPORT,
    ROW,
    api as api,
    database as database,
    enforce_reads as enforce_reads,
    point_request,
    resolved_export,
    reviewed_download,
)
from tests.unit.web.test_compare_averages import average_request
from tests.unit.web.test_compare_processing import (
    background as background,
    corrected_request,
    result,
)


def group_request(
    sols=(9000, 9001, 9002), method="mean", option="all_points", trim=None, row_id="groupA"
):
    body = point_request(row_id=row_id)
    average = {"method": method}
    if trim is not None:
        average["trim_pct"] = trim
    source = {"kind": "group", "option": option, "members": [{"id": synthetic_id(i)} for i in sols]}
    if option == "all_points":
        source["average"] = average
    else:
        source["members"] = [
            {**member, "kind": "scan", "average": average.copy()} for member in source["members"]
        ]
    body["source"] = source
    return body


SOLS = (9200, 9201, 9202)
PER_SHOT = ([1, 9], [2, 3, 4], [5, 6, 7, 35])


def constants(database, counts):
    """Keep a different locally constant photodiode value for each exposure."""
    with get_session_factory(database).begin() as session:
        add_synthetic_scans(
            session,
            [
                ("Synthetic exposure", sol, len(values), shots)
                for sol, values, shots in zip(SOLS, PER_SHOT, counts, strict=True)
            ],
        )
        for i, (sol, values, shots) in enumerate(zip(SOLS, PER_SHOT, counts, strict=True)):
            for index, value in enumerate(values):
                point = session.get(ScanPointORM, synthetic_id(sol, index))
                point.photodiode_mean = 1000 * (1 + i)
                signal = np.full(2148, value * (shots if shots else 1), dtype="f4")
                session.get(
                    SpectrumORM, synthetic_id(sol, index, "R1")
                ).intensities = zlib.compress(signal.tobytes())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("counts", "cases"),
    [
        (
            [300, 500, 900],
            {
                "mean": (900 * 55200 / 5700, 900 * 14925 / 1700),
                "median": (900 * 5, 900 * 8850 / 1700),
                "trim_mean": (900 * 36 / 7, 900 * 8850 / 1700),
            },
        ),
        (
            [500, 500, 500],
            {
                "mean": (500 * 8, 500 * (5 + 3 + 13.25) / 3),
                "median": (500 * 5, 500 * (5 + 3 + 6.5) / 3),
                "trim_mean": (500 * 36 / 7, 500 * (5 + 3 + 6.5) / 3),
            },
        ),
        (
            [None, None, None],
            {
                "mean": (8, (5 + 3 + 13.25) / 3),
                "median": (5, (5 + 3 + 6.5) / 3),
                "trim_mean": (36 / 7, (5 + 3 + 6.5) / 3),
            },
        ),
    ],
)
async def test_unequal_point_counts_and_hand_calculated_exposures(database, api, counts, cases):
    constants(database, counts)
    mixed = len(set(counts)) > 1
    async with api() as client:
        for method, expected in cases.items():
            for option, target in zip(("all_points", "scan_averages"), expected, strict=True):
                body = group_request(SOLS, method, option)
                row = await result(client, body)
                np.testing.assert_allclose(row["y"], target, rtol=1e-7)
                selection = row["selection"]
                assert selection["option"] == option
                assert selection["n_used"] == selection["n_requested"] == 9
                assert [m["max_photodiode"] for m in selection["members"]] == [1000, 2000, 3000]
                assert [m["n_used"] for m in selection["members"]] == [2, 3, 4]
                policy = selection["exposure"]
                assert policy["reference_count"] == (900 if mixed else counts[0])
                assert policy["mixed"] == mixed
                assert policy["per_shot"] == mixed
                assert policy["output_multiplier"] == (900 if mixed else 1)
                weighted = mixed and (option == "scan_averages" or method == "mean")
                assert policy["weight_basis"] == ("shots" if weighted else "equal")
                if option == "all_points":
                    assert not any("average" in m for m in selection["members"])
                    assert policy["weights"] == (
                        [300] * 2 + [500] * 3 + [900] * 4 if weighted else [1] * 9
                    )
                    assert selection["average"]["cut_per_tail"] == (
                        1 if method == "trim_mean" else 0
                    )
                else:
                    assert selection["outer_average"]["method"] == "mean"
                    assert selection["outer_average"]["cut_per_tail"] == 0
                    assert policy["weights"] == (counts if mixed else [1] * 3)
                    if method == "trim_mean":
                        assert [m["average"]["cut_per_tail"] for m in selection["members"]] == [
                            0,
                            1,
                            1,
                        ]
                if mixed:
                    notice = next(w for w in row["warnings"] if MIXED_SHOTS in w)
                    for i, count in enumerate(counts):
                        assert f"synthetic_detail_{i + 1}" in notice and str(count) in notice
                    if method != "mean":
                        assert any("counts once" in w for w in row["warnings"])
                if counts[0] is None:
                    assert UNKNOWN_SHOTS in row["warnings"]
                reverse = await result(client, group_request(SOLS[::-1], method, option))
                np.testing.assert_allclose(reverse["y"], row["y"], rtol=1e-7)
                assert reverse["source_digest"] != row["source_digest"]


@pytest.mark.asyncio
async def test_pooled_path_calls_one_reducer_on_all_points_and_only_a_mean_for_warning(
    api, monkeypatch
):
    spy = Mock(wraps=spectra._compute_average)
    monkeypatch.setattr(spectra, "_compute_average", spy)
    async with api() as client:
        await result(client, group_request())
        assert [(call.args[0].shape[0], call.args[1]) for call in spy.call_args_list] == [
            (32, "mean")
        ]
        spy.reset_mock()
        row = await result(client, group_request(method="median"))
        assert [(call.args[0].shape[0], call.args[1]) for call in spy.call_args_list] == [
            (32, "median"),
            (32, "mean"),
        ]
        assert spy.call_args_list[0].kwargs["weights"] is None
        assert len(spy.call_args_list[1].kwargs["weights"]) == 32
        assert row["selection"]["noise_check"]["stage"] == "before_live_processing"


@pytest.mark.asyncio
async def test_mixed_or_missing_counts_never_invent_an_exposure(database, api, background):
    async with api() as client:
        mixed = group_request((9010, 9011, 9012))
        response = await client.post(ROW, json=mixed)
        assert response.status_code == 422 and "missing shots" in response.text
        unknown = corrected_request(group_request((9010, 9011)), "as")
        response = await client.post(ROW, json=unknown)
        assert response.status_code == 422 and "Manual" in response.text
        unknown["recipe"]["background"]["scale"] = 0.85
        manual = await result(client, unknown)
        bg = manual["steps"][-2]["parameters"]
        assert bg["scan_ppp"] is None and not bg["scan_ppp_fallback"]
        assert bg["scale_used"] == 0.85
        known = await result(client, corrected_request(group_request(), "fs"))
        bg = known["steps"][-2]["parameters"]
        assert bg["scan_ppp"] == 900 and bg["scale_used"] == 1.5
        with get_session_factory(database).begin() as session:
            session.get(ScanORM, synthetic_id(9001)).shots_per_point = 0
        assert (await client.post(ROW, json=group_request())).status_code == 422


@pytest.mark.asyncio
async def test_both_options_are_closed_graphs_with_just_the_computed_intermediates(
    api, background, enforce_reads
):
    async with api() as client:
        a = corrected_request(group_request(method="trim_mean", trim=0), "as")
        b = group_request(option="scan_averages", method="median", row_id="groupB")
        b["source"]["members"][1]["average"] = {"method": "mean"}
        body, rows = await resolved_export(client, [a, b])
        _, archive = await reviewed_download(client, body)
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        meta = Comparison.model_validate_json(bundle.read("metadata.json"))
        records = list(csv.DictReader(io.StringIO(bundle.read("spectra.csv").decode())))
    nodes = {node.id: node for node in meta.nodes}
    assert len(nodes) == 32 + 3 + 1 + 2
    assert meta.display.order == ["groupA", "groupB"]
    assert [nodes[p].kind for p in nodes["groupA"].parents] == ["point"] * 32 + ["background"]
    assert [nodes[p].kind for p in nodes["groupB"].parents] == ["scan"] * 3
    assert [len(nodes[p].parents) for p in nodes["groupB"].parents] == [12, 9, 11]
    assert len(nodes["groupA"].steps[0].inputs) == 32
    assert nodes["groupA"].selection["average"]["cut_per_tail"] == 1
    assert nodes["groupB"].selection["members"][1]["average"]["method"] == "mean"
    for i, key in enumerate(meta.display.order):
        assert any(MIXED_SHOTS in msg for msg in nodes[key].warnings)
        assert nodes[key].selection["noise_check"] == rows[i]["selection"]["noise_check"]
        assert [float(r["y"]) for r in records if r["node_id"] == key] == rows[i]["y"]
    assert all(not r["plot_y"] for r in records if r["node_id"] not in meta.display.order)


@pytest.mark.asyncio
async def test_pooled_auto_that_resolves_to_zero_trim_carries_the_zero_warning(api, fake_config):
    fake_config.preprocessing["trim_mean_baseline_pct"] = 0.0
    async with api() as client:
        row = await result(client, group_request(method="trim_mean"))
    info = row["selection"]["average"]
    assert info["requested_trim_pct"] is None and info["resolved_trim_pct"] == 0
    assert info["cut_per_tail"] == 1
    assert any(warning.startswith("Zero percent") for warning in row["warnings"])


def test_a_trim_that_falls_back_to_the_mean_keeps_the_exposure_weights(fake_config):
    members = [
        SimpleNamespace(shots=shots, stacked=np.array([[value]]), points=("point",))
        for shots, value in ((300, 300.0), (900, 2700.0))
    ]

    def reduce(method):
        selector = {"option": "all_points", "average": {"method": method}}
        return reduce_members(members, selector, fake_config, spectra._compute_average)

    y, _, exposure, *_ = reduce("mean")
    trimmed, plain, policy, *_ = reduce("trim_mean")
    assert y.tolist() == trimmed.tolist() == plain.tolist() == [2250.0]
    assert policy == exposure and policy["weight_basis"] == "shots"


async def exported_nodes(client, requests):
    body, _ = await resolved_export(client, requests)
    _, archive = await reviewed_download(client, body)
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        meta = Comparison.model_validate_json(bundle.read("metadata.json"))
    assert len({node.id for node in meta.nodes}) == len(meta.nodes)
    return {node.id: node for node in meta.nodes}


@pytest.mark.asyncio
async def test_export_keeps_scan_averages_with_different_trim_requests_apart(api):
    requests = [
        group_request(option="scan_averages", method="trim_mean", trim=trim, row_id=row_id)
        for row_id, trim in (("zero", 0), ("two", 0.02))
    ]
    async with api() as client:
        for ordered in (requests, requests[::-1]):
            nodes = await exported_nodes(client, ordered)
            for row_id, trim in (("zero", 0), ("two", 0.02)):
                parents = [nodes[key] for key in nodes[row_id].parents]
                assert [p.selection["average"]["requested_trim_pct"] for p in parents] == [trim] * 3
                assert {p.selection["average"]["cut_per_tail"] for p in parents} == {1}


@pytest.mark.asyncio
async def test_export_shares_a_displayed_scan_average_with_a_group(api):
    requests = [average_request(row_id="scan"), group_request(option="scan_averages")]
    async with api() as client:
        requests[0]["source"]["average"] = {"method": "mean"}
        for ordered in (requests, requests[::-1]):
            nodes = await exported_nodes(client, ordered)
            assert sum(node.kind == "scan" for node in nodes.values()) == 3
            assert nodes["groupA"].parents[0] == "scan"
            assert nodes["groupA"].steps[0].inputs == nodes["groupA"].parents
            chain = nodes["groupA"].source["provenance"]["processing_chain"]
            assert chain[0]["inputs"] == nodes["groupA"].parents


@pytest.mark.asyncio
async def test_normalization_method_matches_despite_different_maxima_and_missing_spellings(
    api, database
):
    with get_session_factory(database).begin() as session:
        for i, value in enumerate(("", "N/A", "nan")):
            scan = session.get(ScanORM, synthetic_id(9000 + i))
            scan.target = "SYNTHETIC_rock_A" if i == 0 else "Synthetic rock A"
            scan.loupe_metadata = {
                "synthetic": True,
                "LASER_INT_TIME": value,
                "CCD_GAIN_2D": str(1.0) if i else 1,
            }
            scan.processing_applied = "N" if i == 1 else None
            scan.shots_per_point = 500
    async with api() as client:
        row = await result(client, group_request())
        members = row["selection"]["members"]
        assert len({m["max_photodiode"] for m in members}) == 3
        assert {m["normalization"] for m in members} == {"scan_max_photodiode"}
        assert all(m["instrument"]["laser_int_time_us"] is None for m in members)
        prepared = []
        for member in members:
            for idx in member["point_indices"]:
                point = await client.get(f"/api/spectra/{member['id']}/point/{idx}")
                prepared.append(point.json()["intensity"])
        expected = np.asarray(prepared, dtype="f4").mean(axis=0)
        np.testing.assert_array_equal(row["y"], expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "target",
        "type",
        "pre_normalized",
        "unit",
        "calibration",
        "gain",
        "wavelength",
        "laser",
        "partial",
        "shared",
        "alternate",
        "duplicate",
        "unknown_count",
        "empty",
    ],
)
async def test_incompatible_or_unavailable_member_never_leaves_a_partial_group(
    change, database, api
):
    body = group_request()
    with get_session_factory(database).begin() as session:
        scan = session.get(ScanORM, synthetic_id(9001))
        if change == "target":
            scan.target = "Synthetic rock B"
        elif change == "type":
            scan.scan_type = "survey"
        elif change == "pre_normalized":
            scan.processing_applied = "laser_normalized"
        elif change == "unit":
            scan.loupe_metadata = {"intensity_unit": "au"}
        elif change == "calibration":
            scan.loupe_metadata = {"calibration_version": "synthetic_v2"}
        elif change == "gain":
            scan.loupe_metadata = {"CCD_GAIN_2D": 5}
        elif change == "wavelength":
            axis, _ = calculate_loupe_wavelength_wavenumber(2148)
            for i in range(3):
                member = session.get(ScanORM, synthetic_id(9000 + i))
                x = axis.copy()
                if i == 1:
                    x[700] += 0.005  # A difference outside the selected interval still matters.
                for point in member.scan_points:
                    for sp in point.spectra:
                        sp.wavelength_source = "stored"
                        sp.wavelengths = zlib.compress(x.astype("f4").tobytes())
        elif change == "laser":
            scan.laser_wavelength_nm += 0.01
        elif change == "partial":
            session.get(ScanPointORM, synthetic_id(9001, 0)).photodiode_mean = 0
        elif change == "shared":
            scan.scan_class = "sub_scan"
            scan.parent_scan_id = synthetic_id(9000)
        elif change == "alternate":
            for index, role in enumerate(("canonical", "alternate")):
                member = session.get(ScanORM, synthetic_id(9000 + index))
                member.scan_class = "composite"
                member.product_role = role
                member.source_scan_ids = [synthetic_id(9011)]
        elif change == "duplicate":
            body["source"]["members"][1]["id"] = synthetic_id(9000)
        elif change == "unknown_count":
            scan.shots_per_point = None
        else:
            for point in scan.scan_points:
                for sp in point.spectra:
                    sp.spectrum_type = "active"
    async with api() as client:
        response = await client.post(ROW, json=body)
        assert response.status_code == (404 if change == "empty" else 422)
        assert "y" not in response.json()


@pytest.mark.asyncio
async def test_incomplete_lineage_needs_review_and_changed_ancestry_blocks_replay(api, database):
    with get_session_factory(database).begin() as session:
        session.get(ScanORM, synthetic_id(9001)).scan_class = "sub_scan"
    async with api() as client:
        selection = group_request()
        export, rows = await resolved_export(client, [selection])
        assert CHECK_MEMBERSHIP in rows[0]["warnings"]
        assert (await client.post(EXPORT, json=export)).status_code == 422
        selection["membership_reviewed"] = True
        export, rows = await resolved_export(client, [selection])
        assert rows[0]["selection"]["membership_reviewed"]
        proof = await client.post(EXPORT, json=export)
        assert proof.status_code == 200
        with get_session_factory(database).begin() as session:
            session.get(ScanORM, synthetic_id(9001)).parent_scan_id = synthetic_id(9000)
        export.update(mode="download", expected_proof_digest=proof.json()["proof_digest"])
        assert (await client.post(EXPORT, json=export)).status_code == 422


@pytest.mark.asyncio
async def test_unavailable_ancestor_in_the_current_tier_does_not_disclose_its_identity(
    api, database
):
    withheld = synthetic_id(9010)
    with get_session_factory(database).begin() as session:
        for sol in (9000, 9001, 9002):
            session.get(ScanORM, synthetic_id(sol)).data_source = "pds4"
        scan = session.get(ScanORM, synthetic_id(9000))
        scan.scan_class = "composite"
        scan.source_scan_ids = [withheld]
    async with api(mode="public") as client:
        response = await client.post(ROW, json=group_request())
        assert response.status_code == 422
        assert withheld not in response.text and "Synthetic rock B" not in response.text


@pytest.mark.asyncio
async def test_changed_counts_omitted_points_and_repeated_inputs(api, database):
    async with api() as client:
        export, rows = await resolved_export(client, [group_request()])
        with get_session_factory(database).begin() as session:
            session.get(SpectrumORM, synthetic_id(9001, 2, "R1")).spectrum_type = "active"
        assert (await client.post(EXPORT, json=export)).status_code == 409
        after = await result(client, group_request())
        assert rows[0]["source_digest"] != after["source_digest"]
        assert after["selection"]["members"][1]["omitted_indices"] == [2]
        assert after["selection"]["n_used"] == 31
        for invalid in (
            {
                "average": {"method": "median"},
                "members": group_request(option="scan_averages")["source"]["members"],
            },
            {"members": [group_request()["source"]] * 2},
            {"members": [{"id": synthetic_id(9001)}]},
            {"option": "scan_averages", "members": [average_request([0])["source"]] * 2},
        ):
            body = group_request()
            body["source"].update(invalid)
            assert (await client.post(ROW, json=body)).status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("option", ["all_points", "scan_averages"])
async def test_warning_uses_a_plain_mean_and_an_explicit_native_window(api, database, option):
    constants(database, [None] * 3)
    _, x = calculate_loupe_wavelength_wavenumber(2148)
    with get_session_factory(database).begin() as session:
        for sol in SOLS:
            scan = session.get(ScanORM, synthetic_id(sol))
            for point in scan.scan_points:
                values = (0.005 * np.cos(x)).astype("f4")
                if sol == SOLS[-1] and point.point_index == 2:
                    values[(x >= 985) & (x <= 1020)] = 90
                if sol == SOLS[0]:
                    values[(x >= 2000) & (x <= 2100)] = 1
                session.get(
                    SpectrumORM, synthetic_id(sol, point.point_index, "R1")
                ).intensities = zlib.compress(values.tobytes())
    async with api() as client:
        plain = await result(client, group_request(SOLS, "mean", option))
        assert "noise_check" not in plain["selection"]
        for method in ("median", "trim_mean"):
            body = group_request(SOLS, method, option)
            row = await result(client, body)
            check = row["selection"]["noise_check"]
            x = np.asarray(row["x"])
            window = (x >= 700) & (x <= 1800)
            noise = (x >= 2000) & (x <= 2100)
            expected = np.sqrt(np.mean(np.subtract(row["y"], plain["y"])[window] ** 2))
            assert check["rms_difference"] == pytest.approx(expected)
            assert check["noise_std"] == pytest.approx(np.std(np.asarray(row["y"])[noise]))
            assert check["factor"] == 1.0
            assert check["signal_window"] == [700, 1800] and check["noise_window"] == [2000, 2100]
            assert check["exceeds_noise"] is True
            assert any("more than the noise" in w for w in row["warnings"])
            corrected = await result(client, corrected_request(body))
            assert corrected["selection"]["noise_check"] == check


@pytest.mark.asyncio
async def test_r123_mask_rule_is_shared_across_all_group_members(api, database):
    with get_session_factory(database).begin() as session:
        from sherloc_pipeline.database.models import CosmicRayMaskORM

        for i in range(3):
            scan = session.get(ScanORM, synthetic_id(9000 + i))
            for point in scan.scan_points:
                for sp in point.spectra:
                    if i == 2 and point.point_index == 0 and sp.region == "R3":
                        continue
                    indices = [160] if sp.region == "R1" else []
                    session.add(
                        CosmicRayMaskORM(
                            id=synthetic_id(9000 + i, "mask", sp.id),
                            spectrum_id=sp.id,
                            method="ml_synthetic",
                            model_sha256="a" * 64,
                            tau=0.2,
                            channel_indices=indices,
                            n_flagged=len(indices),
                        )
                    )
    async with api() as client:
        body = group_request(method="median")
        body["recipe"]["region"] = "R123"
        original = await result(client, body)
        body["recipe"]["despike_method"] = "ml"
        selected = await result(client, body)
        assert selected["selection"]["ml_covered"] == 0
        assert selected["selection"]["missing_regions"] == ["R3"]
        assert selected["y"] == original["y"]
        assert selected["selection"]["noise_check"]["noise_window"] == [261.5, 262.3]


@pytest.mark.asyncio
async def test_noise_check_records_both_a_negative_result_and_insufficient_data(
    api, database, monkeypatch
):
    from sherloc_pipeline.services.comparison_groups import NOISE_RULES, NoiseRule

    constants(database, [300, 300, 300])
    with get_session_factory(database).begin() as session:
        for sol in SOLS:
            for point in session.get(ScanORM, synthetic_id(sol)).scan_points:
                values = np.arange(2148, dtype="f4")
                session.get(
                    SpectrumORM, synthetic_id(sol, point.point_index, "R1")
                ).intensities = zlib.compress(values.tobytes())
    async with api() as client:
        body = group_request(SOLS, method="trim_mean")
        row = await result(client, body)
        check = row["selection"]["noise_check"]
        assert check["exceeds_noise"] is False and check["rms_difference"] == 0
        monkeypatch.setitem(NOISE_RULES, "cm-1", NoiseRule((700.0, 1800.0), (6000.0, 6010.0)))
        missing = await result(client, body)
        check = missing["selection"]["noise_check"]
        assert check["exceeds_noise"] is None and check["noise_samples"] == 0
        assert any("Insufficient samples" in w for w in missing["warnings"])
        assert missing["y"] == row["y"]


@pytest.mark.asyncio
async def test_recorded_graph_cycles_and_missing_parents_fail_closed(api, database):
    with get_session_factory(database).begin() as session:
        first = session.get(ScanORM, synthetic_id(9000))
        first.scan_class = "composite"
        first.source_scan_ids = [synthetic_id(9010)]
        other = session.get(ScanORM, synthetic_id(9010))
        other.scan_class = "composite"
        other.source_scan_ids = [first.id]
    async with api() as client:
        assert (await client.post(ROW, json=group_request())).status_code == 422
        with get_session_factory(database).begin() as session:
            session.get(ScanORM, synthetic_id(9010)).source_scan_ids = [synthetic_id(9999)]
        assert (await client.post(ROW, json=group_request())).status_code == 422


@pytest.mark.asyncio
async def test_public_archive_style_groups_never_inherit_a_shot_count(api, database):
    wl, _ = calculate_loupe_wavelength_wavenumber(2148)
    with get_session_factory(database).begin() as session:
        for sol in (9000, 9001, 9002):
            scan = session.get(ScanORM, synthetic_id(sol))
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
        body = group_request()
        row = await result(client, body)
        assert row["selection"]["stored_normalization"]
        assert row["selection"]["exposure"]["reference_count"] is None
        assert all(m["shots_per_point"] is None for m in row["selection"]["members"])
        assert UNKNOWN_SHOTS in row["warnings"]
        with get_session_factory(database).begin() as session:
            session.get(ScanORM, synthetic_id(9001)).data_source = "loupe"
        response = await client.post(ROW, json=body)
        assert response.status_code == 403
        assert "synthetic_detail" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("reading", [np.inf, -np.inf])
async def test_nonfinite_stored_photodiode_is_unavailable_but_does_not_hide_a_point(
    api, database, reading
):
    with get_session_factory(database).begin() as session:
        session.get(ScanPointORM, synthetic_id(9000, 1)).photodiode_mean = float(reading)
    async with api() as client:
        selection = await client.get(f"/api/compare/scans/{synthetic_id(9000)}")
        assert selection.status_code == 200
        assert selection.json()["points"][1]["photodiode_mean"] is None
        point = await result(client, point_request(index=1))
        assert point["level"] == "dark"
        subset = await result(client, average_request([0, 1]))
        assert subset["level"] == "mixed" and subset["selection"]["laser_normalized"] == 1
        rejected = await client.post(ROW, json=group_request())
        assert rejected.status_code == 422 and "normalization is incomplete" in rejected.text
