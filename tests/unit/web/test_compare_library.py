"""Search only authorized metadata and verify the selected native reference trace."""

import base64
from unittest.mock import Mock

import pytest

from sherloc_pipeline.database.connection import get_session_factory
from sherloc_pipeline.database.reference_models import ReferenceReleaseORM
from sherloc_pipeline.models.reference_comparison import ComparisonApproval
from sherloc_pipeline.runtime.worker import ExecutionFailed, WorkRejected
from sherloc_pipeline.services.reference_import import digest
from sherloc_pipeline.services.reference_serving import safe_projection
from sherloc_pipeline.services.reference_store import MAX_OBJECT_BYTES
from sherloc_pipeline.web.routes import references
from sherloc_pipeline.web.schemas import ComparisonReference
from tests.unit.test_reference_routes import reference_api as reference_api, snapshot as snapshot
from tests.unit.web.synthetic_references import synthetic_catalog
from tests.unit.web.test_compare import (
    PRIVATE,
    api as api,
    database as database,
    enforce_reads as enforce_reads,
)

PATH = "/api/references"


def catalog(engine, *rows):
    with get_session_factory(engine).begin() as db:
        return synthetic_catalog(db, list(rows) or [{}])


def query(fixture, **kwargs):
    return {"release_id": fixture.policy.release_id, "comparison": 1, "modality": "raman", **kwargs}


def native(client, fixture, index=0):
    return client.get(
        PATH + "/" + fixture.ids[index],
        params={"comparison": 1, "release_id": fixture.policy.release_id},
    )


@pytest.mark.asyncio
async def test_opt_in_requires_a_separate_permission_and_preserves_the_original_route(
    api, database
):
    data = catalog(database)
    async with api() as client:
        app = client._transport.app
        data.attach(app)
        del app.state.comparison_reference_approvals
        legacy = await client.get(PATH, params={"release_id": data.policy.release_id})
        assert legacy.status_code == 200 and "provenance" in legacy.json()["items"][0]
        assert (await client.get(PATH, params=query(data))).status_code == 404
        assert (await native(client, data)).status_code == 404
        data.attach(app)
        assert (
            await client.get(PATH, params={"release_id": data.policy.release_id})
        ).content == legacy.content
    async with api(False) as client:
        data.attach(client._transport.app)
        assert (await client.get(PATH, params=query(data))).status_code == 422
        assert (
            await client.get(PATH, params={"release_id": data.policy.release_id})
        ).content == legacy.content


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["q", "instrument", "form", "role"])
async def test_a_search_field_alone_is_refused_as_before(api, database, field):
    data = catalog(database)
    params = {"release_id": data.policy.release_id, "modality": "raman", field: "measurement"}
    answers = []
    for enabled in (False, True):
        async with api(enabled) as client:
            data.attach(client._transport.app)
            answers.append(await client.get(PATH, params=params))
    assert [a.status_code for a in answers] == [422, 422]
    assert answers[0].content == answers[1].content
    assert answers[0].json()["detail"] == "Unsupported query parameter"


@pytest.mark.asyncio
async def test_literal_search_and_approved_fields_are_bounded_and_never_read_objects(
    api, database, request
):
    data = catalog(
        database,
        {
            "trace": {
                "species_name": "Synthetic Á_% sample",
                "column_role": "measurement",
                "citation_doi": "10.0000/example",
                "citation_text": "Synthetic publication https://doi.org/10.0000/example",
            },
            "approval": {"formula": "XY", "acquisition": "Synthetic spectrum"},
        },
        {},
    )
    request.getfixturevalue("enforce_reads")
    async with api() as client:
        data.attach(client._transport.app)
        client._transport.app.state.reference_store = Mock(
            read_verified=Mock(side_effect=AssertionError())
        )
        for q in ("á_%", "_%", "record-0", "file-0", "file-0:0", "record-0:file-0:0", data.ids[0]):
            response = await client.get(
                PATH,
                params=query(
                    data, q=q, instrument="synthetic INSTRUMENT", form="powder", role="measurement"
                ),
            )
            assert response.status_code == 200 and response.headers["Cache-Control"] == PRIVATE
            result = response.json()
            assert len(result["items"]) == 1
            trace = ComparisonReference.model_validate(result["items"][0])
            assert trace.record_id == "record-0" and trace.trace_revision_id == data.ids[0]
            assert trace.evidence.numeric_export and trace.evidence.citation_export
            assert trace.evidence.formula == "XY" and trace.citation_text.endswith(
                "10.0000/example"
            )
            assert trace.available_levels == ["supplied"]
            assert trace.source_sha256 == digest(["synthetic", 0])
            for term in (
                "locator",
                "path",
                "private",
                "original_metadata",
                "synthetic_x",
                "synthetic_y",
                "qa_evidence",
            ):
                assert term not in response.text
        for wrong in (
            {"q": "file-"},
            {"q": ".*"},
            {"instrument": "instrument"},
            {"form": "Crystal"},
            {"modality": "fluorescence"},
        ):
            assert (await client.get(PATH, params=query(data, **wrong))).json()["items"] == []
        for bad in (
            {"q": "a" * 161},
            {"form": "\n"},
            {"role": "uncertainty"},
            {"modality": "unknown"},
            {"comparison": 0},
            {"limit": 101},
            {"uri": "rejected"},
        ):
            assert (await client.get(PATH, params=query(data, **bad))).status_code == 422
        assert (
            await client.get(PATH, params=[*query(data).items(), ("q", "a"), ("q", "b")])
        ).status_code == 422


@pytest.mark.asyncio
async def test_cursor_crosses_empty_pages_and_binds_every_filter_release_and_policy(api, database):
    data = catalog(
        database,
        {"approved": False, "trace": {"species_name": "Withheld mineral"}},
        {"approval": {"numeric_export": False}, "trace": {"species_name": "Restricted mineral"}},
        {"trace": {"species_name": "Synthetic mineral"}},
    )
    initial = query(
        data,
        limit=1,
        q="mineral",
        form="powder",
        instrument="Synthetic instrument",
        role="source_mean",
    )
    async with api() as client:
        app = client._transport.app
        data.attach(app)
        first = (await client.get(PATH, params=initial)).json()
        token = first["next_cursor"]
        assert first["items"] == [] and token
        assert data.ids[0] not in base64.urlsafe_b64decode(token).decode()
        second = (await client.get(PATH, params={**initial, "cursor": token})).json()
        assert second["items"] == [] and second["next_cursor"] != token
        third = (await client.get(PATH, params={**initial, "cursor": second["next_cursor"]})).json()
        assert [v["trace_revision_id"] for v in third["items"]] == [data.ids[2]]
        assert third["next_cursor"] is None
        for edit in (
            {"q": ""},
            {"form": "crystal"},
            {"instrument": "other"},
            {"role": "measurement"},
            {"limit": 2},
            {"modality": "fluorescence"},
            {"cursor": "bad"},
        ):
            assert (
                await client.get(PATH, params={**initial, "cursor": token, **edit})
            ).status_code == 422
        assert (
            await client.get(
                PATH, params={**initial, "cursor": token, "release_id": digest("other")}
            )
        ).status_code == 404
        policy = data.policy.model_copy(
            update={"mode": "allowlist", "allowed_trace_ids": [data.ids[2]]}
        )
        app.state.feature_policy = app.state.feature_policy.model_copy(
            update={"references": policy}
        )
        assert (await client.get(PATH, params={**initial, "cursor": token})).status_code == 422
        assert [
            v["trace_revision_id"] for v in (await client.get(PATH, params=initial)).json()["items"]
        ] == [data.ids[2]]
        assert (await native(client, data, 0)).status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row", [{"permitted_tiers": []}, {"serving_status": "off"}, {"rights_known": False}]
)
async def test_a_trace_the_user_may_not_view_leaves_no_mark_on_the_pages(api, database, row):
    data = catalog(
        database,
        {"row": row, "trace": {"species_name": "Synthetic alpha"}},
        {"trace": {"species_name": "Synthetic alpha beta"}},
    )
    async with api() as client:
        data.attach(client._transport.app)
        page = (await client.get(PATH, params=query(data, q="alpha", limit=1))).json()
    assert [v["trace_revision_id"] for v in page["items"]] == [data.ids[1]]
    assert page["next_cursor"] is None


@pytest.mark.asyncio
async def test_rejections_do_not_reveal_private_fields_or_invoke_the_worker(
    api, database, monkeypatch
):
    rejected = [
        {"trace": {"qa_flags": ["saturated"]}},
        {"trace": {"qa_evidence": {"saturated": True}}},
        {"approval": {"saturated": True}},
        {"trace": {"column_role": "uncertainty"}},
        {"trace": {"x_unit": "unknown", "x_quantity": "unknown"}},
        {"trace": {"x_evidence": None}},
        {"trace": {"modality": "fluorescence"}},
        {"trace": {"citation_text": None}},
        {"trace": {"rights_status": "unknown"}},
        {"trace": {"license_source": None}},
        {"trace": {"citation_source": "/private/source"}},
        {"trace": {"x_evidence": "file:///private"}},
        {"trace": {"citation_text": "Synthetic publication (/private/source.bin)"}},
        {"trace": {"citation_text": "Synthetic publication, see:[~/private/source.bin]"}},
        {"approval": {"institution": 'Synthetic "/private/source.bin"'}},
        {"trace": {"citation_text": "Synthetic publication \u201c/private/source.bin\u201d"}},
        {"trace": {"citation_text": "Synthetic publication \u2018/private/source.bin\u2019"}},
        {"trace": {"citation_text": "Synthetic publication \u00ab/private/source.bin\u00bb"}},
        {"row": {"rights_known": False}},
        {"row": {"permitted_tiers": []}},
        {"row": {"exclusions": ["excluded"]}},
        {"row": {"serving_status": "excluded"}},
        {"approval": {"numeric_export": False}},
        {"approval": {"citation_export": False}},
        {"approval": {"serving_policy_version": digest("other")}},
        {"approval": {"subset_id": digest("other")}},
        {"approval": {"trace_revision_id": digest("other")}},
        {"approval": {"release_id": digest("other")}},
        {"approved": False},
    ]
    data = catalog(database, *rejected)
    spy = Mock(side_effect=AssertionError("Metadata denial must precede storage"))
    monkeypatch.setattr(references, "run_process", spy)
    async with api() as client:
        data.attach(client._transport.app)
        result = await client.get(PATH, params=query(data, limit=100))
        assert result.status_code == 200 and result.json() == {"items": [], "next_cursor": None}
        for i in range(len(rejected)):
            response = await native(client, data, i)
            assert response.status_code == 404
            assert "private" not in response.text and response.headers["Cache-Control"] == PRIVATE
    spy.assert_not_called()


@pytest.mark.parametrize(
    "text",
    ["counts/s", "(counts)/s", "W/(m² nm)", "olivine/pyroxene", "https://doi.org/10.1234/ab(1)/c"],
)
def test_units_mixtures_and_publications_are_no_paths(text):
    assert safe_projection({"text": [text]})


@pytest.mark.asyncio
async def test_access_requires_internal_tier_and_ready_pinned_release(api, database):
    data = catalog(database)
    async with api(mode="public") as client:
        data.attach(client._transport.app)
        assert (await client.get(PATH, params=query(data))).status_code == 404
        assert (await native(client, data)).status_code == 404
    async with api() as client:
        assert (await client.get(PATH, params=query(data))).status_code == 404
        app = client._transport.app
        data.attach(app)
        for policy in (
            data.policy.model_copy(update={"release_id": digest("another")}),
            data.policy.model_copy(update={"serving_policy_version": digest("another")}),
        ):
            app.state.feature_policy = app.state.feature_policy.model_copy(
                update={"references": policy}
            )
            assert (await client.get(PATH, params=query(data))).status_code == 404
            assert (await native(client, data)).status_code == 404
        data.attach(app)
        with get_session_factory(database).begin() as db:
            db.get(ReferenceReleaseORM, data.policy.release_id).status = "retired"
        assert (await native(client, data)).status_code == 404


@pytest.mark.asyncio
async def test_native_coordinates_and_unknown_units_survive_admission_and_cache_requires_fresh_permission(
    api, database
):
    data = catalog(
        database, {"trace": {"y_unit": None, "excitation_value": 248.5, "excitation_unit": None}}
    )
    async with api() as client:
        app = client._transport.app
        data.attach(app)
        with app.state.reference_slots:
            busy = await native(client, data)
            assert busy.status_code == 429 and busy.headers["retry-after"] == "2"
        actual = await native(client, data)
        assert actual.status_code == 200, actual.text
        trace = actual.json()
        assert trace["x"] == [700, 800, 900, 900, 1000, 1100, 1200]
        assert trace["y"][2:4] == [3, 4]
        assert trace["y_unit"] is None and trace["excitation_unit"] is None
        assert trace["excitation_value"] == 248.5
        assert "private" not in actual.text and "locator" not in actual.text
        app.state.reference_store = Mock(read_verified=Mock(side_effect=AssertionError()))
        assert (await native(client, data)).json() == trace
        key = (data.policy.release_id, data.ids[0])
        data.permissions[key] = data.permissions[key].model_copy(update={"numeric_export": False})
        assert (await native(client, data)).status_code == 404
        assert (await client.get(PATH, params=query(data))).json()["items"] == []


@pytest.mark.asyncio
async def test_native_bounds_and_worker_errors_are_private_and_release_the_slot(
    api, database, monkeypatch
):
    data = catalog(
        database,
        {"arrays_size": MAX_OBJECT_BYTES + 1},
        {"row": {"point_count": 16385}},
        {},
        {"row": {"axis_sha256": digest("changed")}},
        {"row": {"intensity_sha256": digest("changed")}},
        {"row": {"point_count": 8}},
        {"approval": {"strictly_increasing": True}},
    )
    async with api() as client:
        app = client._transport.app
        data.attach(app)
        for index in (0, 1):
            assert (await native(client, data, index)).status_code == 422
        for cause, status in [
            (WorkRejected("private/path"), 429),
            (ExecutionFailed("private/path"), 503),
        ]:
            monkeypatch.setattr(references, "run_process", Mock(side_effect=cause))
            result = await native(client, data, 2)
            assert result.status_code == status and "private" not in result.text
            assert app.state.reference_slots.acquire(blocking=False)
            app.state.reference_slots.release()
        monkeypatch.setattr(references, "run_process", lambda f, args, t: f(*args))
        for index in (3, 4, 5):
            result = await native(client, data, index)
            assert result.status_code == 503 and "locator" not in result.text
        assert (await native(client, data, 6)).status_code == 422


@pytest.mark.asyncio
async def test_bounded_search_reaches_exact_ids_without_scanning_vectors(
    api, database, monkeypatch
):
    rows = [{"trace": {"species_name": "Synthetic sample " + str(i)}} for i in range(16)]
    data = catalog(database, *rows)
    original = references.projected
    called = Mock(wraps=original)
    monkeypatch.setattr(references, "projected", called)
    async with api() as client:
        data.attach(client._transport.app)
        single = await client.get(PATH, params=query(data, limit=1, q="file-15:0"))
        assert single.json()["items"][0]["sample_name"] == "Synthetic sample 15"
        assert not single.json()["next_cursor"] and called.call_count == 1
        called.reset_mock()
        page = await client.get(PATH, params=query(data, limit=3))
        assert len(page.json()["items"]) == 3 and page.json()["next_cursor"]
        assert called.call_count == 3


@pytest.mark.asyncio
async def test_recorded_basis_and_native_axis_control_available_levels(api, database):
    evidence = {
        "normalization_basis": "Synthetic basis",
        "normalization_evidence": "Synthetic record",
    }
    baseline = {
        **evidence,
        "baseline_removed": False,
        "baseline_evidence": "Synthetic uncorrected signal",
        "strictly_increasing": True,
    }
    shift = [700, 800, 900, 950, 1000, 1100, 1200]
    data = catalog(
        database,
        {},
        {"approval": evidence},
        {"x": shift, "approval": baseline},
        {
            "x": shift,
            "approval": baseline,
            "trace": {"source_processing_state": "baseline_corrected"},
        },
        {"approval": {**baseline, "strictly_increasing": False}},
        {
            "x": shift,
            "trace": {"modality": "fluorescence", "x_quantity": "wavelength", "x_unit": "nm"},
            "approval": baseline,
        },
    )
    async with api() as client:
        data.attach(client._transport.app)
        raman = (await client.get(PATH, params=query(data))).json()["items"]
        assert [r["available_levels"] for r in raman] == [
            ["supplied"],
            ["supplied", "norm"],
            ["supplied", "norm", "base"],
            ["supplied"],
            ["supplied", "norm"],
        ]
        fluor = (await client.get(PATH, params=query(data, modality="fluorescence"))).json()[
            "items"
        ]
        assert len(fluor) == 1 and fluor[0]["available_levels"] == ["supplied", "norm"]


def test_existing_native_catalog_needs_trace_specific_export_and_citation_approval(reference_api):
    fixture = reference_api
    app = fixture.app
    policy = app.state.feature_policy
    app.state.feature_policy = policy.model_copy(update={"comparison_enabled": True})
    refs = policy.references
    selected = fixture.trace_ids[0]
    permission = ComparisonApproval(
        release_id=refs.release_id,
        trace_revision_id=selected,
        subset_id=refs.subset_id,
        serving_policy_version=refs.serving_policy_version,
        numeric_export=True,
        citation_export=True,
        parse_notes=["Synthetic header removed"],
    )
    app.state.comparison_reference_approvals = {(refs.release_id, selected): permission}
    params = {"release_id": refs.release_id, "comparison": 1, "modality": "raman"}
    found = fixture.client.get(PATH, params=params)
    assert found.status_code == 200 and len(found.json()["items"]) == 1
    item = found.json()["items"][0]
    assert item["trace_revision_id"] == selected
    assert item["citation_text"] == "Synthetic citation"
    assert item["source_sha256"] == fixture.manifest["files"][0]["raw_sha256"]
    assert item["evidence"]["parse_notes"] == ["Synthetic header removed"]
    assert not any(
        key in found.text
        for key in (
            "source_url",
            "source.bin",
            "arrays.npz",
            "locator",
            "raw_path",
            fixture.trace_ids[1],
        )
    )
    denied = fixture.client.get(
        PATH + "/" + fixture.trace_ids[1], params={"release_id": refs.release_id, "comparison": 1}
    )
    assert denied.status_code == 404


@pytest.mark.asyncio
async def test_invalid_native_values_fail_closed_before_adding_a_spectrum(
    api, database, monkeypatch
):
    data = catalog(database, {"y": [1, 2, 3, 4, 5, 6, float("nan")]})
    monkeypatch.setattr(references, "run_process", lambda f, args, t: f(*args))
    async with api() as client:
        data.attach(client._transport.app)
        result = await native(client, data)
        assert result.status_code == 503
        assert result.headers["Cache-Control"] == PRIVATE and "nan" not in result.text.lower()
