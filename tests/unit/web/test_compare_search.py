"""Literal target selection and stable pagination for the comparison picker."""

from httpx import ASGITransport, AsyncClient
import pytest

from sherloc_pipeline.database.connection import get_session_factory
from sherloc_pipeline.database.models import ScanORM
from sherloc_pipeline.web.app import create_app
from tests.unit.web.synthetic_scans import add_synthetic_scans, synthetic_id


@pytest.mark.asyncio
async def test_exact_scan_and_literal_target_intersect_across_sols(client, test_engine):
    with get_session_factory(test_engine).begin() as session:
        add_synthetic_scans(session)
        session.get(ScanORM, synthetic_id(9000)).target = "Synthetic_rock_A"
        session.get(ScanORM, synthetic_id(9001)).target = "Synthetic rock A 5%/10"
        session.get(ScanORM, synthetic_id(9002)).target = "Synthetic rock A 50/10"

    params = dict(target="sYNTHETIc_ROCK a", literal_target=True, scan_type="detail", sol_from=9000)

    async def matches(**fields):
        response = await client.get("/api/scans", params={**params, **fields})
        assert response.status_code == 200
        return [scan["sol_number"] for scan in response.json()["scans"]]

    assert await matches() == [9000, 9001, 9002]
    assert await matches(sol_from=9001, sol_to=9002) == [9001, 9002]
    assert await matches(scan_name="synthetic_detail_1") == [9000]
    assert await matches(scan_name="Synthetic_detail_1") == []
    assert await matches(scan_name="synthetic_detail") == []
    assert await matches(scan_type="line") == []
    assert await matches(target="5%/10") == [9001]
    assert await matches(target="%") == [9001]
    assert await matches(target="%/") == [9001]
    assert await matches(target="5%/10", literal_target=False) == [9001, 9002]
    legacy = await client.get("/api/scans", params={"target": "5%/10"})
    assert legacy.json()["total"] == 2


@pytest.mark.asyncio
async def test_page_ties_and_visibility_are_unchanged(
    client, test_engine, fake_config, monkeypatch
):
    with get_session_factory(test_engine).begin() as session:
        add_synthetic_scans(session)
        # Create more than one page of exact name + sol collisions.
        for index in range(52):
            session.add(
                ScanORM(
                    id=synthetic_id(9000, "repeat", index),
                    sol_number=9000,
                    scan_name="synthetic_detail_1",
                    target="Synthetic rock A",
                    scan_id=f"synthetic_repeat_{index}",
                    sclk_start=index,
                    n_points=1,
                    data_source="loupe",
                    target_type="mars_target",
                    scan_class="primary",
                    scan_type="detail",
                )
            )
    params = dict(
        target="Synthetic_rock_A",
        scan_name="synthetic_detail_1",
        sol=9000,
        sort_by="sol",
        literal_target=True,
        limit=50,
    )
    ids = []
    for offset in (0, 50):
        page = (await client.get("/api/scans", params={**params, "offset": offset})).json()
        assert page["total"] == 53
        ids.extend(scan["id"] for scan in page["scans"])
    assert ids == sorted(set(ids)) and len(ids) == 53
    monkeypatch.delenv("PHASE_TIER", raising=False)
    app = create_app(engine=test_engine, config=fake_config, access_mode="public")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as public:
        response = await public.get("/api/scans", params=params)
        assert response.status_code == 200 and response.json()["total"] == 0
    app.state.job_queue.shutdown()
    app.state.map_executor.shutdown(wait=False)
