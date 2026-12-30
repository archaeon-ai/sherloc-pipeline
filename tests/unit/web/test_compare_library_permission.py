"""A comparison query of the reference routes needs a permission that serving alone does not give."""

import pytest

from tests.unit.test_reference_routes import reference_api as reference_api, snapshot as snapshot

PATH = "/api/references"


@pytest.fixture
def enabled(reference_api):
    state = reference_api.app.state
    state.feature_policy = state.feature_policy.model_copy(update={"comparison_enabled": True})
    return reference_api


def test_a_served_trace_is_not_offered_to_compare_without_an_export_permission(enabled):
    release = {"release_id": enabled.imported.release_id}
    query = {**release, "comparison": 1}
    served = enabled.client.get(PATH, params=release)
    assert served.status_code == 200 and served.json()["items"]
    trace = f"{PATH}/{enabled.trace_ids[0]}"
    assert enabled.client.get(trace, params=release).status_code == 200
    for url in (PATH, trace):
        refused = enabled.client.get(url, params=query)
        assert refused.status_code == 404
        assert "Synthetic" not in refused.text
