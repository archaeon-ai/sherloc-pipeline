"""Keep the published comparison schema in sync with download validation."""

import json
from pathlib import Path

from sherloc_pipeline.models.comparison import CSV_FIELDS, FORMAT, comparison_schema


def test_metadata_contract():
    path = Path(__file__).parents[2] / "docs/schema/comparison-v1.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    assert schema == comparison_schema()
    assert schema["properties"]["schema_version"]["const"] == FORMAT == "sherloc-comparison/1"
    assert schema["$defs"]["CSV"]["properties"]["columns"]["const"] == CSV_FIELDS
    assert CSV_FIELDS[-1] == "schema_version"
    assert len(set(CSV_FIELDS)) == len(CSV_FIELDS)
    assert schema["additionalProperties"] is False
