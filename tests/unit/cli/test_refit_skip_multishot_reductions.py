"""`sherloc refit --skip-multishot-reductions`: leave out the processing variants of a multishot scan.

A multishot reduction is a scan whose product_role is canonical or alternate
(``*_sum_active_median_dark``, ``*_sum_active_sum_dark``, ``*_median_all``).
With the option, those scans are not run and are named in the result; their
raw scan and union composites are still fitted. Synthetic database; the
pipeline is stubbed.
"""

import json
import uuid

import pytest
from typer.testing import CliRunner

from sherloc_pipeline.cli.app import app
from sherloc_pipeline.database.connection import get_session
from sherloc_pipeline.database.models import ScanORM, SolORM
from sherloc_pipeline.services import refit_journal
from sherloc_pipeline.services.base import ServiceResult
from sherloc_pipeline.services.pipeline import PipelineService

SOL = 76544


def _scan(target, scan_name, scan_class="primary", parent=None, sources=None):
    return ScanORM(
        id=str(uuid.uuid4()), sol_number=SOL, target=target, target_type="mars_target",
        scan_name=scan_name, scan_id=f"synthetic-{uuid.uuid4().hex[:8]}",
        sclk_start=0, n_points=1, n_channels=2148,
        scan_class=scan_class, parent_scan_id=parent, source_scan_ids=sources,
    )


@pytest.fixture
def make_db(tmp_path, monkeypatch):
    monkeypatch.delenv("SHERLOC_DB_PATH", raising=False)

    def make(build):
        path = tmp_path / "phase.db"
        from sherloc_pipeline.database.connection import open_database
        engine = open_database(path, create_missing=True)
        with get_session(engine) as session:
            session.add(SolORM(sol_number=SOL, data_source="loupe"))
            session.flush()
            for row in build():
                session.add(row)
                session.flush()
        engine.dispose()
        return path

    return make


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def run_full_pipeline(self, sol, target, scan, **kwargs):
        seen.append(scan)
        return ServiceResult(summary="stubbed", metadata={})

    monkeypatch.setattr(PipelineService, "run_full_pipeline", run_full_pipeline)
    monkeypatch.setattr(refit_journal, "run_failures", lambda metadata: [])
    return seen


def _refit(db, tmp_path, *extra):
    result = CliRunner().invoke(app, [
        "--json", "refit", "--database", str(db), "--data-dir", str(tmp_path / "data"),
        "--results-dir", str(tmp_path / "results"), *extra,
    ])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)["result"]


def _entries(journal):
    return [json.loads(line) for line in journal.read_text().splitlines()[1:]]


def _multishot(target="Synthetic A", base="meteorite"):
    """A raw multishot scan and its three reductions."""
    raw = _scan(target, base)
    raw.product_role = "raw"
    reductions = []
    for suffix, role in (("_median_all", "alternate"), ("_sum_active_median_dark", "canonical"),
                         ("_sum_active_sum_dark", "alternate")):
        row = _scan(target, base + suffix, "composite", sources=[raw.id])
        row.product_role = role
        reductions.append(row)
    return raw, reductions


def test_reductions_are_left_out_and_named(make_db, calls, tmp_path):
    raw, reductions = _multishot()
    db = make_db(lambda: [raw, *reductions])
    result = _refit(db, tmp_path, "--science", "--target", "Synthetic_A", "--skip-multishot-reductions")
    assert calls == ["meteorite"]
    left_out = result["multishot_reductions_left_out"]
    assert [s["scan"] for s in left_out] == [
        "meteorite_median_all", "meteorite_sum_active_median_dark", "meteorite_sum_active_sum_dark"]
    assert {s["scan_id"] for s in left_out} == {r.id for r in reductions}
    assert all(s["sol"] == SOL and s["target"] == "Synthetic_A" for s in left_out)
    assert [s["scan"] for s in result["selected"]] == ["meteorite"]


def test_union_composites_are_still_fitted(make_db, calls, tmp_path):
    def build():
        line_1, line_2 = _scan("Synthetic A", "line_1"), _scan("Synthetic A", "line_2")
        raw, reductions = _multishot()
        return [line_1, line_2, _scan("Synthetic A", "lines", "composite", sources=[line_1.id, line_2.id]),
                raw, *reductions]

    db = make_db(build)
    result = _refit(db, tmp_path, "--skip-multishot-reductions")
    assert sorted(calls) == ["line_1", "line_2", "lines", "meteorite"]
    assert len(result["multishot_reductions_left_out"]) == 3


def test_without_the_option_reductions_are_fitted(make_db, calls, tmp_path):
    raw, reductions = _multishot()
    db = make_db(lambda: [raw, *reductions])
    result = _refit(db, tmp_path, "--science")
    assert sorted(calls) == ["meteorite", "meteorite_median_all", "meteorite_sum_active_median_dark",
                             "meteorite_sum_active_sum_dark"]
    assert "multishot_reductions_left_out" not in result


def test_only_the_target_s_reductions_are_named(make_db, calls, tmp_path):
    raw_a, reductions_a = _multishot("Synthetic A")
    raw_b, reductions_b = _multishot("Synthetic B")
    db = make_db(lambda: [raw_a, *reductions_a, raw_b, *reductions_b])
    result = _refit(db, tmp_path, "--target", "Synthetic_B", "--skip-multishot-reductions")
    assert calls == ["meteorite"]
    assert {s["scan_id"] for s in result["multishot_reductions_left_out"]} == {r.id for r in reductions_b}


def test_combined_with_skip_sub_scans(make_db, calls, tmp_path):
    def build():
        parent = _scan("Synthetic A", "detail_1")
        raw, reductions = _multishot()
        return [parent, _scan("Synthetic A", "detail_1a", "sub_scan", parent=parent.id), raw, *reductions]

    db = make_db(build)
    result = _refit(db, tmp_path, "--skip-sub-scans", "--skip-multishot-reductions")
    assert sorted(calls) == ["detail_1", "meteorite"]
    assert result["sub_scans_without_parent"] == []
    assert len(result["multishot_reductions_left_out"]) == 3


def test_journal_records_the_option_and_resume_requires_it(make_db, calls, tmp_path):
    raw, reductions = _multishot()
    db = make_db(lambda: [raw, *reductions])
    journal = tmp_path / "batch.jsonl"
    _refit(db, tmp_path, "--skip-multishot-reductions", "--journal", str(journal))
    header = json.loads(journal.read_text().splitlines()[0])
    assert header["selection"]["skip_multishot_reductions"] is True
    assert [e["scan"] for e in _entries(journal)] == ["meteorite"]

    result = CliRunner().invoke(app, [
        "--json", "refit", "--database", str(db), "--data-dir", str(tmp_path / "data"),
        "--results-dir", str(tmp_path / "results"), "--resume", str(journal),
    ])
    assert result.exit_code == 1
    resumed = _refit(db, tmp_path, "--skip-multishot-reductions", "--resume", str(journal))
    assert resumed["skipped"] == 1

    plain = tmp_path / "plain.jsonl"
    _refit(db, tmp_path, "--journal", str(plain))
    assert "skip_multishot_reductions" not in json.loads(plain.read_text().splitlines()[0])["selection"]


def test_text_summary_names_the_reductions_left_out(make_db, calls, tmp_path):
    raw, reductions = _multishot()
    db = make_db(lambda: [raw, *reductions])
    text = CliRunner().invoke(app, [
        "refit", "--database", str(db), "--data-dir", str(tmp_path / "data"),
        "--results-dir", str(tmp_path / "results"), "--skip-multishot-reductions",
        "--journal", str(tmp_path / "text.jsonl"),
    ])
    assert text.exit_code == 0, text.output
    summary = text.output.split("Multishot reductions left out: 3")[1]
    assert all(r.scan_name in summary for r in reductions)
