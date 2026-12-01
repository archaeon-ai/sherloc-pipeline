"""Tests for core/manifest.py Loupe manifest-based scan resolution.

Covers the typo-tolerant fuzzy fallback added for issue #16: sol 1521's
raw Loupe directories (and their loupe.csv `human_readable_workspace`
field) are misspelled `meteroite` instead of `meteorite`, so exact-match
manifest resolution never lands for the DB-corrected scan_name -- and the
composite reductions (`meteroite_sum_active_median_dark`, etc.) inherit
the same typo, so the canonical composite can't be fit either.

The fallback only bridges root-token mismatches listed in the module's
`_VERIFIED_ROOT_ALIASES` registry -- being the sole candidate on disk within
edit-distance tolerance is not, by itself, treated as evidence of a typo,
since a genuinely different target name can coincidentally land nearby.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from sherloc_pipeline.core.manifest import ManifestResolutionError, resolve_manifest_working_directory

REQUIRED_FILES = ("loupe.csv", "spatial.csv", "darkSubSpectra.csv", "photodiodeRaw.csv")


def _make_working_dir(sol_dir: Path, scan_dir_name: str, workspace: str) -> Path:
    working_dir = (
        sol_dir / scan_dir_name / f"SrlcSpecSpecSohRaw_000000-{scan_dir_name}-1_Loupe_working"
    )
    working_dir.mkdir(parents=True)
    (working_dir / "loupe.csv").write_text(f"human_readable_workspace,{workspace}\n")
    for name in REQUIRED_FILES[1:]:
        (working_dir / name).write_text("")
    return working_dir


def test_exact_match_still_resolves(tmp_path: Path) -> None:
    sol_dir = tmp_path / "sol_1697"
    expected = _make_working_dir(sol_dir, "meteorite", "meteorite")

    resolved = resolve_manifest_working_directory(
        base_data_dir=tmp_path, sol="1697", scan="meteorite"
    )

    assert resolved == expected.resolve()


def test_fuzzy_match_resolves_single_typo(tmp_path: Path) -> None:
    """sol 1521 primary meteorite scan: dir + manifest both say `meteroite`."""
    sol_dir = tmp_path / "sol_1521"
    expected = _make_working_dir(sol_dir, "meteroite", "meteroite")

    resolved = resolve_manifest_working_directory(
        base_data_dir=tmp_path, sol="1521", scan="meteorite"
    )

    assert resolved == expected.resolve()


def test_fuzzy_match_resolves_composite_scan(tmp_path: Path) -> None:
    """The reported bug: the canonical composite reduction resolves too."""
    sol_dir = tmp_path / "sol_1521"
    _make_working_dir(sol_dir, "meteroite", "meteroite")
    _make_working_dir(sol_dir, "meteroite_median_all", "meteroite_median_all")
    canonical = _make_working_dir(
        sol_dir, "meteroite_sum_active_median_dark", "meteroite_sum_active_median_dark"
    )
    _make_working_dir(
        sol_dir, "meteroite_sum_active_sum_dark", "meteroite_sum_active_sum_dark"
    )

    resolved = resolve_manifest_working_directory(
        base_data_dir=tmp_path, sol="1521", scan="meteorite_sum_active_median_dark"
    )

    assert resolved == canonical.resolve()


def test_fuzzy_match_does_not_confuse_sibling_composites(tmp_path: Path) -> None:
    """Each composite reduction must resolve to its own directory, not a sibling."""
    sol_dir = tmp_path / "sol_1521"
    _make_working_dir(sol_dir, "meteroite", "meteroite")
    median_all = _make_working_dir(
        sol_dir, "meteroite_median_all", "meteroite_median_all"
    )
    _make_working_dir(
        sol_dir, "meteroite_sum_active_median_dark", "meteroite_sum_active_median_dark"
    )
    _make_working_dir(
        sol_dir, "meteroite_sum_active_sum_dark", "meteroite_sum_active_sum_dark"
    )

    resolved = resolve_manifest_working_directory(
        base_data_dir=tmp_path, sol="1521", scan="meteorite_median_all"
    )

    assert resolved == median_all.resolve()


def test_no_match_beyond_threshold_returns_none(tmp_path: Path) -> None:
    sol_dir = tmp_path / "sol_1521"
    _make_working_dir(sol_dir, "maze", "maze")
    _make_working_dir(sol_dir, "orthofabric", "orthofabric")

    resolved = resolve_manifest_working_directory(
        base_data_dir=tmp_path, sol="1521", scan="meteorite"
    )

    assert resolved is None


def test_fuzzy_match_does_not_resolve_to_distinct_sibling_index(tmp_path: Path) -> None:
    """A close sole candidate that is a genuinely different repeat scan must not match.

    ``detail_1`` and ``detail_2`` differ only in their repeat-scan index, which
    is one edit apart -- well within the typo threshold -- but they are
    distinct scans with distinct spectral data, not a misspelling of each
    other. Requesting ``detail_1`` when only ``detail_2`` exists must refuse
    to guess rather than silently resolving to the wrong scan.
    """
    sol_dir = tmp_path / "sol_0921"
    _make_working_dir(sol_dir, "detail_2", "detail_2")

    resolved = resolve_manifest_working_directory(
        base_data_dir=tmp_path, sol="0921", scan="detail_1"
    )

    assert resolved is None


def test_fuzzy_match_does_not_resolve_to_distinct_sibling_reduction(tmp_path: Path) -> None:
    """A close sole candidate with a different reduction suffix must not match.

    ``quartz_sum_active_median_dark`` (canonical) and
    ``quartz_sum_active_sum_dark`` (alternate) differ only in the reduction
    token (``median`` vs ``sum``), which the composite-length threshold is
    generous enough to absorb as if it were a typo -- but that token is
    drawn from the pipeline's own controlled reduction vocabulary, never
    freehand-transcribed by Loupe, so a mismatch there means a genuinely
    different composite reduction, not a misspelling. Requesting the
    canonical reduction when only the alternate exists on disk must refuse
    to guess rather than silently resolving to the wrong composite.
    """
    sol_dir = tmp_path / "sol_3000"
    _make_working_dir(sol_dir, "quartz_sum_active_sum_dark", "quartz_sum_active_sum_dark")

    resolved = resolve_manifest_working_directory(
        base_data_dir=tmp_path, sol="3000", scan="quartz_sum_active_median_dark"
    )

    assert resolved is None


def test_fuzzy_match_does_not_resolve_to_distinct_alphanumeric_sibling_index(
    tmp_path: Path,
) -> None:
    """A close sole candidate with a different alphanumeric sub-scan index must not match.

    ``detail_1a`` and ``detail_1b`` differ only in the trailing letter of an
    alphanumeric repeat/sub-scan index, which is one edit apart -- within the
    typo threshold -- but they are distinct sibling scans with distinct
    spectral data, not a misspelling of each other. Requesting ``detail_1a``
    when only ``detail_1b`` exists must refuse to guess rather than silently
    resolving to the wrong sibling's data.
    """
    sol_dir = tmp_path / "sol_5000"
    _make_working_dir(sol_dir, "detail_1b", "detail_1b")

    resolved = resolve_manifest_working_directory(
        base_data_dir=tmp_path, sol="5000", scan="detail_1a"
    )

    assert resolved is None


def test_fuzzy_match_does_not_resolve_to_distinct_bare_letter_sibling_index(
    tmp_path: Path,
) -> None:
    """A close sole candidate with a different bare-letter sub-scan suffix must not match.

    ``HDR_a`` and ``HDR_b`` differ only in the sub-scan suffix letter itself
    (no leading digit), which is one edit apart -- within the typo
    threshold -- but they are distinct sibling scans with distinct spectral
    data, not a misspelling of each other. Requesting ``HDR_a`` when only
    ``HDR_b`` exists must refuse to guess rather than silently resolving to
    the wrong sibling's data.
    """
    sol_dir = tmp_path / "sol_6000"
    _make_working_dir(sol_dir, "HDR_b", "HDR_b")

    resolved = resolve_manifest_working_directory(base_data_dir=tmp_path, sol="6000", scan="HDR_a")

    assert resolved is None


def test_fuzzy_match_does_not_resolve_to_distinct_glued_sibling_index(
    tmp_path: Path,
) -> None:
    """A close sole candidate with a different *glued* sub-scan suffix must not match.

    ``detail1a`` and ``detail1b`` have no underscore separating the free-text
    root from the sub-scan index -- a real Loupe naming variant -- but
    ``classify_scan_class`` still treats the trailing digit-plus-letter as a
    sub-scan suffix (last char in a/b/c preceded by a digit), regardless of
    underscore tokenization. They are distinct sibling scans with distinct
    spectral data, one edit apart, which must not be treated as edit-distance
    neighbors of each other: requesting ``detail1a`` when only ``detail1b``
    exists must refuse to guess rather than silently resolving to the wrong
    sibling's data.
    """
    sol_dir = tmp_path / "sol_7000"
    _make_working_dir(sol_dir, "detail1b", "detail1b")

    resolved = resolve_manifest_working_directory(
        base_data_dir=tmp_path, sol="7000", scan="detail1a"
    )

    assert resolved is None


def test_fuzzy_match_does_not_confuse_distinct_roots_sharing_long_suffix(tmp_path: Path) -> None:
    """A long shared structural suffix must not inflate tolerance for the root.

    ``foo_sum_active_median_dark`` and ``bar_sum_active_median_dark`` share a
    long, verbatim-matching composite-reduction suffix, but ``foo`` and
    ``bar`` are a wholly different root -- not a typo of each other. The
    fuzzy threshold must be scaled from the editable root alone (``foo``,
    3 chars) rather than the full composite name (26 chars), or the long
    invariant suffix would buy enough slack to match anyway.
    """
    sol_dir = tmp_path / "sol_4000"
    _make_working_dir(sol_dir, "bar_sum_active_median_dark", "bar_sum_active_median_dark")

    resolved = resolve_manifest_working_directory(
        base_data_dir=tmp_path, sol="4000", scan="foo_sum_active_median_dark"
    )

    assert resolved is None


def test_fuzzy_match_does_not_resolve_unverified_near_neighbor(tmp_path: Path) -> None:
    """A sole near-neighbor that isn't a verified alias must not match.

    ``garde`` and ``gardi`` are one edit apart -- within the generic typo
    tolerance -- but they are two different, unrelated target names, not a
    misspelling of each other, and neither is listed in
    ``_VERIFIED_ROOT_ALIASES``. Being the only candidate present on disk is
    not evidence of a typo: requesting ``garde`` when only ``gardi`` exists
    must refuse to guess rather than silently resolving to the wrong
    target's spectral data.
    """
    sol_dir = tmp_path / "sol_8000"
    _make_working_dir(sol_dir, "gardi", "gardi")

    resolved = resolve_manifest_working_directory(
        base_data_dir=tmp_path, sol="8000", scan="garde"
    )

    assert resolved is None


def test_ambiguous_fuzzy_match_refuses_to_guess(tmp_path: Path) -> None:
    """Two equally-close misspellings must not be silently disambiguated."""
    sol_dir = tmp_path / "sol_9999"
    _make_working_dir(sol_dir, "detai", "detai")  # edit distance 1 from "detail"
    _make_working_dir(sol_dir, "detail2", "detail2")  # edit distance 1 from "detail"

    resolved = resolve_manifest_working_directory(
        base_data_dir=tmp_path, sol="9999", scan="detail"
    )

    assert resolved is None


# --- workspaces kept in a folder spanning two sols -------------------------------------------


def test_two_sol_folder_resolves_a_workspace_missing_from_the_sol_folder(tmp_path: Path) -> None:
    """Sol 1798 Pafuri_Gate ``lines``: a union of the sol 1798 and sol 1800 line scans, saved
    only under ``sol_1798_1800_colorized``."""
    _make_working_dir(tmp_path / "sol_1798", "line_1", "line_1")
    _make_working_dir(tmp_path / "sol_1800", "line_1", "line_1")
    expected = _make_working_dir(tmp_path / "sol_1798_1800_colorized", "lines", "lines")

    for sol in ("1798", "1800"):
        resolved = resolve_manifest_working_directory(base_data_dir=tmp_path, sol=sol, scan="lines")
        assert resolved == expected.resolve()


def test_sol_folder_is_not_shadowed_by_a_copy_in_the_two_sol_folder(tmp_path: Path) -> None:
    own = _make_working_dir(tmp_path / "sol_1798", "line_1", "line_1")
    union = tmp_path / "sol_1798_1800_colorized"
    _make_working_dir(union, "line_1", "line_1")
    _make_working_dir(union, "line_2", "line_2")
    _make_working_dir(union, "lines", "lines")

    resolved = resolve_manifest_working_directory(base_data_dir=tmp_path, sol="1798", scan="line_1")

    assert resolved == own.resolve()


def test_two_sol_folder_outside_the_sol_range_is_not_searched(tmp_path: Path) -> None:
    _make_working_dir(tmp_path / "sol_1797", "line_1", "line_1")
    _make_working_dir(tmp_path / "sol_1798_1800_colorized", "lines", "lines")

    assert resolve_manifest_working_directory(base_data_dir=tmp_path, sol="1797", scan="lines") is None
    assert resolve_manifest_working_directory(base_data_dir=tmp_path, sol="1801", scan="lines") is None


def test_ambiguous_two_sol_match_is_refused(tmp_path: Path) -> None:
    _make_working_dir(tmp_path / "sol_1798", "line_1", "line_1")
    _make_working_dir(tmp_path / "sol_1798_1800", "lines", "lines")
    _make_working_dir(tmp_path / "sol_1798_1800_colorized", "lines", "lines")

    with pytest.raises(ManifestResolutionError, match="Multiple Loupe manifests"):
        resolve_manifest_working_directory(base_data_dir=tmp_path, sol="1798", scan="lines")


def test_two_sol_folder_uses_the_same_typo_tolerant_matching(tmp_path: Path) -> None:
    """The verified ``meteorite``/``meteroite`` alias applies in a two-sol folder as in a sol
    folder: one matching rule for both."""
    _make_working_dir(tmp_path / "sol_1521", "power_on", "power_on")
    expected = _make_working_dir(tmp_path / "sol_1520_1521", "meteroite", "meteroite")

    resolved = resolve_manifest_working_directory(base_data_dir=tmp_path, sol="1521", scan="meteorite")

    assert resolved == expected.resolve()
