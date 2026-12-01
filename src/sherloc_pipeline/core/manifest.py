from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


class ManifestResolutionError(RuntimeError):
    """Raised when Loupe manifest discovery cannot uniquely resolve a working directory."""


@dataclass(frozen=True)
class ManifestCandidate:
    workspace: str
    working_dir: Path
    source: str
    metadata: Dict[str, str]


def _iter_working_directories(sol_dir: Path) -> Iterable[Path]:
    if not sol_dir.exists():
        return

    for scan_dir in sol_dir.iterdir():
        if not scan_dir.is_dir():
            continue
        if scan_dir.name.startswith(".") or "archive" in scan_dir.name.lower():
            continue
        for candidate in scan_dir.iterdir():
            if candidate.is_dir() and candidate.name.endswith("_Loupe_working"):
                yield candidate


def _read_loupe_manifest(loupe_path: Path) -> Optional[Dict[str, str]]:
    try:
        with loupe_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            manifest: Dict[str, str] = {}
            for row in reader:
                if not row:
                    continue
                key = str(row[0]).strip()
                if not key:
                    continue
                value = ""
                if len(row) > 1:
                    value = str(row[1]).strip()
                manifest[key] = value
    except Exception as exc:
        raise ManifestResolutionError(f"Failed to parse Loupe manifest at {loupe_path}: {exc}") from exc

    return manifest or None


def _build_manifest_candidates(sol_dir: Path) -> List[ManifestCandidate]:
    candidates: List[ManifestCandidate] = []
    for working_dir in _iter_working_directories(sol_dir):
        loupe_path = working_dir / "loupe.csv"
        if not loupe_path.exists():
            continue
        manifest = _read_loupe_manifest(loupe_path)
        if not manifest:
            continue
        workspace = (
            manifest.get("human_readable_workspace")
            or manifest.get("workspace")
            or manifest.get("scan")
        )
        if not workspace:
            continue
        candidates.append(
            ManifestCandidate(
                workspace=str(workspace).strip(),
                working_dir=working_dir,
                source=str(loupe_path),
                metadata=manifest,
            )
        )
    return candidates


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings."""
    if a == b:
        return 0
    len_a, len_b = len(a), len(b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    previous_row = list(range(len_b + 1))
    for i, char_a in enumerate(a, start=1):
        current_row = [i]
        for j, char_b in enumerate(b, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = previous_row[j] + 1
            substitute_cost = previous_row[j - 1] + (char_a != char_b)
            current_row.append(min(insert_cost, delete_cost, substitute_cost))
        previous_row = current_row
    return previous_row[-1]


# Composite reduction vocabulary (mirrors the recognized multishot reduction
# suffixes, e.g. ``_sum_active_median_dark``, ``_sum_active_sum_dark``,
# ``_median_all``). These tokens are drawn from the pipeline's own controlled
# naming, never freehand-transcribed by Loupe, so a mismatch here means two
# genuinely different composite reductions -- not a typo -- and must not be
# corrected by edit distance.
_STRUCTURAL_TOKENS = frozenset({"sum", "active", "median", "dark", "all", "mean"})

# Per-token cap on how far a single editable (root) token may drift under
# edit distance before it's rejected as unrelated rather than a typo. Real
# single-word Loupe typos observed so far (e.g. sol 1521's ``meteroite`` for
# ``meteorite``) are 1-2 edits; this is deliberately tight -- it exists to
# stop the aggregate, length-scaled threshold below from being satisfied by
# a root token that's simply a different word.
_MAX_ROOT_TOKEN_EDIT_DISTANCE = 2

# Root-token pairs that are VERIFIED Loupe transcription typos -- confirmed,
# for each entry, that the on-disk manifest and the DB-corrected scan_name
# refer to the *same physical scan* (not just a nearby edit distance). Edit
# distance alone is not evidence of a typo: two genuinely different target
# names (e.g. ``garde`` vs ``gardi``) can be one edit apart by coincidence,
# and being the sole candidate present on disk does not make that guess
# authoritative -- silently resolving to it would point the pipeline at an
# unrelated target's spectral data. The fuzzy fallback therefore only
# bridges a root-token mismatch when the pair is listed here; add an entry
# only after confirming the identity out-of-band (e.g. against mission
# planning records or the raw sequence metadata), never from distance alone.
_VERIFIED_ROOT_ALIASES = frozenset(
    {
        frozenset({"meteorite", "meteroite"}),  # sol 1521 (issue #16)
    }
)

# Sub-scan suffix letters, mirroring the sub-scan rule in
# ``models.spectra.classify_scan_class``/``derive_parent_name`` (last char in
# a/b/c preceded by a digit or the token boundary).
_SUB_SCAN_SUFFIXES = ("a", "b", "c")

# A sub-scan suffix (one or more digits then a/b/c) trailing a token,
# whether or not it's split into its own underscore token. Mirrors
# ``classify_scan_class``'s rule, which checks the raw scan name's last
# char rather than an underscore-delimited token -- so ``detail1a`` (a real
# Loupe naming variant with no separator before the index) is a sub-scan
# suffix glued onto free text just as much as the ``1a`` in ``detail_1a``,
# and ``detail1a``/``detail1b`` are distinct sub-scans with distinct
# spectral data, never edit-distance neighbors of each other.
_SUB_SCAN_SUFFIX_PATTERN = re.compile(r"\d+[abc]$")


def _is_index_token(token: str) -> bool:
    """True when a token is, or ends with, a repeat- or sub-scan index.

    Covers a bare repeat index (``1``, ``2``), an alphanumeric sub-scan
    index (``1a``, ``500b``), a bare sub-scan suffix (``a``, ``b``, ``c``),
    and a sub-scan suffix glued directly onto free text (``detail1a``) --
    all of which distinguish genuinely different sibling scans with
    distinct spectral data, never a misspelling of one another.
    """
    if token.isdigit():
        return True
    if token in _SUB_SCAN_SUFFIXES:
        return True
    return bool(_SUB_SCAN_SUFFIX_PATTERN.search(token))


def _typo_distance(normalized_scan: str, workspace: str) -> Optional[int]:
    """Edit distance restricted to the free-text root of underscore-delimited names.

    Loupe composite/repeat-scan names encode structure in ``_``-separated
    tokens -- a repeat index (``detail_1`` vs ``detail_2``), an alphanumeric
    or bare-letter sub-scan index (``detail_1a`` vs ``detail_1b``, ``HDR_a``
    vs ``HDR_b``, or the glued ``detail1a`` vs ``detail1b``), or a composite
    reduction method (``..._sum_active_median_dark``). Those tokens
    distinguish genuinely different sibling scans, not a misspelling of the
    same one, so they must match exactly; only a non-index, non-structural
    token (the scan/target root, e.g. sol 1521's ``meteroite`` for
    ``meteorite``) may be corrected by edit distance, and only up to
    ``_MAX_ROOT_TOKEN_EDIT_DISTANCE`` per token. Returns ``None`` when the
    two names aren't structurally comparable (different token count, an
    index/structural token that doesn't match verbatim, a root-token
    mismatch that isn't a verified alias (see ``_VERIFIED_ROOT_ALIASES``),
    or a root token that drifts past the per-token cap) rather than a
    candidate for typo correction.
    """
    scan_tokens = normalized_scan.split("_")
    workspace_tokens = workspace.split("_")
    if len(scan_tokens) != len(workspace_tokens):
        return None

    total = 0
    for scan_token, workspace_token in zip(scan_tokens, workspace_tokens):
        if scan_token == workspace_token:
            continue
        if (
            _is_index_token(scan_token)
            or _is_index_token(workspace_token)
            or scan_token in _STRUCTURAL_TOKENS
            or workspace_token in _STRUCTURAL_TOKENS
        ):
            return None
        if frozenset({scan_token, workspace_token}) not in _VERIFIED_ROOT_ALIASES:
            return None
        token_distance = _edit_distance(scan_token, workspace_token)
        if token_distance > _MAX_ROOT_TOKEN_EDIT_DISTANCE:
            return None
        total += token_distance
    return total


def _editable_root_length(normalized_scan: str) -> int:
    """Length of the free-text root tokens only, excluding structural/index ones.

    Used to scale the fuzzy-match tolerance -- the invariant composite
    suffix (``_sum_active_median_dark`` and friends) and repeat/sub-scan
    index tokens (see ``_is_index_token``) must match verbatim (see
    ``_typo_distance``) and contribute nothing to the actual typo budget, so
    they must not inflate the tolerance applied to the editable root either.
    """
    tokens = normalized_scan.split("_")
    return sum(
        len(token)
        for token in tokens
        if not _is_index_token(token) and token not in _STRUCTURAL_TOKENS
    )


def _fuzzy_match_candidates(
    candidates: List[ManifestCandidate], normalized_scan: str
) -> List[ManifestCandidate]:
    """Typo-tolerant fallback when no candidate's workspace matches exactly.

    Resolve by nearest typo distance (see ``_typo_distance``), but only when
    the mismatched root token is a VERIFIED alias (``_VERIFIED_ROOT_ALIASES``)
    and exactly one candidate is unambiguously closest. Being the sole
    candidate on disk is not, by itself, evidence of a typo -- a genuinely
    different target name can coincidentally be a near edit-distance
    neighbor -- so an unverified mismatch never matches here, and two
    similarly-misspelled scans are never silently disambiguated either.
    Either way, guessing wrong would point the pipeline at the wrong
    spectral data.
    """
    threshold = max(1, round(_editable_root_length(normalized_scan) * 0.2))
    scored = []
    for candidate in candidates:
        distance = _typo_distance(normalized_scan, candidate.workspace.strip().casefold())
        if distance is None:
            continue
        scored.append((distance, candidate))
    scored.sort(key=lambda pair: pair[0])

    if not scored or scored[0][0] > threshold:
        return []
    if len(scored) > 1 and scored[1][0] == scored[0][0]:
        return []  # Ambiguous -- refuse to guess.
    return [scored[0][1]]


def _match_candidates(
    candidates: List[ManifestCandidate], normalized_scan: str
) -> List[ManifestCandidate]:
    """The candidates whose workspace names the scan: exact (case-folded) matches,
    else the typo-tolerant fallback (``_fuzzy_match_candidates``)."""
    matches = [
        candidate
        for candidate in candidates
        if candidate.workspace.strip().casefold() == normalized_scan
    ]
    return matches or _fuzzy_match_candidates(candidates, normalized_scan)


# A Loupe folder that spans two sols, e.g. ``sol_1798_1800_colorized``: a
# workspace built from scans taken on both sols (such as a ``lines`` union of
# the two sols' line scans) is saved there, not under either sol's own folder.
_MULTI_SOL_DIR = re.compile(r"^sol_(\d+)_(\d+)(?:_.*)?$")


def _multi_sol_dirs(base_data_dir: Path, sol: str) -> List[Path]:
    """The ``sol_<a>_<b>[_*]`` folders under ``base_data_dir`` with a < b and
    a <= sol <= b, in name order."""
    try:
        number = int(sol)
    except (TypeError, ValueError):
        return []
    if not base_data_dir.is_dir():
        return []
    found = []
    for path in sorted(base_data_dir.iterdir()):
        match = _MULTI_SOL_DIR.match(path.name)
        if not match or not path.is_dir():
            continue
        first, last = int(match.group(1)), int(match.group(2))
        if first < last and first <= number <= last:
            found.append(path)
    return found


def resolve_manifest_working_directory(
    base_data_dir: Path,
    sol: str,
    scan: str,
) -> Optional[Path]:
    """The working directory whose Loupe manifest names ``scan`` on ``sol``.

    The sol's own folder (``sol_<sol>``) is searched first. Only when nothing
    there matches are the folders spanning two sols that include ``sol``
    searched (``sol_<a>_<b>[_*]``, see ``_multi_sol_dirs``), with the same
    matching. So a copy of a single-sol scan kept in a two-sol folder never
    shadows the scan's own folder. More than one match refuses.
    """
    normalized_scan = scan.strip().casefold()
    matches = _match_candidates(
        _build_manifest_candidates(base_data_dir / f"sol_{sol}"), normalized_scan
    )
    if not matches:
        for folder in _multi_sol_dirs(base_data_dir, sol):
            matches.extend(
                _match_candidates(_build_manifest_candidates(folder), normalized_scan)
            )

    if not matches:
        return None

    if len(matches) > 1:
        paths = ", ".join(str(candidate.working_dir) for candidate in matches)
        raise ManifestResolutionError(
            f"Multiple Loupe manifests match sol {sol} scan {scan}: {paths}. "
            "Prune archives or verify loupe.csv entries."
        )

    working_dir = matches[0].working_dir
    required_files = [
        "loupe.csv",
        "spatial.csv",
        "darkSubSpectra.csv",
        "photodiodeRaw.csv",
    ]
    missing = [name for name in required_files if not (working_dir / name).exists()]
    if missing:
        raise ManifestResolutionError(
            f"Manifest match {working_dir} missing required files: {', '.join(missing)}"
        )

    return working_dir.resolve()


__all__ = ["ManifestResolutionError", "resolve_manifest_working_directory"]
