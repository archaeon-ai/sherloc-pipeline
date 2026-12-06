"""Spectra per region of a Loupe workspace, counted from its spectra files.

A Loupe spectra file (``activeSpectra.csv``, ``darkSpectra.csv``,
``darkSubSpectra.csv`` and the laser-normalized ``darkSubSpectraN.csv``)
holds three regions. Each region is a ``R<k>_Channel0,...`` header line
followed by one row per spectrum::

    R1_Channel0,...   <- header
    <n rows>
    R2_Channel0,...   <- header (the normalized file repeats R1_Channel*)
    <n rows>
    R3_Channel0,...   <- header
    <n rows>

``loupe.csv`` also records ``n_spectra``. For most workspaces the two agree.
A multishot reduction workspace can hold fewer spectra per region than its
``n_spectra`` says (the reduction keeps one spectrum per scan point of the
acquisition it reduces, while ``loupe.csv`` keeps the acquisition's count).
The spectra files are what the pipeline reads, so their count wins; the
disagreement is logged and returned as a note the caller can record.

A file whose regions hold different counts, a file without three region
headers, or two spectra files that disagree are refused.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

#: The workspace spectra files whose region counts must agree.
SPECTRA_FILES: Tuple[str, ...] = (
    "activeSpectra.csv",
    "darkSpectra.csv",
    "darkSubSpectra.csv",
)

N_REGIONS = 3

_HEADER = re.compile(r"^R\d+_Channel\d+$")


class RegionCountError(ValueError):
    """A spectra file's region layout is malformed, or two files disagree."""


@dataclass(frozen=True)
class RegionCount:
    """The spectra-per-region count to use for a workspace.

    Attributes:
        n_spectra: The count to slice each region with.
        metadata_n_spectra: ``n_spectra`` from ``loupe.csv`` (None if absent).
        file_counts: Per file read, its three region counts.
        note: Set when the file count differs from ``metadata_n_spectra``;
            a one-line description the caller can record with the scan.
    """

    n_spectra: int
    metadata_n_spectra: Optional[int]
    file_counts: Tuple[Tuple[str, Tuple[int, ...]], ...] = field(default=())
    note: Optional[str] = None


def region_row_counts(csv_path: Path) -> List[int]:
    """Return the number of data rows under each region header of a spectra file.

    A header line is one whose first cell is ``R<k>_Channel<j>``. Blank lines
    are skipped. Raises :class:`RegionCountError` if the file does not start
    with a header.
    """
    counts: List[int] = []
    with open(csv_path, "r", encoding="utf-8") as handle:
        for line in handle:
            # Only the first cell is needed; Loupe spectra files are unquoted.
            first = line.split(",", 1)[0].strip()
            if not first and not line.strip():
                continue
            if _HEADER.match(first):
                counts.append(0)
            elif not counts:
                raise RegionCountError(
                    f"{Path(csv_path).name}: the first line is not a region section header"
                )
            else:
                counts[-1] += 1
    return counts


def _checked_counts(csv_path: Path) -> Tuple[int, ...]:
    counts = region_row_counts(csv_path)
    name = Path(csv_path).name
    if len(counts) != N_REGIONS:
        raise RegionCountError(
            f"{name}: expected {N_REGIONS} region section headers (R1, R2, R3), "
            f"found {len(counts)} (rows per section: {counts})"
        )
    if len(set(counts)) != 1:
        raise RegionCountError(
            f"{name}: regions hold different numbers of spectra "
            f"(R1={counts[0]}, R2={counts[1]}, R3={counts[2]})"
        )
    if counts[0] == 0:
        raise RegionCountError(f"{name}: regions hold no spectra")
    return tuple(counts)


def resolve_region_count(
    working_dir: Path,
    metadata_n_spectra: Optional[int],
    *,
    extra_files: Sequence[Path] = (),
    workspace_label: Optional[str] = None,
) -> RegionCount:
    """Count spectra per region from a workspace's spectra files.

    Reads every file of :data:`SPECTRA_FILES` present in ``working_dir`` plus
    ``extra_files`` (each must exist). Each file must hold three regions of
    equal count and all files must agree; otherwise :class:`RegionCountError`
    is raised.

    When the count equals ``metadata_n_spectra``, that value is returned with
    no note. When no spectra file is present, ``metadata_n_spectra`` is
    returned unchanged (there is nothing to count). When they differ, the
    file count is returned, a WARNING naming both numbers and the workspace is
    logged, and ``note`` carries the same text.

    Args:
        working_dir: The Loupe working directory.
        metadata_n_spectra: ``n_spectra`` from ``loupe.csv``, or None.
        extra_files: Further spectra files that must agree (for example the
            laser-normalized file written outside the workspace).
        workspace_label: Name used in the warning; defaults to the working
            directory's parent folder name (the human-readable workspace).
    """
    working_dir = Path(working_dir)
    paths: List[Path] = [
        working_dir / name for name in SPECTRA_FILES if (working_dir / name).is_file()
    ]
    paths.extend(Path(p) for p in extra_files)

    file_counts = tuple((p.name, _checked_counts(p)) for p in paths)
    if not file_counts:
        if metadata_n_spectra is None:
            raise RegionCountError(
                f"{working_dir}: no spectra file to count and no n_spectra in loupe.csv"
            )
        return RegionCount(n_spectra=int(metadata_n_spectra), metadata_n_spectra=int(metadata_n_spectra))

    distinct = {counts[0] for _, counts in file_counts}
    if len(distinct) != 1:
        detail = ", ".join(f"{name}={counts[0]}" for name, counts in file_counts)
        raise RegionCountError(
            f"spectra files disagree on spectra per region ({detail})"
        )
    n_file = distinct.pop()

    if metadata_n_spectra is not None and int(metadata_n_spectra) == n_file:
        return RegionCount(
            n_spectra=int(metadata_n_spectra),
            metadata_n_spectra=int(metadata_n_spectra),
            file_counts=file_counts,
        )

    label = workspace_label or working_dir.parent.name or working_dir.name
    note = (
        f"spectra per region from the spectra files ({n_file}) differs from "
        f"loupe.csv n_spectra ({metadata_n_spectra}) in workspace {label}; "
        f"using {n_file}"
    )
    logger.warning("REGION COUNT MISMATCH: %s", note)
    return RegionCount(
        n_spectra=n_file,
        metadata_n_spectra=None if metadata_n_spectra is None else int(metadata_n_spectra),
        file_counts=file_counts,
        note=note,
    )


def metadata_n_spectra(value: object) -> Optional[int]:
    """Parse a ``loupe.csv`` ``n_spectra`` value; None if absent or not a number."""
    if value is None:
        return None
    try:
        return int(float(value))  # loupe.csv values may be read as float
    except (TypeError, ValueError):
        return None


def merge_notes(notes: List[str], new: Iterable[Optional[str]]) -> None:
    """Append each non-empty note of ``new`` to ``notes`` once."""
    for note in new:
        if note and note not in notes:
            notes.append(note)
