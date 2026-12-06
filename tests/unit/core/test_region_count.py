"""Spectra per region counted from a workspace's spectra files (models/region_count.py).

A multishot reduction workspace can hold fewer spectra per region than its
loupe.csv ``n_spectra`` says. Every workspace here is synthetic and written in
the test: point k of region r holds ``100*r + k + 1`` on every channel of
darkSubSpectra.csv, and the photodiode means give point k the laser
normalization factor ``2**k``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from sherloc_pipeline.core.calibration import calculate_loupe_wavelength_wavenumber
from sherloc_pipeline.core.data_ingestion import DataIngestion
from sherloc_pipeline.core.laser_normalization import process_laser_normalization
from sherloc_pipeline.models.region_count import (
    RegionCountError,
    region_row_counts,
    resolve_region_count,
)
from sherloc_pipeline.models.ingestion import LoupeWorkspaceParser

N_CHANNELS = 2148
DECLARED = 100  # loupe.csv n_spectra of the reductions
WORKSPACE = "synthetic_median_all"


def value(region: int, point: int) -> float:
    return 100.0 * region + point + 1


def spectra_text(counts: Sequence[int], offset: float = 0.0) -> str:
    lines = []
    for region, count in zip((1, 2, 3), counts):
        lines.append(",".join(f"R{region}_Channel{c}" for c in range(N_CHANNELS)))
        for point in range(count):
            lines.append(",".join([f"{value(region, point) + offset:g}"] * N_CHANNELS))
    return "\n".join(lines) + "\n"


def write_workspace(
    root: Path,
    n: int,
    declared: int = DECLARED,
    dark_sub_counts: Sequence[int] | None = None,
    active_counts: Sequence[int] | None = None,
) -> Path:
    """Write a Loupe workspace holding ``n`` spectra per region."""
    work = root / WORKSPACE / "SrlcSpecSpecSohRaw_0000000001-00001-1_Loupe_working"
    work.mkdir(parents=True)
    (work / "loupe.csv").write_text(
        "original_data_file,SrlcSpecSpecSohRaw_0000000001-00001-1_Loupe_working\n"
        f"human_readable_workspace,{WORKSPACE}\n"
        f"n_spectra,{declared}\n"
        f"n_channels,{N_CHANNELS}\n"
        "laser_wavelength,248.5794\n"
        "shots_per_spec,2\n"
        "az_scale,0.6\nel_scale,0.4\nlaser_x,800\nlaser_y,600\nrotation,20\n"
        "specProcessingApplied,None\n"
    )
    # Mean photodiode 2**(n-1-k) * 100 -> factor max/pd = 2**k for point k.
    pd_rows = [f"{2 ** (n - 1 - k) * 100},{2 ** (n - 1 - k) * 100}" for k in range(n)]
    (work / "photodiodeRaw.csv").write_text("shot_number_0,shot_number_1\n" + "\n".join(pd_rows) + "\n")
    spatial = ["az,el"] + [f"{1000 + k},{-4000 + k}" for k in range(n)]
    spatial += ["x,y"] + [f"{0.1 * k:.3f},{0.2 * k:.3f}" for k in range(n)]
    (work / "spatial.csv").write_text("\n".join(spatial) + "\n")
    counts = (n, n, n)
    (work / "activeSpectra.csv").write_text(spectra_text(active_counts or counts, offset=50.0))
    (work / "darkSpectra.csv").write_text(spectra_text(counts, offset=-value(3, n)))
    (work / "darkSubSpectra.csv").write_text(spectra_text(dark_sub_counts or counts))
    return work


def ingestion_for(root: Path) -> DataIngestion:
    return DataIngestion(base_data_dir=root, results_dir=root / "results")


def normalize(work: Path, out: Path) -> Path:
    return process_laser_normalization(
        work, sol="0", target="synthetic", scan="synthetic",
        generate_plots=False, output_dir=out,
    )


def expected_r123(ingestion: DataIngestion, point: int, factor: float = 1.0) -> np.ndarray:
    wavelength, _ = calculate_loupe_wavelength_wavenumber(N_CHANNELS)
    regions = ingestion.config.spectral_regions
    out = np.zeros(N_CHANNELS)
    for region, lo, hi in (
        (1, regions.r1_wavelength_min, regions.r1_wavelength_max),
        (2, regions.r2_wavelength_min, regions.r2_wavelength_max),
        (3, regions.r3_wavelength_min, regions.r3_wavelength_max),
    ):
        out[(wavelength >= lo) & (wavelength <= hi)] = value(region, point) * factor
    return out


def check_frames(spectra, ingestion: DataIngestion, n: int, factors: np.ndarray) -> None:
    for key in ("R1", "fluorescence", "R123"):
        point_cols = [c for c in spectra[key].columns if isinstance(c, int)]
        assert point_cols == list(range(n)), key
    for k in range(n):
        np.testing.assert_allclose(spectra["R1"][k].to_numpy(float), value(1, k) * factors[k])
        np.testing.assert_allclose(
            spectra["fluorescence"][k].to_numpy(float), (value(2, k) + value(3, k)) * factors[k]
        )
        np.testing.assert_allclose(spectra["R123"][k].to_numpy(float), expected_r123(ingestion, k, factors[k]))


@pytest.mark.parametrize("n", [3, 2])
class TestReductionHoldingFewerSpectraThanDeclared:
    """loupe.csv says n_spectra 100; each region of every spectra file holds n."""

    def test_resolver_uses_the_file_count_and_warns(self, tmp_path, caplog, n):
        work = write_workspace(tmp_path, n)
        with caplog.at_level(logging.WARNING, logger="sherloc_pipeline.models.region_count"):
            resolved = resolve_region_count(work, DECLARED)
        assert resolved.n_spectra == n
        assert resolved.metadata_n_spectra == DECLARED
        assert [counts for _, counts in resolved.file_counts] == [(n, n, n)] * 3
        assert resolved.note is not None
        for text in (str(n), str(DECLARED), WORKSPACE):
            assert text in resolved.note
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1 and resolved.note in warnings[0].getMessage()

    def test_ingest_counts_points_from_the_files(self, tmp_path, n):
        work = write_workspace(tmp_path, n)
        result = LoupeWorkspaceParser(work, sol_number=1).parse()
        assert result.scan.n_points == n
        assert len(result.scan_points) == n
        assert len(result.notes) == 1 and str(DECLARED) in result.notes[0]

    def test_raw_restructure_r1_fluorescence_r123(self, tmp_path, n):
        work = write_workspace(tmp_path, n)
        ingestion = ingestion_for(tmp_path)
        spectra = ingestion.process_raw_spectra(work)
        check_frames(spectra, ingestion, n, np.ones(n))
        assert len(ingestion.region_count_notes) == 1

    def test_laser_normalization_and_normalized_restructure(self, tmp_path, n):
        work = write_workspace(tmp_path, n)
        normalized = normalize(work, tmp_path / "results")
        lines = normalized.read_text().splitlines()
        assert len(lines) == 3 * n + 3
        factors = 2.0 ** np.arange(n)
        for region, start in zip((1, 2, 3), (0, n + 1, 2 * n + 2)):
            for k in range(n):
                row = np.array(lines[start + 1 + k].split(","), dtype=float)
                np.testing.assert_allclose(row, value(region, k) * factors[k])

        ingestion = ingestion_for(tmp_path)
        spectra = ingestion.process_normalized_spectra(work, normalized_file=normalized)
        check_frames(spectra, ingestion, n, factors)
        # The same note is recorded once however many readers resolve the count.
        ingestion.process_raw_spectra(work)
        assert len(ingestion.region_count_notes) == 1

    def test_raw_planes(self, tmp_path, n):
        work = write_workspace(tmp_path, n)
        planes = ingestion_for(tmp_path).load_active_dark_planes(work)
        for plane in planes.values():
            for region in ("R1", "R2", "R3"):
                assert plane[region].shape == (n, N_CHANNELS)
        np.testing.assert_allclose(planes["active"]["R2"][:, 0], [value(2, k) + 50 for k in range(n)])


class TestCountMatchingWorkspaceUnchanged:
    def test_no_note_no_warning_and_metadata_count(self, tmp_path, caplog):
        work = write_workspace(tmp_path, 4, declared=4)
        ingestion = ingestion_for(tmp_path)
        with caplog.at_level(logging.WARNING):
            spectra = ingestion.process_raw_spectra(work)
            planes = ingestion.load_active_dark_planes(work)
            normalized = normalize(work, tmp_path / "results")
            normalized_spectra = ingestion.process_normalized_spectra(work, normalized_file=normalized)
            result = LoupeWorkspaceParser(work, sol_number=1).parse()
        assert not [r for r in caplog.records if "REGION COUNT" in r.getMessage()]
        assert ingestion.region_count_notes == []
        assert result.notes == [] and result.scan.n_points == 4
        check_frames(spectra, ingestion, 4, np.ones(4))
        check_frames(normalized_spectra, ingestion, 4, 2.0 ** np.arange(4))
        assert planes["dark"]["R3"].shape == (4, N_CHANNELS)

        # Same frames as slicing with loupe.csv n_spectra directly (the former path).
        dark_sub = ingestion.load_dark_subtracted_spectra(work)
        declared = int(ingestion.load_scan_metadata(work)["n_spectra"])
        assert spectra["R1"].equals(ingestion.restructure_raman_data(dark_sub, declared))
        assert spectra["fluorescence"].equals(ingestion.restructure_fluorescence_data(dark_sub, declared))
        assert spectra["R123"].equals(ingestion.create_r123_spectrum(dark_sub, declared))

    def test_committed_fixture_workspace_resolves_to_its_n_spectra(self, fixtures_path):
        work = (
            fixtures_path / "loupe" / "sol_0921" / "detail_1"
            / "SrlcSpecSpecSohRaw_0748731411-51550-1_Loupe_working"
        )
        resolved = resolve_region_count(work, 100)
        assert resolved.n_spectra == 100 and resolved.note is None


class TestMalformedRefused:
    @pytest.mark.parametrize("declared", [DECLARED, 3])
    def test_regions_with_different_counts(self, tmp_path, declared):
        work = write_workspace(tmp_path, 3, declared=declared, dark_sub_counts=(3, 3, 2))
        with pytest.raises(RegionCountError, match="different numbers"):
            ingestion_for(tmp_path).process_raw_spectra(work)
        with pytest.raises(ValueError, match="different numbers"):
            normalize(work, tmp_path / "results")
        assert not (tmp_path / "results" / "darkSubSpectraN.csv").exists()

    def test_spectra_files_that_disagree(self, tmp_path):
        work = write_workspace(tmp_path, 2, active_counts=(3, 3, 3))
        ingestion = ingestion_for(tmp_path)
        with pytest.raises(RegionCountError, match="disagree"):
            ingestion.process_raw_spectra(work)
        with pytest.raises(RegionCountError, match="disagree"):
            ingestion.load_active_dark_planes(work)
        with pytest.raises(ValueError, match="disagree"):
            normalize(work, tmp_path / "results")

    def test_normalized_file_that_disagrees_with_the_workspace(self, tmp_path):
        work = write_workspace(tmp_path, 3)
        other = tmp_path / "other"
        other.mkdir()
        bad = other / "darkSubSpectraN.csv"
        bad.write_text(spectra_text((2, 2, 2)))
        with pytest.raises(RegionCountError, match="disagree"):
            ingestion_for(tmp_path).process_normalized_spectra(work, normalized_file=bad)

    def test_missing_region_headers(self, tmp_path):
        work = write_workspace(tmp_path, 3)
        text = spectra_text((3, 3, 3)).splitlines()
        (work / "darkSubSpectra.csv").write_text("\n".join(text[:4] + text[5:8] + text[9:]) + "\n")
        assert region_row_counts(work / "darkSubSpectra.csv") == [9]
        with pytest.raises(RegionCountError, match="section header"):
            ingestion_for(tmp_path).process_raw_spectra(work)

    def test_ingest_keeps_n_spectra_and_notes_a_malformed_layout(self, tmp_path):
        work = write_workspace(tmp_path, 3, dark_sub_counts=(3, 3, 2))
        result = LoupeWorkspaceParser(work, sol_number=1).parse()
        assert result.scan.n_points == DECLARED
        assert len(result.notes) == 1 and "different numbers" in result.notes[0]
