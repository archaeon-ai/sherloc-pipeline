"""Synthetic Loupe workspace with known features in all four fit domains."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sherloc_pipeline.core.calibration import calculate_loupe_wavelength_wavenumber

SOL, TARGET, SCAN = "0001", "Synthetic", "detail_1"
POINTS, CHANNELS = 16, 2148
WORKSPACE = "SrlcSpecSpecSohRaw_0000000001-00001-1_Loupe_working"


def planes():
    """Make active and dark planes, and a noisily sampled difference, before laser normalization."""
    rng = np.random.default_rng(512)
    wave, x = calculate_loupe_wavelength_wavenumber(CHANNELS)

    def band(center, width, height, axis=x):
        return height * np.exp(-4 * np.log(2) * ((axis - center) / width) ** 2)

    def nearest(center):
        return np.argmin(abs(x - center))

    shape = (3, POINTS, CHANNELS)
    dark = 600 + 2 * np.arange(CHANNELS) + rng.normal(0, 2, shape)
    difference = 32 + rng.normal(0, 8, shape)
    difference[1:] -= 30
    r1 = difference[0]
    r1[0] += band(840, 42, 220) + band(1090, 34, 130)
    r1[1] += band(1345, 140, 120) + band(1590, 75, 150)
    difference[1, 0] += band(304, 14, 450, wave)
    difference[2, 0] += band(345, 13, 300, wave)
    # The dark-subtracted spectrum has a positive offset and a featureless
    # interval for measuring noise, even in the absence of Raman peaks.
    r1[0] += band(3420, 150, 125)
    r1[1] += band(3510, 200, 21)
    # A broad weak component on anticorrelated noise.
    e = np.random.default_rng(8).normal(0, 10, 525)
    r1[2, 52:575] = 32 + (e[2:] - 2 * e[1:-1] + e[:-2]) / np.sqrt(6)
    r1[2] += band(3780, 300, 22)
    # A real narrow line partly covered by a ray.
    r1[3, 52:575] = 32 + np.random.default_rng(0).normal(0, 10, 523)
    r1[3] += band(3450, 50, 90)
    c = nearest(3450)
    r1[3, c-1:c+2] += [480, 600, 420]
    # Dark strikes separated by two clean channels leave too little to fit.
    holes = np.zeros_like(difference)
    holes[0, 4, np.flatnonzero((x > 2700) & (x < 4000))[::3]] = 54
    r1[5] += np.maximum(0, x - 900) * 0.15 + band(3300, 180, 150)
    r1[6, x > 2600] = 32 + rng.normal(0, 0.4, (x > 2600).sum())
    # Point 7 has noise alone. Point 8 peaks below the accepted center range.
    r1[8] += band(2900, 75, 160)
    r1[9] += band(3400, 190, 110)
    c = nearest(3400)
    r1[9, c:c+2] += [680, 450]
    c = nearest(3600)
    holes[0, 10, c-8:c+9] = 260
    r1[11, c:c+2] += [3000, 2100]
    r1[12] += band(3210, 75, 100) + band(3650, 80, 150)
    r1[13] += band(3450, 65, 130)
    # One measured component and one lost to a dark strike.
    r1[14] += band(3210, 75, 100) + band(3650, 53, 150)
    c = nearest(3650)
    holes[0, 14, c-1:c+2] = 280
    r1[15] += band(3400, 280, 75)
    return dark + difference, dark + holes, difference - holes


def write_workspace(data: Path) -> Path:
    """Write a four-by-four raster with unequal photodiode means and a labeled diagram."""
    sol_dir = data / f"sol_{SOL}"
    work = sol_dir / SCAN / WORKSPACE
    (work / "img").mkdir(parents=True)
    (sol_dir / f"Sol_{SOL}_{TARGET}.lpe").write_text(
        f"workspaceDictName,workspaceHumanReadableName,soffPath\n{WORKSPACE},{SCAN},{SCAN}/{WORKSPACE}/soff.xml\n"
    )
    (work / "loupe.csv").write_text(
        f"original_data_file,{WORKSPACE}\nhuman_readable_workspace,{SCAN}\n"
        f"n_spectra,{POINTS}\nn_channels,{CHANNELS}\nlaser_wavelength,248.5794\n"
        "shots_per_spec,2\naz_scale,0.6\nel_scale,0.4\nlaser_x,320\nlaser_y,240\nrotation,0\n"
        "specProcessingApplied,None\n"
    )
    (work / "photodiodeRaw.csv").write_text(
        "shot_number_0,shot_number_1\n" + "".join(f"{400+3*i},{403+3*i}\n" for i in range(POINTS))
    )
    spatial = ["az,el"] + [f"{100+i},{300+i}" for i in range(POINTS)] + ["x,y"]
    image = Image.new("RGB", (640, 480), "#262d34")
    draw = ImageDraw.Draw(image)
    draw.text((16, 12), "SYNTHETIC   /   O-H TEST SCAN", fill="#dce4e9")
    for i in range(POINTS):
        x, y = i % 4 - 1.5, i // 4 - 1.5
        spatial.append(f"{-x*1.01},{-y*1.01}")
        draw.text((306 + 100*x, 264 + 100*y), f"{i:02}", fill="#cdd3da")
    (work / "spatial.csv").write_text("\n".join(spatial) + "\n")
    image.save(work / "img" / "Synthetic.png")
    for name, frame in zip(("active", "dark", "darkSub"), planes()):
        with (work / f"{name}Spectra.csv").open("w") as stream:
            for i, region in enumerate(frame, 1):
                stream.write(",".join(f"R{i}_Channel{c}" for c in range(CHANNELS)) + "\n")
                np.savetxt(stream, region, fmt="%.10f", delimiter=",")
    return work


def run_pipeline(root: Path, detector, *, enabled=True):
    """Ingest a synthetic workspace and run all stages, using one fitting worker."""
    import copy
    from unittest.mock import patch

    from sherloc_pipeline.config import load_config
    from sherloc_pipeline.services.ingestion import IngestionService
    from sherloc_pipeline.services.pipeline import PipelineService
    from sherloc_pipeline.services.preprocessing import PreprocessingService
    from sherloc_pipeline.services.runtime import RuntimeContext

    data = root / "data" / "loupe"
    db = root / "synthetic.db"
    results = root / "results"
    work = write_workspace(data)
    config = copy.deepcopy(load_config())
    config.fitting["parallel_workers"] = config.fluorescence_fitting["parallel_workers"] = 1
    config.fitting["hydration_mask"]["enabled"] = enabled
    context = RuntimeContext.bootstrap(data_dir=data, results_dir=results, config=config)
    with patch.dict("os.environ", {"SHERLOC_DB_PATH": str(db), "SHERLOC_HANDOFF_DIR": ""}):
        ingestion = IngestionService(
            create_missing=True, database_path=db, include_spectra=True, ingestion_mode="all_regions"
        )
        ingestion.ingest_workspace(work)
        with patch.object(PreprocessingService, "_build_ml_detector", return_value=detector):
            result = PipelineService(context=context).run_full_pipeline(sol=SOL, target=TARGET, scan=SCAN)
        ingestion.engine.dispose()
    return db, result
