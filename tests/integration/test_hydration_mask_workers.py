"""Changing the number of hydration workers must preserve point order and results."""

import copy
from unittest.mock import patch

import numpy as np
import pandas as pd

from sherloc_pipeline.config import load_config
from sherloc_pipeline.core.calibration import calculate_loupe_wavelength_wavenumber
from sherloc_pipeline.core.hydration_mask import HydrationMaskConfig, hydration_masks
from sherloc_pipeline.core.mask_application import derive_region_channel_masks
from sherloc_pipeline.services import fitting
from sherloc_pipeline.services.runtime import RuntimeContext
from tests.synthetic_hydration import CHANNELS, POINTS, SCAN, SOL, TARGET, planes, write_workspace


def test_one_and_eight_workers_give_the_same_hydration_results(tmp_path):
    data = tmp_path / "data"
    write_workspace(data)
    config = copy.deepcopy(load_config())
    r1 = derive_region_channel_masks(config)[1]["R1"]
    channels = np.flatnonzero(r1)
    x = calculate_loupe_wavelength_wavenumber(CHANNELS)[1][r1]
    _, dark, difference = planes()
    y = difference[0][:, r1]
    excluded = hydration_masks(x, y, dark[0][:, r1], HydrationMaskConfig.from_config(config))
    masks = {i: channels[mask].tolist() for i, mask in enumerate(excluded)}
    frame = pd.DataFrame(y.T, columns=range(POINTS))
    frame.insert(0, "raman_shift", x)

    def run(workers):
        config.fitting["parallel_workers"] = workers
        root = tmp_path / f"workers-{workers}"
        folder = root / TARGET / f"{SOL}_{SCAN}"
        folder.mkdir(parents=True)
        for level in ("normalized", "normalized_despiked"):
            frame.to_csv(folder / f"{SOL}_{TARGET}_{SCAN}_R1_{level}.csv", index=False)
        context = RuntimeContext.bootstrap(data_dir=data, results_dir=root, config=config)
        result = fitting.FittingService(context=context).fit_hydration(
            sol=SOL, target=TARGET, scan=SCAN, hydration_masks=masks,
        )
        assert result.metadata["points_fitted"] == POINTS
        assert result.metadata["total_accepted_peaks"] > 0
        missing = result.metadata["not_measured"]["masks"]
        assert missing["3"]["R1"] and missing["4"]["R1"] and missing["5"]["R1"] is None
        assert not missing["1"]["R1"]
        outputs = {p.relative_to(folder): p.read_bytes() for p in result.artifacts}
        assert any(p.suffix == ".png" for p in outputs)
        assert any(p.name.endswith("_sizes.json") for p in outputs)
        return result.metadata, result.warnings, outputs

    with patch.object(fitting, "ProcessPoolExecutor", wraps=fitting.ProcessPoolExecutor) as pool:
        expected = run(1)
        pool.assert_not_called()
        actual = run(8)
        pool.assert_called_once_with(max_workers=8)
    assert actual[:2] == expected[:2]
    assert actual[2].keys() == expected[2].keys()
    for filename, contents in actual[2].items():
        assert contents == expected[2][filename], filename
