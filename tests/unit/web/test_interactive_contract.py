"""Characterize the Workbench's interactive calculations on synthetic arrays."""

import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sherloc_pipeline.core import fluor_fitting
from sherloc_pipeline.core.fluor_id import classify_fluor_peaks
from sherloc_pipeline.core.preprocessing import DespikeParams, despike_r1_spectrum
from sherloc_pipeline.models.fitting import PeakFit
from sherloc_pipeline.services import map_fitting
from sherloc_pipeline.services.fitting import _PersistGate
from sherloc_pipeline.web import schemas
from sherloc_pipeline.web.routes import processing
from tests.unit.services.test_hydration_rising_baseline import X, _spectra

# Public component settings. The response must describe the parameters
# actually applied, including domain-specific model selection.
PROFILES = {
    "minerals": ([700, 1200], [22, 90], 5, 3),
    "organics": ([1250, 1850], [40, 200], 2, 2),
    "hydration": ([2800, 3900], [50, 300], 2, 2),
    "fluorescence": ([276, 357], [7, 35], 4, 10),
}


def fit_body(domain, selection="aicc"):
    bounds, widths, count, snr = PROFILES[domain]
    axis = np.linspace(250, 360, 441) if domain == "fluorescence" else np.arange(600, 4001, 5)
    center = {"minerals": 1000, "organics": 1550, "hydration": 3420, "fluorescence": 304}[domain]
    signal = 10 * np.exp(-4 * np.log(2) * ((axis - center) / sum(widths) * 2) ** 2)
    y = signal + 0.01 * np.cos(axis)
    return {
        "wavenumber": axis.tolist(),
        "intensity": y.tolist(),
        "params": {
            "fitting": {
                "domain": domain,
                "wavenumber_range": bounds,
                "fwhm_bounds": widths,
                "max_peaks": count,
                "min_snr": snr,
                "model_selection": selection,
            }
        },
    }


def request_for(config):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(config=config)))


def config_hash(values):
    canonical = json.dumps(values, sort_keys=True, default=str).encode()
    return "sha256:" + hashlib.sha256(canonical).hexdigest()[:12]


async def check_route(client, config, name, body):
    before = copy.deepcopy(body)
    request = getattr(schemas, name.title() + "Request").model_validate(body)
    direct = getattr(processing, "process_" + name)(request_for(config), request)
    response = await client.post("/api/process/" + name, json=body)
    assert response.status_code == 200, response.text
    assert response.json() == direct.model_dump(mode="json")
    assert body == before
    return response.json()


@pytest.mark.asyncio
async def test_interactive_despike_uses_the_protected_windows(client, fake_config):
    x = np.arange(600.0, 1500.0, 5.0)
    y = np.cos(x / 50.0)
    y[6] = y[77] = 250.0
    params = dict(window_size=7, zscore_threshold=6, max_iterations=1, sulfate_guard=True)
    result = await check_route(
        client,
        fake_config,
        "despike",
        dict(wavenumber=x.tolist(), intensity=y.tolist(), params=params),
    )
    expected, mask = despike_r1_spectrum(
        pd.Series(y, index=x),
        DespikeParams(
            window_size=7,
            zscore_threshold=6,
            max_iterations=1,
            sulfate_guard_enable=True,
        ),
        raman_shift=x,
    )
    assert result == dict(
        schema_version="1.0.0",
        despiked=expected.tolist(),
        spike_mask=mask.tolist(),
        n_spikes=int(mask.sum()),
        params_used=params,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("bg_type", ["as", "fs"])
@pytest.mark.parametrize(("scale", "factor"), [("auto", 0.5), (0.75, 0.75)])
async def test_background_scale_and_extrapolation(
    client, fake_config, monkeypatch, bg_type, scale, factor
):
    fake_config.preprocessing["background_subtraction"] = {"pulses_per_point": 600}

    def read(config, kind):
        assert kind == bg_type
        return pd.DataFrame({"raman_shift": [900.0, 1100.0], "intensity": [4.0, 8.0]})

    monkeypatch.setattr(processing, "_load_background_standalone", read)
    result = await check_route(
        client,
        fake_config,
        "background",
        {
            "wavenumber": [800.0, 900.0, 1000.0, 1100.0, 1200.0],
            "intensity": [10.0] * 5,
            "scan_ppp": 300,
            "bg_type": bg_type,
            "scale": scale,
        },
    )
    bg = np.array([2.0, 4.0, 6.0, 8.0, 10.0]) * factor
    assert result == dict(
        schema_version="1.0.0",
        bg_type=bg_type,
        scale_used=factor,
        subtracted=(10 - bg).tolist(),
        background_scaled=bg.tolist(),
    )


@pytest.mark.asyncio
async def test_baseline_local_support_and_no_second_subtraction(client, fake_config, monkeypatch):
    row = fit_body("minerals")
    axis = np.asarray(row["wavenumber"])
    params = {"method": "aspls", "lam": 1e6, "max_iter": 10, "wavenumber_range": [700, 1200]}
    result = await check_route(client, fake_config, "baseline", {**row, "params": params})
    assert result["params_used"] == params
    assert result["raw"] == row["intensity"] and result["wavenumber"] == row["wavenumber"]
    corrected = np.array(result["corrected"])
    background = np.array(result["baseline"])
    outside = (axis < 700) | (axis > 1200)
    assert np.any(background[~outside] != 0)
    np.testing.assert_array_equal(background[outside], 0.0)
    np.testing.assert_allclose(corrected + background, row["intensity"], atol=1e-12)

    def unexpected(*args, **kwargs):
        pytest.fail("The fit received an already corrected row")

    monkeypatch.setattr(processing, "_fit_baseline_in_range", unexpected)
    fit = await check_route(client, fake_config, "fit", {**row, "intensity": corrected.tolist()})
    assert fit["provenance"]["params_used"]["baseline"] is None
    assert fit["corrected"] == corrected.tolist() and not any(fit["baseline"])


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", PROFILES)
@pytest.mark.parametrize("selection", ["aicc", "f-test"])
async def test_fit_profile_hash_and_response_fields(client, fake_config, domain, selection):
    body = fit_body(domain, selection)
    before = copy.deepcopy(fake_config.fitting)
    result = await check_route(client, fake_config, "fit", body)
    assert fake_config.fitting == before
    assert set(result) == {
        "schema_version",
        "peaks",
        "n_peaks",
        "r_squared",
        "model_selection_method",
        "residual",
        "baseline",
        "corrected",
        "wavenumber",
        "provenance",
        "hydration_batch_check",
    }
    # The hash uses validated floats, even for integral limits on the wire.
    used = copy.deepcopy(body["params"]["fitting"])
    used["wavenumber_range"] = list(map(float, used["wavenumber_range"]))
    used["fwhm_bounds"] = list(map(float, used["fwhm_bounds"]))
    used["min_snr"] = float(used["min_snr"])
    chosen = "aicc" if domain in ("hydration", "fluorescence") else selection
    assert result["n_peaks"] == len(result["peaks"])
    assert result["wavenumber"] == body["wavenumber"]
    assert result["model_selection_method"] == chosen
    if domain == "fluorescence":
        cfg = fake_config.fluorescence_fitting
    else:
        cfg = copy.deepcopy(before)
        cfg.update(
            r1_fit_range=used["wavenumber_range"],
            max_peaks=used["max_peaks"],
            min_snr=used["min_snr"],
            fit_fwhm_min_initial_cm1=used["fwhm_bounds"][0],
            fwhm_max_cm1=used["fwhm_bounds"][1],
        )
        if domain != "minerals":
            cfg["slit_pref_weight"] = 0.0
        cfg["parsimony"]["model_selection"] = "ftest" if chosen == "f-test" else "aicc"
    assert result["provenance"] == {
        "params_used": {"baseline": None, "fitting": {**used, "model_selection": chosen}},
        "config_hash": config_hash(cfg),
        "calibration_version": None,
        "intensity_unit": None,
        "wavenumber_unit": "nm" if domain == "fluorescence" else "cm-1",
    }
    if domain == "hydration":
        np.testing.assert_allclose(
            np.add(result["corrected"], result["baseline"]), body["intensity"], atol=1e-12
        )
    else:
        assert not any(result["baseline"]) and result["corrected"] == body["intensity"]


@pytest.mark.asyncio
async def test_hydration_reads_original_signal_and_keeps_line_separate(client, fake_config):
    from sherloc_pipeline.config import load_config

    config = load_config()
    fake_config.fitting = copy.deepcopy(config.fitting)
    fake_config.preprocessing = copy.deepcopy(config.preprocessing)
    raw = _spectra()["1"]
    corrected = raw - np.polyval(np.polyfit(X, raw, 1), X)
    body = {**fit_body("hydration"), "wavenumber": X.tolist(), "intensity": corrected.tolist()}
    before = await check_route(client, fake_config, "fit", body)
    flagged = await check_route(
        client, fake_config, "fit", {**body, "unbaselined_intensity": raw.tolist()}
    )
    assert before["hydration_batch_check"]["rising_baseline"]["status"] != "flagged"
    assert flagged["hydration_batch_check"]["rising_baseline"]["status"] == "flagged"
    for name in ("residual", "baseline", "corrected", "peaks"):
        assert before[name] == flagged[name]
    np.testing.assert_allclose(
        np.add(flagged["corrected"], flagged["baseline"]), corrected, atol=1e-12
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("warnings", "height"),
    [
        (["fit_failed"], 0.0),
        (["no_peaks_detected"], 0.0),
        (["negative_spike_channels_masked:1"], 3.0),
    ],
)
async def test_empty_peak_list_does_not_determine_the_returned_model(
    client, fake_config, monkeypatch, warnings, height
):
    def fit(x, y, cfg):
        model = np.zeros_like(x)
        model[50] = height
        return SimpleNamespace(peaks=[], r2=0.7, warnings=warnings), model

    monkeypatch.setattr(processing, "fit_spectrum", fit)
    result = await check_route(client, fake_config, "fit", fit_body("minerals"))
    assert result["peaks"] == []
    model = np.subtract(result["corrected"], result["residual"])
    assert model[50] == pytest.approx(height)
    assert np.count_nonzero(model) == (1 if height else 0)


@pytest.mark.asyncio
async def test_map_and_storage_filters_do_not_replace_the_interactive_result(
    client, fake_config, monkeypatch
):
    peak = PeakFit(1000.123456, 40, 23, 10, 20, 1.8, False, False, True)

    def fit(x, y, cfg, **kwargs):
        return SimpleNamespace(peaks=[peak], r2=0.8, warnings=[]), np.zeros_like(x)

    monkeypatch.setattr(processing, "fit_spectrum", fit)
    monkeypatch.setattr(map_fitting, "fit_spectrum", fit)
    body = fit_body("minerals")
    result = await check_route(client, fake_config, "fit", body)
    assert result["peaks"][0]["center_cm1"] == peak.m_cm1
    mapped = map_fitting._fit_raman_domain(
        np.array(body["wavenumber"]),
        np.array(body["intensity"]),
        {"fitting": fake_config.fitting},
        "minerals",
        preprocessed=True,
    )
    assert mapped.status == "below_threshold" and not mapped.peaks
    gate = _PersistGate(
        domain="minerals",
        assigner=lambda _: "synthetic",
        min_snr=2.0,
        fwhm_min=25.0,
        r2_floor=0.0,
        organics_fwhm_mins={},
        hydration_center_range=None,
    )
    assert gate.reviewable(pd.DataFrame(result["peaks"])).empty


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("centers", "batch"), [([328.0], "group1b"), ([328.5], "group2"), ([304.0, 328.5], "group1b")]
)
async def test_fluorescence_assignment_and_saturation_are_interactive(
    client, fake_config, monkeypatch, centers, batch
):
    peaks = [fluor_fitting.FluorPeakFit(center, 10.0, 12.0, 35.0, 15.0) for center in centers]
    thresholds = []

    def fit(*args, **kwargs):
        thresholds.append(kwargs["saturation_threshold"])
        return SimpleNamespace(peaks=peaks, r2=0.95, fit_skipped=False, warnings=[])

    monkeypatch.setattr(processing, "fit_fluorescence_spectrum", fit)
    monkeypatch.setattr(fluor_fitting, "fit_fluorescence_spectrum", fit)
    fake_config.fluorescence_fitting = {"saturation_threshold": 50000}
    result = await check_route(client, fake_config, "fit", fit_body("fluorescence"))
    groups = [p["mineral_assignment"] for p in result["peaks"]]
    assert groups[-1] == "group1b"
    assert classify_fluor_peaks(groups.copy(), peaks)[-1] == batch
    map_fitting._fit_fluorescence_domain(
        None,
        "synthetic",
        {"fluorescence_fitting": fake_config.fluorescence_fitting},
        preloaded_parts={reg: np.ones(2148) for reg in ("R1", "R2", "R3")},
        wavelength=np.linspace(247, 357, 2148),
        saturation_scale=1.5,
    )
    assert thresholds == [50000, 50000, 75000]
