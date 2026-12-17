"""Baseline, fitting, despike, and background route tests."""

from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import pytest_asyncio
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient

from sherloc_pipeline.web.routes.processing import process_baseline
from sherloc_pipeline.web.schemas import BaselineRequest


@pytest_asyncio.fixture
async def synthetic_fit_client():
    from sherloc_pipeline.web.routes import processing

    app = FastAPI()
    app.state.config = SimpleNamespace(fitting={}, fluorescence_fitting={})
    app.include_router(processing.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://synthetic") as client:
        yield client, app.state.config


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [None, {}, {"baseline": {"lam": 73, "max_iter": 4}}])
async def test_fit_provenance_resolves_default_fitting(synthetic_fit_client, monkeypatch, params):
    from sherloc_pipeline.web.routes import processing
    from sherloc_pipeline.web.schemas import BaselineParamsSchema, FitParamsSchema

    client, _ = synthetic_fit_client
    fitted = {}

    def fit(x, y, config):
        fitted["config"] = config
        fitted["intensity"] = y.copy()
        return SimpleNamespace(peaks=[], r2=0.6), np.zeros(len(x))

    def baseline(x, y, params, roi):
        fitted["baseline"] = params
        return y - 1, np.ones_like(y)

    monkeypatch.setattr(processing, "fit_spectrum", fit)
    monkeypatch.setattr(processing, "_fit_baseline_in_range", baseline)
    monkeypatch.setattr(processing, "load_mineral_rules", lambda **kwargs: [])
    body = {"wavenumber": [11, 22, 33, 44], "intensity": [3, 5, 5, 3]}
    if params is not None:
        body["params"] = params
    response = await client.post("/api/process/fit", json=body)
    assert response.status_code == 200, response.text
    used = response.json()["provenance"]["params_used"]
    assert used["fitting"] == FitParamsSchema().model_dump()
    assert fitted["config"]["max_peaks"] == used["fitting"]["max_peaks"]
    if params and params.get("baseline"):
        assert used["baseline"] == BaselineParamsSchema(**params["baseline"]).model_dump()
        assert fitted["baseline"].lam == used["baseline"]["lam"]
        assert fitted["baseline"].iters == used["baseline"]["max_iter"]
        np.testing.assert_array_equal(fitted["intensity"], [2, 4, 4, 2])
    else:
        assert used["baseline"] is None
        assert "baseline" not in fitted
        np.testing.assert_array_equal(fitted["intensity"], body["intensity"])


@pytest.mark.asyncio
@pytest.mark.parametrize("selection,expected", [("aicc", "aicc"), ("f-test", "ftest")])
async def test_fit_keeps_configured_parsimony_settings(synthetic_fit_client, monkeypatch, selection, expected):
    """The route overrides only the selection method: AICc settings such as
    reject_merged_candidates and aicc_improve_threshold reach the fitter."""
    from sherloc_pipeline.web.routes import processing

    client, config = synthetic_fit_client
    config.fitting = {"parsimony": {"model_selection": "aicc", "aicc_improve_threshold": 1.5,
                                    "aicc_max_peaks": 4, "reject_merged_candidates": True}}
    fitted = {}

    def fit(x, y, cfg):
        fitted["parsimony"] = cfg["parsimony"]
        return SimpleNamespace(peaks=[], r2=0.6), np.zeros(len(x))

    monkeypatch.setattr(processing, "fit_spectrum", fit)
    monkeypatch.setattr(processing, "load_mineral_rules", lambda **kwargs: [])
    response = await client.post("/api/process/fit", json={
        "wavenumber": [11, 22, 33, 44], "intensity": [3, 5, 5, 3],
        "params": {"fitting": {"model_selection": selection}},
    })
    assert response.status_code == 200, response.text
    assert fitted["parsimony"]["model_selection"] == expected
    assert fitted["parsimony"]["reject_merged_candidates"] is True
    assert fitted["parsimony"]["aicc_improve_threshold"] == 1.5
    assert fitted["parsimony"]["aicc_max_peaks"] == 4
    assert config.fitting["parsimony"]["model_selection"] == "aicc"  # app config not mutated


@pytest.mark.asyncio
@pytest.mark.parametrize("domain,expected", [("hydration", 0.0), ("organics", 0.0), ("minerals", 0.2)])
async def test_point_fit_slit_preference_by_domain(synthetic_fit_client, monkeypatch, domain, expected):
    """The hydration and organics point fits carry slit weight 0; minerals keeps the configured weight."""
    from sherloc_pipeline.web.routes import processing

    client, config = synthetic_fit_client
    config.fitting = {"slit_pref_weight": 0.2}
    fitted = {}

    def fit(x, y, cfg):
        fitted["slit_pref_weight"] = cfg["slit_pref_weight"]
        return SimpleNamespace(peaks=[], r2=0.6), np.zeros(len(x))

    def hydration_fit(x, y, cfg, roi):
        result, band = fit(x, y, cfg)
        return result, band, np.zeros_like(x)

    monkeypatch.setattr(processing, "fit_hydration_spectrum", hydration_fit)
    monkeypatch.setattr(processing, "fit_spectrum", fit)
    monkeypatch.setattr(processing, "load_mineral_rules", lambda **kwargs: [])
    response = await client.post("/api/process/fit", json={
        "wavenumber": [11, 22, 33, 44], "intensity": [3, 5, 5, 3],
        "params": {"fitting": {"domain": domain}},
    })
    assert response.status_code == 200, response.text
    assert fitted["slit_pref_weight"] == expected
    assert config.fitting["slit_pref_weight"] == 0.2  # app config not mutated


@pytest.mark.asyncio
async def test_hydration_fit_response_peak_fields(synthetic_fit_client):
    client, _ = synthetic_fit_client
    x = np.linspace(2800.0, 3900.0, 256)
    y = 40 * np.exp(-0.5 * ((x - 3300) / 75) ** 2)
    response = await client.post("/api/process/fit", json={
        "wavenumber": x.tolist(), "intensity": y.tolist(),
        "params": {"fitting": {"domain": "hydration", "wavenumber_range": [2800, 3900],
                               "fwhm_bounds": [50, 300], "max_peaks": 1}},
    })
    assert response.status_code == 200, response.text
    peak, = response.json()["peaks"]
    assert set(peak) == {
        "center_cm1", "center_uncertainty", "amplitude", "amplitude_uncertainty",
        "fwhm_cm1", "fwhm_uncertainty", "area", "snr", "fit_quality",
        "mineral_assignment", "assignment_confidence", "fit_modality",
        "sharpness_ratio", "pass_sharpness", "quality",
    }


@pytest.mark.asyncio
async def test_hydration_point_fit_does_not_depend_on_spectrum_scale(synthetic_fit_client):
    """Through the real fitter: a spectrum and the same spectrum times 50 return the same
    centers and FWHM (within 0.01 cm-1) and amplitudes times 50 (within 1e-4 relative)."""
    client, config = synthetic_fit_client
    config.fitting = {"slit_pref_weight": 0.2}
    x = np.linspace(1800.0, 4000.0, 600)
    band = lambda c, a, f: a * np.exp(-4.0 * np.log(2.0) * (x - c) ** 2 / f ** 2)
    y = band(3300.0, 40.0, 220.0) + band(3550.0, 25.0, 110.0) + np.random.default_rng(7).normal(0.0, 1.0, x.shape)

    async def fit(scale):
        response = await client.post("/api/process/fit", json={
            "wavenumber": x.tolist(), "intensity": (scale * y).tolist(),
            "params": {"fitting": {"domain": "hydration", "wavenumber_range": [2800.0, 3900.0],
                                   "fwhm_bounds": [50.0, 300.0], "max_peaks": 2, "min_snr": 3.0,
                                   "model_selection": "f-test"}, "baseline": None},
        })
        assert response.status_code == 200, response.text
        return sorted(response.json()["peaks"], key=lambda p: p["center_cm1"])

    base, scaled = await fit(1.0), await fit(50.0)
    assert len(base) == 2, "precondition: both bands are fitted"
    assert len(scaled) == len(base)
    for b, s in zip(base, scaled):
        assert s["center_cm1"] == pytest.approx(b["center_cm1"], abs=0.01)
        assert s["fwhm_cm1"] == pytest.approx(b["fwhm_cm1"], abs=0.01)
        assert s["amplitude"] == pytest.approx(50.0 * b["amplitude"], rel=1e-4)


@pytest.mark.asyncio
async def test_organics_point_fit_does_not_depend_on_spectrum_scale(synthetic_fit_client):
    """Through the real fitter: an organics spectrum and the same spectrum times 50 return the
    same centers and FWHM (within 0.01 cm-1) and amplitudes times 50 (within 1e-4 relative)."""
    client, config = synthetic_fit_client
    config.fitting = {"slit_pref_weight": 0.2}
    x = np.linspace(1000.0, 2000.0, 500)
    band = lambda c, a, f: a * np.exp(-4.0 * np.log(2.0) * (x - c) ** 2 / f ** 2)
    y = band(1360.0, 30.0, 90.0) + band(1600.0, 45.0, 60.0) + np.random.default_rng(11).normal(0.0, 1.0, x.shape)

    async def fit(scale):
        response = await client.post("/api/process/fit", json={
            "wavenumber": x.tolist(), "intensity": (scale * y).tolist(),
            "params": {"fitting": {"domain": "organics", "wavenumber_range": [1200.0, 1800.0],
                                   "fwhm_bounds": [20.0, 200.0], "max_peaks": 2, "min_snr": 3.0,
                                   "model_selection": "f-test"}, "baseline": None},
        })
        assert response.status_code == 200, response.text
        return sorted(response.json()["peaks"], key=lambda p: p["center_cm1"])

    base, scaled = await fit(1.0), await fit(50.0)
    assert len(base) == 2, "precondition: both bands are fitted"
    assert len(scaled) == len(base)
    for b, s in zip(base, scaled):
        assert s["center_cm1"] == pytest.approx(b["center_cm1"], abs=0.01)
        assert s["fwhm_cm1"] == pytest.approx(b["fwhm_cm1"], abs=0.01)
        assert s["amplitude"] == pytest.approx(50.0 * b["amplitude"], rel=1e-4)


@pytest.mark.asyncio
async def test_fluorescence_provenance_omits_skipped_baseline(synthetic_fit_client, monkeypatch):
    from sherloc_pipeline.web.routes import processing

    client, _ = synthetic_fit_client
    monkeypatch.setattr(processing, "fit_fluorescence_spectrum", lambda *args, **kwargs:
                        SimpleNamespace(peaks=[], r2=0.6))
    response = await client.post("/api/process/fit", json={
        "wavenumber": [11, 22, 33, 44], "intensity": [3, 5, 5, 3],
        "params": {"baseline": {"lam": 73}, "fitting": {
            "domain": "fluorescence", "wavenumber_range": [11, 44],
            "fwhm_bounds": [2, 7], "model_selection": "f-test",
        }},
    })
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["provenance"]["params_used"]["baseline"] is None
    assert data["provenance"]["params_used"]["fitting"]["model_selection"] == data["model_selection_method"] == "aicc"
    assert data["corrected"] == [3, 5, 5, 3]
    assert data["baseline"] == [0, 0, 0, 0]


@pytest.mark.asyncio
@pytest.mark.parametrize("changed_branch", ["fitting", "fluorescence_fitting"])
async def test_fluorescence_config_hash_tracks_used_branch(synthetic_fit_client, monkeypatch, changed_branch):
    from sherloc_pipeline.web.routes import processing

    client, config = synthetic_fit_client
    calls = []

    def fit(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(peaks=[], r2=0.6)

    monkeypatch.setattr(processing, "fit_fluorescence_spectrum", fit)
    body = {"wavenumber": [11, 22, 33, 44], "intensity": [3, 5, 5, 3],
            "params": {"fitting": {"domain": "fluorescence", "wavenumber_range": [11, 44],
                                   "fwhm_bounds": [2, 7]}}}
    before = await client.post("/api/process/fit", json=body)
    getattr(config, changed_branch)["min_peak_separation"] = 9
    after = await client.post("/api/process/fit", json=body)
    assert before.status_code == after.status_code == 200
    changed = changed_branch == "fluorescence_fitting"
    assert (before.json()["provenance"]["config_hash"] != after.json()["provenance"]["config_hash"]) is changed
    assert (calls[0] != calls[1]) is changed


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["minerals", "organics", "hydration", "fluorescence"])
async def test_fit_provenance_does_not_invent_calibration_or_intensity_units(client, monkeypatch, domain):
    from sherloc_pipeline.web.routes import processing

    monkeypatch.setattr(processing, "fit_spectrum", lambda *args: (
        SimpleNamespace(peaks=[], r2=0.7), np.zeros(5),
    ))
    monkeypatch.setattr(processing, "fit_fluorescence_spectrum", lambda *args, **kwargs:
                        SimpleNamespace(peaks=[], r2=0.7))
    monkeypatch.setattr(processing, "load_mineral_rules", lambda **kwargs: [])
    response = await client.post("/api/process/fit", json={
        "wavenumber": [10, 20, 30, 40, 50], "intensity": [2, 4, 7, 4, 2],
        "params": {"fitting": {"domain": domain, "wavenumber_range": [10, 50],
                               "fwhm_bounds": [1, 4], "max_peaks": 1}},
    })
    assert response.status_code == 200, response.text
    provenance = response.json()["provenance"]
    assert provenance["calibration_version"] is None
    assert provenance["intensity_unit"] is None
    assert provenance["wavenumber_unit"] == ("nm" if domain == "fluorescence" else "cm-1")
    assert provenance["params_used"]["fitting"]["domain"] == domain
    assert provenance["config_hash"].startswith("sha256:")


def _make_test_spectrum():
    """Create a simple test spectrum with a peak."""
    wn = np.linspace(700, 1200, 100).tolist()
    # Gaussian peak at 1000 cm-1 on a sloping baseline
    x = np.array(wn)
    intensity = (
        500.0
        + 0.5 * (x - 700)
        + 200 * np.exp(-((x - 1000) ** 2) / (2 * 20**2))
        + np.random.RandomState(42).normal(0, 5, len(x))
    ).tolist()
    return wn, intensity


def _make_spiked_spectrum():
    """Create a test spectrum with artificial spikes for despike testing.

    Spike positions are chosen to avoid protected spectral regions
    (laser window ~600-700 cm-1, sulfate guard ~990-1050 cm-1).
    """
    rng = np.random.RandomState(42)
    wn = np.linspace(700, 1200, 200)
    # Smooth signal with a gentle peak away from spike locations
    intensity = 500.0 + 50.0 * np.exp(-((wn - 1000) ** 2) / (2 * 30**2))
    intensity += rng.normal(0, 3, len(wn))
    # Insert obvious spikes at positions that map to safe wavenumber regions:
    # idx 20 -> ~750 cm-1 (above laser window, below sulfate)
    # idx 170 -> ~1126 cm-1 (above sulfate guard)
    spike_indices = [20, 170]
    for idx in spike_indices:
        intensity[idx] += 2000.0  # massive spike
    return wn.tolist(), intensity.tolist(), spike_indices


@pytest.mark.asyncio
async def test_baseline(client):
    wn, intensity = _make_test_spectrum()
    resp = await client.post(
        "/api/process/baseline",
        json={"wavenumber": wn, "intensity": intensity},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["schema_version"] == "1.0.0"
    assert len(data["raw"]) == len(wn)
    assert len(data["baseline"]) == len(wn)
    assert len(data["corrected"]) == len(wn)
    assert data["params_used"]["method"] == "aspls"
    assert data["params_used"]["lam"] == 1_000_000.0


@pytest.mark.asyncio
async def test_baseline_custom_params(client):
    wn, intensity = _make_test_spectrum()
    resp = await client.post(
        "/api/process/baseline",
        json={
            "wavenumber": wn,
            "intensity": intensity,
            "params": {"method": "aspls", "lam": 5e5, "max_iter": 5},
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["params_used"]["lam"] == 5e5
    assert data["params_used"]["max_iter"] == 5


def test_baseline_range_only_fits_and_subtracts_inside_roi():
    wn = [700.0, 800.0, 900.0, 1000.0, 1100.0]
    intensity = [10.0, 20.0, 30.0, 40.0, 50.0]
    corrected_roi = pd.Series([1.0, 2.0, 3.0], index=wn[1:4])
    baseline_roi = pd.Series([19.0, 28.0, 37.0], index=wn[1:4])

    with patch(
        "sherloc_pipeline.web.routes.processing.fit_baseline",
        return_value=(corrected_roi, baseline_roi),
    ) as fit_mock:
        data = process_baseline(
            request=None,
            body=BaselineRequest.model_validate(
                {
                    "wavenumber": wn,
                    "intensity": intensity,
                    "params": {"wavenumber_range": [750.0, 1050.0]},
                }
            ),
        )

    fitted = fit_mock.call_args.args[0]
    assert fitted.index.tolist() == wn[1:4]
    assert fitted.tolist() == intensity[1:4]
    assert data.corrected == [10.0, 1.0, 2.0, 3.0, 50.0]
    assert data.baseline == [0.0, 19.0, 28.0, 37.0, 0.0]
    assert data.params_used.wavenumber_range == [750.0, 1050.0]


def test_baseline_default_still_fits_the_full_spectrum():
    wn = [700.0, 800.0, 900.0]
    intensity = [10.0, 20.0, 30.0]
    corrected = pd.Series([1.0, 2.0, 3.0], index=wn)
    baseline = pd.Series([9.0, 18.0, 27.0], index=wn)

    with patch(
        "sherloc_pipeline.web.routes.processing.fit_baseline",
        return_value=(corrected, baseline),
    ) as fit_mock:
        data = process_baseline(
            request=None,
            body=BaselineRequest(wavenumber=wn, intensity=intensity),
        )

    fitted = fit_mock.call_args.args[0]
    assert fitted.index.tolist() == wn
    assert data.corrected == corrected.tolist()
    assert data.baseline == baseline.tolist()
    assert data.params_used.wavenumber_range is None


def test_baseline_range_must_include_three_channels():
    body = BaselineRequest.model_validate(
        {
            "wavenumber": [700.0, 800.0, 900.0],
            "intensity": [10.0, 20.0, 30.0],
            "params": {"wavenumber_range": [750.0, 950.0]},
        }
    )
    with pytest.raises(HTTPException, match="at least 3 spectrum points") as exc_info:
        process_baseline(request=None, body=body)
    assert exc_info.value.status_code == 400


def test_baseline_requires_three_total_channels():
    body = BaselineRequest(
        wavenumber=[700.0, 800.0], intensity=[10.0, 20.0]
    )
    with pytest.raises(HTTPException, match="Need at least 3 data points") as exc_info:
        process_baseline(request=None, body=body)
    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_baseline_length_mismatch(client):
    resp = await client.post(
        "/api/process/baseline",
        json={"wavenumber": [1, 2, 3], "intensity": [1, 2]},
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_baseline_not_monotonic(client):
    resp = await client.post(
        "/api/process/baseline",
        json={"wavenumber": [3, 2, 1], "intensity": [1, 2, 3]},
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_baseline_unsupported_method(client):
    resp = await client.post(
        "/api/process/baseline",
        json={
            "wavenumber": [1, 2, 3],
            "intensity": [1, 2, 3],
            "params": {"method": "unknown"},
        },
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_fit(client):
    wn, intensity = _make_test_spectrum()
    resp = await client.post(
        "/api/process/fit",
        json={"wavenumber": wn, "intensity": intensity},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["schema_version"] == "1.0.0"
    assert "peaks" in data
    assert data["n_peaks"] == len(data["peaks"])
    assert len(data["residual"]) == len(wn)
    assert len(data["baseline"]) == len(wn)
    assert len(data["corrected"]) == len(wn)
    assert data["provenance"]["calibration_version"] is None
    assert data["provenance"]["intensity_unit"] is None
    assert data["model_selection_method"] == "aicc"


@pytest.mark.asyncio
async def test_fit_length_mismatch(client):
    resp = await client.post(
        "/api/process/fit",
        json={"wavenumber": [1, 2, 3], "intensity": [1, 2]},
    )
    assert resp.status_code == 400


def _make_fluor_doublet_spectrum():
    """Synthetic Ce3+ doublet on a nm-axis (Berry Hollow signature).

    Two Gaussians: 1a ~304 nm, 1b ~325 nm.
    """
    rng = np.random.RandomState(42)
    nm = np.linspace(276.0, 355.0, 400)
    intensity = (
        100.0
        + 800.0 * np.exp(-((nm - 304.0) ** 2) / (2 * 6.0**2))
        + 600.0 * np.exp(-((nm - 325.0) ** 2) / (2 * 6.5**2))
        + rng.normal(0, 8, len(nm))
    )
    return nm.tolist(), intensity.tolist()


@pytest.mark.asyncio
async def test_fluorescence_fit_ignores_legacy_strategy(synthetic_fit_client, tmp_path):
    """Older config files and request bodies produce the same agnostic doublet fit."""
    from pathlib import Path

    import yaml

    from sherloc_pipeline import config as config_module

    client, server = synthetic_fit_client
    nm, intensity = _make_fluor_doublet_spectrum()
    fitting = {"domain": "fluorescence", "wavenumber_range": [276, 355],
               "fwhm_bounds": [10, 40], "max_peaks": 2, "min_snr": 3}
    body = {"wavenumber": nm, "intensity": intensity, "params": {"fitting": fitting}}

    config = yaml.safe_load(Path(config_module.__file__).with_name("config.yaml").read_text())
    fluor = config["fluorescence_fitting"]
    # The synthetic spectrum starts at 276 nm, beyond the default noise window.
    fluor["noise_window"] = [276, 279]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    server.fluorescence_fitting = config_module.load_config(path).fluorescence_fitting
    response = await client.post("/api/process/fit", json=body)
    assert response.status_code == 200, response.text
    expected = response.json()
    assert expected["n_peaks"] == 2

    for value in ("agnostic", "hypothesis"):
        fluor["strategy"] = value
        path.write_text(yaml.safe_dump(config))
        server.fluorescence_fitting = config_module.load_config(path).fluorescence_fitting
        response = await client.post("/api/process/fit", json=body)
        assert response.status_code == 200, response.text
        actual = response.json()
        assert actual["peaks"] == expected["peaks"]
        assert actual["residual"] == expected["residual"]

        fitting["strategy"] = value
        response = await client.post("/api/process/fit", json=body)
        assert response.status_code == 200, response.text
        assert response.json() == actual
        del fitting["strategy"]


@pytest.mark.asyncio
async def test_fit_routes_fluorescence_to_fluor_fitter(client):
    """Regression: domain="fluorescence" must hit fit_fluorescence_spectrum,
    not the Raman fit_spectrum. Bug history: a previous router change sent
    fluorescence fits through the cm-1-space Raman fitter and produced
    single-peak fits across the Berry Hollow Ce3+ doublet.
    """
    nm, intensity = _make_fluor_doublet_spectrum()

    with (
        patch(
            "sherloc_pipeline.web.routes.processing.fit_fluorescence_spectrum",
            wraps=__import__(
                "sherloc_pipeline.core.fluor_fitting", fromlist=["fit_fluorescence_spectrum"]
            ).fit_fluorescence_spectrum,
        ) as fluor_spy,
        patch(
            "sherloc_pipeline.web.routes.processing.fit_spectrum",
            side_effect=AssertionError(
                "fit_spectrum (Raman) must not be invoked for domain=fluorescence"
            ),
        ) as raman_spy,
    ):
        resp = await client.post(
            "/api/process/fit",
            json={
                "wavenumber": nm,
                "intensity": intensity,
                "params": {
                    "fitting": {
                        "domain": "fluorescence",
                        "wavenumber_range": [276.0, 355.0],
                        "fwhm_bounds": [10.0, 40.0],
                        "max_peaks": 4,
                        "min_snr": 5.0,
                        "model_selection": "aicc",
                    },
                },
            },
        )

    assert resp.status_code == 200, resp.text
    assert fluor_spy.call_count == 1, "fit_fluorescence_spectrum was not called"
    assert raman_spy.call_count == 0, "Raman fit_spectrum was incorrectly called"

    data = resp.json()
    assert data["model_selection_method"] == "aicc"
    # All returned peaks must be tagged as fluorescence
    for peak in data["peaks"]:
        assert peak["fit_modality"] == "fluorescence"


# ---------------------------------------------------------------------------
# Workbench fit quality
# ---------------------------------------------------------------------------


def _flat_baseline_spectrum(value: float = 1000.0, length: int = 200):
    """Featureless spectrum — Raman fitter is highly likely to produce a
    poor fit (negative or near-zero R²) when handed something with no real
    peak structure. Used as a tractable stand-in for the
    minerals_pass_negative_r2.png scenario.
    """
    wn = np.linspace(700, 1200, length).tolist()
    rng = np.random.RandomState(0)
    intensity = (np.full(length, value) + rng.normal(0, 5, length)).tolist()
    return wn, intensity


@pytest.mark.asyncio
async def test_fit_populates_quality_field(client):
    """Every peak in /api/process/fit responses carries a quality string."""
    wn, intensity = _make_test_spectrum()
    resp = await client.post(
        "/api/process/fit",
        json={"wavenumber": wn, "intensity": intensity},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["peaks"], "test spectrum should yield at least one peak"
    for peak in data["peaks"]:
        assert peak["quality"] in {"pass", "review", "fail"}, peak


@pytest.mark.asyncio
@pytest.mark.parametrize("target_type", ["cal_target", "engineering"])
async def test_fit_good_organic_band_passes_for_any_scan(synthetic_fit_client, target_type):
    client, _ = synthetic_fit_client
    x = np.linspace(1000, 1750, 301)
    y = 100 * np.exp(-4 * np.log(2) * ((x - 1350) / 150) ** 2)
    response = await client.post("/api/process/fit", json={
        "wavenumber": x.tolist(), "intensity": y.tolist(), "target_type": target_type,
        "params": {"fitting": {
            "domain": "organics", "wavenumber_range": [1000, 1750],
            "fwhm_bounds": [40, 200], "max_peaks": 1,
        }},
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["r_squared"] >= 0.8
    peak, = result["peaks"]
    assert peak["mineral_assignment"] == "D_band"
    assert peak["fwhm_cm1"] == pytest.approx(150, abs=0.01)
    assert peak["quality"] == "pass"


@pytest.mark.asyncio
@pytest.mark.parametrize(("upper", "expected"), [(55, "review"), (65, "pass")])
async def test_fit_quality_uses_requested_width_bounds(synthetic_fit_client, monkeypatch, upper, expected):
    from sherloc_pipeline.web.routes import processing

    client, _ = synthetic_fit_client
    peak = SimpleNamespace(m_cm1=1350, fwhm=60, a=20, area=500, snr=8)

    def fit(x, y, cfg):
        assert (cfg["fit_fwhm_min_initial_cm1"], cfg["fwhm_max_cm1"]) == (35, upper)
        return SimpleNamespace(peaks=[peak], r2=0.95), np.zeros_like(x)

    monkeypatch.setattr(processing, "fit_spectrum", fit)
    response = await client.post("/api/process/fit", json={
        "wavenumber": [1300, 1350, 1400], "intensity": [2, 20, 2],
        "params": {"fitting": {"domain": "organics", "fwhm_bounds": [35, upper]}},
    })
    assert response.status_code == 200, response.text
    assert response.json()["peaks"][0]["quality"] == expected


@pytest.mark.asyncio
async def test_fit_negative_r_squared_yields_fail(client):
    """Reproducer scenario B (minerals_pass_negative_r2.png): when the
    fitter produces a poor fit (R² < 0), the route must surface "fail" — the
    legacy code surfaced "pass" via pass_sharpness only.

    Deterministically pinned by mocking the Raman fitter so the test stays
    green even if a future fitter change happens to dampen the anti-
    correlated convergence that produced the operator's screenshot. We
    don't want a CI silence-on-skip path on the launch-blocker regression.
    """
    from sherloc_pipeline.models.fitting import FitResult, PeakFit

    wn, intensity = _make_test_spectrum()
    forced_peak = PeakFit(
        m_cm1=745.1,
        a=518.3,
        fwhm=18.6,  # in minerals bounds, so FWHM gate doesn't mask the R² gate
        sigma=18.6 / 2.355,
        area=518.3 * 18.6 * 1.0645,
        snr=15.7,
        pass_snr=True,
        pass_fwhm=True,
        pass_r2=False,
        sharpness_ratio=1.0,
        pass_sharpness=True,
    )
    fake_result = FitResult(peaks=[forced_peak], r2=-4.487, rss=0.0, dof=1, warnings=[])
    fake_model = np.zeros_like(np.array(wn, dtype=float))

    with patch(
        "sherloc_pipeline.web.routes.processing.fit_spectrum",
        return_value=(fake_result, fake_model),
    ):
        resp = await client.post(
            "/api/process/fit",
            json={
                "wavenumber": wn,
                "intensity": intensity,
                "target_type": "mars_target",
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["r_squared"] == pytest.approx(-4.487)
    assert data["peaks"], "mocked fitter returned one peak; route should surface it"
    for peak in data["peaks"]:
        assert peak["quality"] == "fail", (
            f"R²={data['r_squared']} must yield 'fail', got {peak['quality']}"
        )


# ---------------------------------------------------------------------------
# Despike endpoint tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_despike_basic(client):
    """Despike removes obvious spikes and returns correct structure."""
    wn, intensity, spike_indices = _make_spiked_spectrum()
    resp = await client.post(
        "/api/process/despike",
        json={"wavenumber": wn, "intensity": intensity},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["schema_version"] == "1.0.0"
    assert len(data["despiked"]) == len(wn)
    assert len(data["spike_mask"]) == len(wn)
    assert data["n_spikes"] >= 1  # at least some spikes detected
    # The spike locations should be flagged
    for idx in spike_indices:
        assert data["spike_mask"][idx] is True, f"Spike at index {idx} not detected"
    # Despiked values at spike locations should be lower than original
    for idx in spike_indices:
        assert data["despiked"][idx] < intensity[idx]


@pytest.mark.asyncio
async def test_despike_custom_params(client):
    """Despike accepts and reflects custom parameters."""
    wn, intensity, _ = _make_spiked_spectrum()
    resp = await client.post(
        "/api/process/despike",
        json={
            "wavenumber": wn,
            "intensity": intensity,
            "params": {
                "window_size": 9,
                "zscore_threshold": 4.0,
                "max_iterations": 2,
                "sulfate_guard": False,
            },
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["params_used"]["window_size"] == 9
    assert data["params_used"]["zscore_threshold"] == 4.0
    assert data["params_used"]["max_iterations"] == 2
    assert data["params_used"]["sulfate_guard"] is False


@pytest.mark.asyncio
async def test_despike_matches_direct_call(client):
    """Endpoint output matches direct call to despike_r1_spectrum."""
    from sherloc_pipeline.core.preprocessing import DespikeParams, despike_r1_spectrum

    wn, intensity, _ = _make_spiked_spectrum()

    # Direct call
    x = np.array(wn, dtype=np.float64)
    y = np.array(intensity, dtype=np.float64)
    series = pd.Series(y, index=x)
    params = DespikeParams(window_size=7, zscore_threshold=6.0, max_iterations=1)
    direct_despiked, direct_mask = despike_r1_spectrum(series, params, raman_shift=x)

    # API call
    resp = await client.post(
        "/api/process/despike",
        json={"wavenumber": wn, "intensity": intensity},
    )
    assert resp.status_code == 200
    data = resp.json()

    np.testing.assert_allclose(
        data["despiked"], direct_despiked.values.tolist(), rtol=1e-10
    )
    assert data["spike_mask"] == direct_mask.values.astype(bool).tolist()


@pytest.mark.asyncio
async def test_despike_length_mismatch(client):
    resp = await client.post(
        "/api/process/despike",
        json={"wavenumber": [1, 2, 3], "intensity": [1, 2]},
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_despike_too_few_points(client):
    resp = await client.post(
        "/api/process/despike",
        json={"wavenumber": [1], "intensity": [1]},
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_despike_even_window_rejected(client):
    """Even window_size should be rejected by schema validation."""
    wn, intensity, _ = _make_spiked_spectrum()
    resp = await client.post(
        "/api/process/despike",
        json={
            "wavenumber": wn,
            "intensity": intensity,
            "params": {"window_size": 8},
        },
    )
    assert resp.status_code == 422  # Pydantic validation error


# ---------------------------------------------------------------------------
# Background subtraction endpoint tests
# ---------------------------------------------------------------------------


def _make_fake_background_df():
    """Create a fake background DataFrame for mocking."""
    wn = np.linspace(600, 1300, 500)
    intensity = 100.0 + 0.05 * (wn - 600)  # gentle slope
    return pd.DataFrame({"raman_shift": wn, "intensity": intensity})


@pytest.mark.asyncio
async def test_background_as(client):
    """Background subtraction with 'as' type returns correct structure."""
    wn = np.linspace(700, 1200, 100).tolist()
    intensity = (np.full(100, 500.0) + np.random.RandomState(42).normal(0, 5, 100)).tolist()

    fake_bg = _make_fake_background_df()
    with patch(
        "sherloc_pipeline.web.routes.processing._load_background_standalone",
        return_value=fake_bg,
    ):
        resp = await client.post(
            "/api/process/background",
            json={
                "wavenumber": wn,
                "intensity": intensity,
                "bg_type": "as",
                "scale": 1.0,
                "scan_ppp": 900,
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["schema_version"] == "1.0.0"
    assert len(data["subtracted"]) == len(wn)
    assert len(data["background_scaled"]) == len(wn)
    assert data["scale_used"] == 1.0
    assert data["bg_type"] == "as"


@pytest.mark.asyncio
async def test_background_fs(client):
    """Background subtraction with 'fs' type works."""
    wn = np.linspace(700, 1200, 100).tolist()
    intensity = np.full(100, 500.0).tolist()

    fake_bg = _make_fake_background_df()
    with patch(
        "sherloc_pipeline.web.routes.processing._load_background_standalone",
        return_value=fake_bg,
    ):
        resp = await client.post(
            "/api/process/background",
            json={
                "wavenumber": wn,
                "intensity": intensity,
                "bg_type": "fs",
                "scale": 0.5,
                "scan_ppp": 450,
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["bg_type"] == "fs"
    assert data["scale_used"] == 0.5
    # Subtracted should be intensity minus scaled background
    bg_scaled = np.array(data["background_scaled"])
    expected_subtracted = np.array(intensity) - bg_scaled
    np.testing.assert_allclose(data["subtracted"], expected_subtracted.tolist(), rtol=1e-10)


@pytest.mark.asyncio
async def test_background_auto_scale(client):
    """Auto scale computes scan_ppp / 900."""
    wn = np.linspace(700, 1200, 50).tolist()
    intensity = np.full(50, 300.0).tolist()

    fake_bg = _make_fake_background_df()
    with patch(
        "sherloc_pipeline.web.routes.processing._load_background_standalone",
        return_value=fake_bg,
    ):
        resp = await client.post(
            "/api/process/background",
            json={
                "wavenumber": wn,
                "intensity": intensity,
                "bg_type": "as",
                "scale": "auto",
                "scan_ppp": 450,
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["scale_used"] == pytest.approx(450 / 900.0)


@pytest.mark.asyncio
async def test_background_auto_scale_reads_config_ppp(client, fake_config):
    """Auto scale divides by the config's background pulses per point."""
    fake_config.preprocessing["background_subtraction"] = {"pulses_per_point": 450}
    fake_bg = _make_fake_background_df()
    with patch(
        "sherloc_pipeline.web.routes.processing._load_background_standalone",
        return_value=fake_bg,
    ):
        resp = await client.post(
            "/api/process/background",
            json={
                "wavenumber": np.linspace(700, 1200, 50).tolist(),
                "intensity": np.full(50, 300.0).tolist(),
                "bg_type": "as",
                "scale": "auto",
                "scan_ppp": 450,
            },
        )
    assert resp.status_code == 200
    assert resp.json()["scale_used"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "value",
    [None, True, False, "900", 0, -450, float("inf"), float("nan")],
)
def test_background_ppp_invalid_values_fall_back_to_900(value):
    """Only a finite positive number is taken from config; anything else gives 900."""
    from types import SimpleNamespace
    from sherloc_pipeline.web.routes.processing import _background_pulses_per_point

    cfg = SimpleNamespace(preprocessing={"background_subtraction": {"pulses_per_point": value}})
    assert _background_pulses_per_point(cfg) == 900.0


def test_background_ppp_valid_config_value_is_used():
    from types import SimpleNamespace
    from sherloc_pipeline.web.routes.processing import _background_pulses_per_point

    cfg = SimpleNamespace(preprocessing={"background_subtraction": {"pulses_per_point": 450}})
    assert _background_pulses_per_point(cfg) == 450.0


def test_shipped_config_background_ppp_is_900():
    """The packaged config's background pulses per point is 900, so auto scale is unchanged."""
    from sherloc_pipeline.config import load_config
    from sherloc_pipeline.web.routes.processing import _background_pulses_per_point

    assert _background_pulses_per_point(load_config()) == 900.0


@pytest.mark.asyncio
async def test_background_length_mismatch(client):
    resp = await client.post(
        "/api/process/background",
        json={
            "wavenumber": [1, 2, 3],
            "intensity": [1, 2],
            "bg_type": "as",
        },
    )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_background_invalid_bg_type(client):
    """Invalid bg_type should be rejected by schema validation."""
    resp = await client.post(
        "/api/process/background",
        json={
            "wavenumber": [1, 2, 3],
            "intensity": [1, 2, 3],
            "bg_type": "invalid",
        },
    )
    assert resp.status_code == 422  # Pydantic rejects invalid Literal


@pytest.mark.asyncio
async def test_background_file_not_found(client):
    """Missing background file returns 404."""
    wn = np.linspace(700, 1200, 50).tolist()
    intensity = np.full(50, 300.0).tolist()

    with patch(
        "sherloc_pipeline.web.routes.processing._load_background_standalone",
        side_effect=FileNotFoundError("Background file not found"),
    ):
        resp = await client.post(
            "/api/process/background",
            json={
                "wavenumber": wn,
                "intensity": intensity,
                "bg_type": "as",
                "scale": 1.0,
            },
        )
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Direct tests for the resolver (`_load_background_standalone`). These cover
# the post-issue-#13 contract: package-data is primary, legacy FS is
# fallback, traversal-shaped filenames are rejected.
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class _BgConfig:
    """Minimal config stub for `_load_background_standalone`."""
    preprocessing: Dict[str, Any] = field(default_factory=dict)


def test_load_background_standalone_uses_package_data():
    """Primary resolution path: package-data ships both default CSVs."""
    from sherloc_pipeline.web.routes.processing import _load_background_standalone

    df_as = _load_background_standalone(_BgConfig(), "as")
    assert list(df_as.columns) == ["raman_shift", "intensity"]
    assert len(df_as) > 0
    # arm-stowed reference covers the R1 wavenumber window (~600-1400 cm-1)
    assert df_as["raman_shift"].min() < 800
    assert df_as["raman_shift"].max() > 1200

    df_fs = _load_background_standalone(_BgConfig(), "fs")
    assert list(df_fs.columns) == ["raman_shift", "intensity"]
    assert len(df_fs) > 0


def test_load_background_standalone_falls_back_to_fs(tmp_path, monkeypatch):
    """When package-data lookup misses, the legacy FS search succeeds."""
    from sherloc_pipeline.web.routes.processing import _load_background_standalone

    # Build a fake background CSV at the legacy FS location and point the
    # config at it via a config-supplied filename that does NOT match any
    # shipped package-data file.
    bg_dir = tmp_path / "data" / "background"
    bg_dir.mkdir(parents=True)
    custom_csv = bg_dir / "custom_background.csv"
    custom_csv.write_text("raman_shift,intensity\n800,10\n1000,20\n1200,30\n")

    monkeypatch.chdir(tmp_path)

    cfg = _BgConfig(preprocessing={
        "background_subtraction": {
            "backgrounds": {
                "as": {"file": "custom_background.csv"},
            }
        }
    })

    df = _load_background_standalone(cfg, "as")
    assert list(df.columns) == ["raman_shift", "intensity"]
    assert len(df) == 3
    assert df["raman_shift"].iloc[0] == 800


def test_load_background_standalone_rejects_traversal_filename():
    """Filename with `..` or absolute path is rejected before any lookup."""
    from sherloc_pipeline.web.routes.processing import _load_background_standalone

    cfg = _BgConfig(preprocessing={
        "background_subtraction": {
            "backgrounds": {
                "as": {"file": "../../../etc/passwd"},
            }
        }
    })

    with pytest.raises(FileNotFoundError, match="rejected"):
        _load_background_standalone(cfg, "as")


def test_load_background_standalone_missing_filename_raises(tmp_path, monkeypatch):
    """Filename that exists in neither package-data nor FS raises FileNotFoundError."""
    from sherloc_pipeline.web.routes.processing import _load_background_standalone

    monkeypatch.chdir(tmp_path)  # empty cwd, no ./data/background/
    cfg = _BgConfig(preprocessing={
        "background_subtraction": {
            "backgrounds": {
                "as": {"file": "nonexistent_baseline.csv"},
            }
        }
    })

    with pytest.raises(FileNotFoundError, match="not found"):
        _load_background_standalone(cfg, "as")


@pytest.mark.asyncio
async def test_background_endpoint_e2e_with_package_data(client):
    """End-to-end: POST /api/process/background succeeds without mocking
    `_load_background_standalone` — exercises the real package-data
    resolution path."""
    wn = np.linspace(700, 1200, 50).tolist()
    intensity = np.full(50, 500.0).tolist()

    resp = await client.post(
        "/api/process/background",
        json={
            "wavenumber": wn,
            "intensity": intensity,
            "bg_type": "as",
            "scale": 1.0,
            "scan_ppp": 900,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["bg_type"] == "as"
    assert len(data["subtracted"]) == len(wn)
    assert len(data["background_scaled"]) == len(wn)


# ---------------------------------------------------------------------------
# Packaging contract tests for the wheel-installed artifact.
#
# Issue #13's underlying failure was a packaging-layer regression: the
# Workbench resolver only checked local FS, and the wheel ALSO shipped
# nothing under `data/background/`, so production containers had no path
# that resolved. The tests above exercise the runtime resolver against
# the source tree (editable install). These tests add the missing layer:
# the package-data contract in pyproject.toml + the built-wheel zip.
# Code review surfaced the gap.
# ---------------------------------------------------------------------------


def test_pyproject_package_data_includes_all_background_csvs():
    """Setuptools-contract gate: every on-disk CSV in
    `src/sherloc_pipeline/data/background/` MUST be matched by a glob in
    ``[tool.setuptools.package-data].sherloc_pipeline`` in pyproject.toml.

    setuptools expands these globs at wheel-build time; glob coverage on
    the source tree is equivalent to wheel-content coverage. Catches the
    "added a new CSV but forgot to register it" regression class
    (issue #13's root failure mode) BEFORE any wheel is built.
    """
    import fnmatch
    import tomllib
    from pathlib import Path

    repo = Path(__file__).resolve().parents[3]
    pyproject = tomllib.loads((repo / "pyproject.toml").read_text())
    pkg_data = pyproject["tool"]["setuptools"]["package-data"]["sherloc_pipeline"]

    bg_dir = repo / "src" / "sherloc_pipeline" / "data" / "background"
    on_disk = sorted(bg_dir.glob("*.csv"))
    assert len(on_disk) >= 2, (
        f"Expected ≥2 background CSVs at {bg_dir}, got {[p.name for p in on_disk]}. "
        f"Issue #13 ships arm-stowed + fused-silica references."
    )

    src_root = repo / "src" / "sherloc_pipeline"
    for csv in on_disk:
        rel = csv.relative_to(src_root).as_posix()
        matched = any(fnmatch.fnmatch(rel, glob) for glob in pkg_data)
        assert matched, (
            f"On-disk CSV {rel!r} is NOT matched by any "
            f"[tool.setuptools.package-data].sherloc_pipeline glob "
            f"{pkg_data!r}; the built wheel will silently omit it. "
            f"Issue #13 was exactly this failure mode."
        )


def test_built_wheel_ships_background_csvs(tmp_path):
    """End-to-end production-artifact gate: build the wheel, inspect its
    contents, assert background CSVs ship inside it. Catches anything
    the cheap glob-contract test might miss (e.g., setuptools quirks,
    pyproject parse-vs-build divergence, future build-backend swap).

    Skipped if the test env lacks pip + setuptools (so editor-mode local
    runs against a slim venv don't fail; CI's `pip install -e .[dev]`
    brings both transparently).
    """
    import subprocess
    import sys
    import zipfile
    from pathlib import Path

    repo = Path(__file__).resolve().parents[3]

    # Skip cleanly when build tooling isn't available in the test env.
    for mod in ("pip", "setuptools"):
        probe = subprocess.run(
            [sys.executable, "-c", f"import {mod}"],
            capture_output=True, text=True,
        )
        if probe.returncode != 0:
            pytest.skip(f"{mod} not available in test env; cannot build wheel")

    out = tmp_path / "wheel-out"
    out.mkdir()
    proc = subprocess.run(
        [
            sys.executable, "-m", "pip", "wheel",
            "--no-deps", "--no-build-isolation",
            "--wheel-dir", str(out),
            str(repo),
        ],
        capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, (
        f"`pip wheel` failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    wheels = list(out.glob("sherloc_pipeline-*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel, got: {[w.name for w in wheels]}"

    with zipfile.ZipFile(wheels[0]) as zf:
        names = set(zf.namelist())

    expected = {
        "sherloc_pipeline/data/background/Arm_Stowed_post-anomaly_900ppp_trimmed_mean_1266.csv",
        "sherloc_pipeline/data/background/Fused_Silica_Corning7980_Air_Subtracted-Bandwidth-35_SB-Pitt.csv",
    }
    missing = expected - names
    in_wheel_bg = sorted(n for n in names if "data/background" in n)
    assert not missing, (
        f"Built wheel {wheels[0].name} is MISSING expected package-data files: "
        f"{sorted(missing)}. Wheel contents under data/background/: "
        f"{in_wheel_bg}. This is the production-artifact regression "
        f"issue #13 was originally about."
    )


@pytest.mark.asyncio
async def test_hydration_returns_joint_line_and_aicc_provenance(synthetic_fit_client):
    client, _ = synthetic_fit_client
    x = np.linspace(1950, 3900, 300)
    line = 20 + .02 * (x - 2800)
    band = 25 * np.exp(-4 * np.log(2) * ((x - 3800) / 299.5) ** 2)
    response = await client.post("/api/process/fit", json={
        "wavenumber": x.tolist(), "intensity": (line + band).tolist(),
        "params": {"fitting": {"domain": "hydration", "wavenumber_range": [2800, 3900],
                               "fwhm_bounds": [50, 300], "model_selection": "f-test"}},
    })
    assert response.status_code == 200
    result = response.json()
    assert result["provenance"]["params_used"]["fitting"]["model_selection"] == result["model_selection_method"] == "aicc"
    roi = x >= 2800
    np.testing.assert_allclose(np.array(result["baseline"])[roi], line[roi], atol=1e-6)
    np.testing.assert_allclose(np.array(result["corrected"])[roi], band[roi], atol=1e-6)
    np.testing.assert_allclose(np.array(result["residual"])[roi], 0, atol=1e-6)


@pytest.mark.asyncio
@pytest.mark.parametrize("kept_count", [0, 1])
async def test_hydration_model_is_the_line_plus_kept_bands(synthetic_fit_client, monkeypatch, kept_count):
    """A component the fit dropped (below the display gates, or merged) is not drawn: the
    residual is the line-removed row minus the kept bands only, over the fit range."""
    from sherloc_pipeline.core.fitting import compute_r2, gaussian
    from sherloc_pipeline.web.routes import processing

    client, _ = synthetic_fit_client
    x = np.linspace(2000.0, 4000.0, 201)
    in_range = (x >= 2800) & (x <= 3900)
    line = np.where(in_range, 10 + 0.01 * (x - 2800), 0.0)
    kept = SimpleNamespace(m_cm1=3400.0, a=30.0, fwhm=200.0, area=0.0, snr=9.0,
                           sharpness_ratio=1.0, pass_sharpness=True)
    dropped = gaussian(x, 3100.0, 2.0, 150.0) * in_range
    model = dropped + (gaussian(x, 3400.0, 30.0, 200.0) * in_range if kept_count else 0.0)
    y = line + model + 3.0

    def hydration_fit(xx, yy, cfg, roi):
        return SimpleNamespace(peaks=[kept] if kept_count else [], r2=0.12), model.copy(), line.copy()

    monkeypatch.setattr(processing, "fit_hydration_spectrum", hydration_fit)
    response = await client.post("/api/process/fit", json={
        "wavenumber": x.tolist(), "intensity": y.tolist(),
        "params": {"fitting": {"domain": "hydration", "wavenumber_range": [2800, 3900],
                               "fwhm_bounds": [50, 300]}, "baseline": None},
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["n_peaks"] == kept_count
    corrected = np.array(result["corrected"])
    drawn = corrected - np.array(result["residual"])
    expected = gaussian(x, 3400.0, 30.0, 200.0) * in_range if kept_count else np.zeros_like(x)
    np.testing.assert_allclose(drawn, expected, atol=1e-9)
    # The R2 reported is that of the curve drawn; with no band kept, none is reported.
    if kept_count:
        r2_drawn = compute_r2(corrected[in_range], expected[in_range])
        assert result["r_squared"] == pytest.approx(r2_drawn, abs=1e-12)
        assert result["r_squared"] != pytest.approx(0.12)
        assert result["peaks"][0]["fit_quality"] == pytest.approx(r2_drawn, abs=1e-12)
        # The quality badge is judged on that same R2: at least 0.8 here, so "pass",
        # where the fit's own R2 (0.12) would give "review".
        assert r2_drawn >= 0.8
        assert result["peaks"][0]["quality"] == "pass"
    else:
        assert result["r_squared"] is None
    # The fit's own R2, which the batch gates on, is still carried in the batch check.
    assert result["hydration_batch_check"]["r2"]["value"] == pytest.approx(0.12)


@pytest.mark.asyncio
async def test_hydration_r2_equals_the_fit_r2_when_every_component_is_kept(synthetic_fit_client):
    """Through the real fitter: when no component is dropped, the curve drawn is the fitted
    model, so the R2 reported is the fit's own R2."""
    client, _ = synthetic_fit_client
    x = np.linspace(1950, 3900, 300)
    noise = np.random.default_rng(3).normal(0.0, 1.0, x.shape)
    y = 20 + .02 * (x - 2800) + 25 * np.exp(-4 * np.log(2) * ((x - 3300) / 200) ** 2) + noise
    response = await client.post("/api/process/fit", json={
        "wavenumber": x.tolist(), "intensity": y.tolist(),
        "params": {"fitting": {"domain": "hydration", "wavenumber_range": [2800, 3900],
                               "fwhm_bounds": [50, 300], "max_peaks": 1}, "baseline": None},
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["n_peaks"] == 1, "precondition: the band is kept"
    assert result["r_squared"] == pytest.approx(result["hydration_batch_check"]["r2"]["value"], abs=1e-9)
