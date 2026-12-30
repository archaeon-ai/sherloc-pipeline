"""Evidence retained by the interactive entry point alongside the stable web response."""

import copy
import hashlib
from dataclasses import replace
from importlib import resources
from types import SimpleNamespace

import numpy as np
import pytest

from sherloc_pipeline.config import load_config
from sherloc_pipeline.models.interactive import (
    BackgroundRequest,
    BaselineRequest,
    DespikeRequest,
    FitRequest,
)
from sherloc_pipeline.services.interactive_processing import StepError
from sherloc_pipeline.web.routes.processing import interactive_steps
from tests.unit.services.test_hydration_rising_baseline import X, _spectra
from tests.unit.web.test_interactive_contract import fit_body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation",
    ["despike", "as", "fs", "baseline", "minerals", "organics", "hydration", "fluorescence"],
)
async def test_service_and_web_calculate_identical_results(operation, client, fake_config):
    steps = interactive_steps(fake_config)
    data = fit_body("minerals")
    data.pop("params")
    if operation in ("as", "fs"):
        name = "background"
        request = BackgroundRequest(**data, bg_type=operation, scan_ppp=500)
    elif operation == "baseline":
        name = operation
        request = BaselineRequest(**data, params=dict(wavenumber_range=[700.0, 1200.0]))
    elif operation == "despike":
        name = operation
        request = DespikeRequest(**data)
    else:
        name = "fit"
        request = FitRequest.model_validate(fit_body(operation))
    direct = getattr(steps, name)(request)
    response = await client.post("/api/process/" + name, json=request.model_dump(mode="json"))
    assert response.status_code == 200, response.text
    assert response.json() == direct.response.model_dump(mode="json")
    if name == "background":
        asset = direct.settings["asset"]
        raw = (
            resources.files("sherloc_pipeline.data.background")
            .joinpath(asset["filename"])
            .read_bytes()
        )
        assert asset["sha256"] == hashlib.sha256(raw).hexdigest()
        assert asset["source"] == "package"
        assert set(asset["columns"]) == {"raman_shift", "intensity"}
        assert direct.settings["background_ppp_fallback"]
        assert direct.settings["scale_used"] == 500 / 900
        assert list(direct.background_data.columns) == ["raman_shift", "intensity"]
    elif name == "despike":
        assert direct.settings["sulfate_guard_enable"] is True
        assert direct.settings["window_size"] == 7
    elif name == "baseline":
        assert direct.settings["diff_order"] == 2 and direct.settings["iters"] == 10
    else:
        assert direct.fit.status == "applied"
        assert direct.fit.model is not None
        lo, hi = request.params.fitting.wavenumber_range
        expected = tuple(i for i, x in enumerate(request.wavenumber) if lo <= x <= hi)
        assert direct.fit.indices == expected
        assert tuple(i for i, y in enumerate(direct.fit.model) if y is not None) == expected
        if operation == "minerals":
            assert len(expected) == 101
        for i in expected:
            assert direct.fit.model[i] == pytest.approx(
                request.intensity[i] - direct.response.residual[i]
            )
        if operation == "hydration":
            assert direct.fit.line is not None
            assert direct.settings["slit_pref_weight"] == 0
        else:
            assert direct.fit.line is None
        if operation == "fluorescence":
            assert direct.settings["saturation_threshold"] == 60000
            assert direct.settings["fit_range"] == (276.0, 357.0)


@pytest.mark.parametrize(
    ("warnings", "rss", "expected"),
    [
        (["fit_failed"], np.inf, "failed"),
        (["no_peaks_detected"], np.inf, "empty"),
        (["negative_spike_channels_masked:1"], 25.0, "applied"),
    ],
)
def test_disposition_preserves_a_pruned_model_without_inventing_bands(
    fake_config, warnings, rss, expected
):
    def stub(x, y, cfg):
        model = np.zeros_like(x)
        if np.isfinite(rss):
            model[50] = 4.5
        return SimpleNamespace(peaks=[], warnings=warnings, rss=rss, r2=0.8), model

    step = replace(interactive_steps(fake_config), fit_raman=stub)
    result = step.fit(FitRequest.model_validate(fit_body("minerals")))
    assert result.response.n_peaks == 0
    assert result.fit.status == expected
    assert list(result.fit.warnings) == warnings
    if expected == "applied":
        assert result.fit.model[50] == 4.5
        assert result.fit.model[49] == 0 and result.fit.model[0] is None
    else:
        assert result.fit.model is None


def test_absent_model_and_fitter_exception_are_distinct(fake_config):
    def missing(*args):
        return SimpleNamespace(peaks=[], warnings=[], r2=0.8), None

    def failed(*args):
        raise ValueError("Synthetic fit error")

    step = interactive_steps(fake_config)
    body = FitRequest.model_validate(fit_body("minerals"))
    disposition = replace(step, fit_raman=missing).fit(body).fit
    assert disposition.status == "failed" and disposition.model is None
    with pytest.raises(StepError, match="Synthetic fit error") as exc:
        replace(step, fit_raman=failed).fit(body)
    assert exc.value.status_code == 500


def test_skipped_fluorescence_preserves_reason_and_returns_no_model(fake_config):
    body = FitRequest.model_validate(fit_body("fluorescence"))
    body.intensity = [70000.0] * len(body.wavenumber)
    evidence = interactive_steps(fake_config).fit(body).fit
    assert evidence.status == "skipped"
    assert "full_saturation_skip" in evidence.warnings
    assert evidence.diagnostics["is_saturated"]
    assert evidence.model is None and evidence.line is None


def test_rising_baseline_refuses_even_a_numerical_solution_and_missing_check_does_not():
    config = copy.deepcopy(load_config())
    raw = _spectra()["1"]
    corrected = raw - np.polyval(np.polyfit(X, raw, 1), X)
    body = FitRequest.model_validate(
        {
            **fit_body("hydration"),
            "wavenumber": X.tolist(),
            "intensity": corrected.tolist(),
            "unbaselined_intensity": raw.tolist(),
        }
    )
    step = interactive_steps(config)
    refused = step.fit(body)
    assert refused.response.hydration_batch_check.rising_baseline.status == "flagged"
    assert refused.fit.status == "refused"
    assert refused.fit.model is None and refused.fit.line is None
    absent = replace(step, hydration_check=lambda *a, **k: None).fit(body)
    assert absent.response.hydration_batch_check is None
    assert absent.fit.status == "applied"
    assert absent.fit.model is not None


def test_empty_hydration_records_only_the_actual_line(fake_config):
    def empty(x, y, cfg, roi):
        return (
            SimpleNamespace(peaks=[], warnings=[], r2=0.98),
            np.ones_like(x),
            np.full_like(x, 2.0),
        )

    step = replace(
        interactive_steps(fake_config), fit_hydration=empty, hydration_check=lambda *a, **k: None
    )
    result = step.fit(FitRequest.model_validate(fit_body("hydration")))
    assert result.fit.status == "empty"
    assert result.response.r_squared is None
    assert result.fit.model is None
    assert result.fit.line[0] is None and result.fit.line[result.fit.indices[0]] == 2.0


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["minerals", "organics", "fluorescence"])
async def test_a_range_with_extra_values_still_uses_its_first_two(domain, client):
    body = fit_body(domain)
    plain = await client.post("/api/process/fit", json=body)
    body["params"]["fitting"]["wavenumber_range"] = [
        *body["params"]["fitting"]["wavenumber_range"],
        5000,
    ]
    response = await client.post("/api/process/fit", json=body)
    assert response.status_code == 200, response.text
    for key in ("peaks", "residual", "corrected", "r_squared"):
        assert response.json()[key] == plain.json()[key]


@pytest.mark.asyncio
async def test_a_given_scale_ignores_an_unusable_configured_exposure(client, fake_config):
    fake_config.preprocessing["background_subtraction"] = {"pulses_per_point": 10**400}
    body = dict(wavenumber=[800, 900], intensity=[2, 3], bg_type="as", scale=1)
    response = await client.post("/api/process/background", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["scale_used"] == 1
