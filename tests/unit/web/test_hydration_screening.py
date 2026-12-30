"""The point endpoint and fit request share the same channel coordinates."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from sherloc_pipeline.config import load_config
from sherloc_pipeline.core.fitting import compute_r2, fit_hydration_spectrum
from sherloc_pipeline.core.hydration_mask import MASK_METHOD, NOT_MEASURED_METHOD
from sherloc_pipeline.database.connection import get_session_factory
from sherloc_pipeline.database.models import CosmicRayMaskORM
from sherloc_pipeline.models.interactive import FitRequest
from sherloc_pipeline.web.hydration_batch_check import hydration_batch_check
from sherloc_pipeline.web.routes.processing import interactive_steps
from tests.unit.services.test_hydration_mask import X, scan_rays, scan_tests
from tests.unit.web.synthetic_scans import synthetic_id
from tests.unit.web.test_compare import SCAN, api as api, database as database
from tests.unit.web.test_hydration_batch_check import PRESET, shipped_fit_client as shipped_fit_client


@pytest.mark.asyncio
async def test_point_hydration_rows_are_independent_of_despiking_and_averaging(api, database):
    with get_session_factory(database).begin() as session:
        for idx, method, channels in [
            (0, "ml_model", [120]), (0, MASK_METHOD, [401, 402]), (0, NOT_MEASURED_METHOD, [399, 400, 401]),
            (1, MASK_METHOD, []), (1, NOT_MEASURED_METHOD, []), (2, MASK_METHOD, [410]),
        ]:
            session.add(CosmicRayMaskORM(
                id=synthetic_id(9000, idx, method), spectrum_id=synthetic_id(9000, idx, "R1"),
                method=method, model_sha256="a"*64, tau=3, channel_indices=channels, n_flagged=len(channels),
            ))
    async with api() as client:
        async def point(i, region="R1", method="none"):
            response = await client.get(f"/api/spectra/{SCAN}/point/{i}?region={region}&despike_method={method}")
            assert response.status_code == 200, response.text
            return response.json()

        for method in ("none", "ml", "modz"):
            row = await point(0, method=method)
            assert row["hydration_masked_positions"] == [349, 350]
            assert row["hydration_not_measured_positions"] == [347, 348, 349]
            assert row["masked_channels"] == ([120] if method == "ml" else [])
        assert (await point(0, "R123"))["hydration_masked_positions"] == [401, 402]
        assert (await point(0, "R2"))["hydration_masked_positions"] is None
        assert (await point(1))["hydration_masked_positions"] == []
        assert (await point(1))["hydration_not_measured_positions"] == []
        assert (await point(2))["hydration_not_measured_positions"] is None
        assert (await point(3))["hydration_masked_positions"] is None
        avg = await client.get(f"/api/spectra/{SCAN}/average?region=R1")
        subset = await client.post(f"/api/spectra/{SCAN}/subset", json={"point_indices": [0, 1]})
        for response in (avg, subset):
            assert response.status_code == 200
            assert "hydration_masked_positions" not in response.json()


def _request(y, positions=None, x=X, **settings):
    return FitRequest(wavenumber=x.tolist(), intensity=y.tolist(), hydration_masked_positions=positions,
                      params={"fitting": {**PRESET, **settings}})


@pytest.mark.asyncio
async def test_masked_positions_must_be_valid_and_in_window(shipped_fit_client):
    base = _request(np.ones(X.size)).model_dump()
    for positions in ([-1], [len(X)], [300, 300], [301, 300], [300.5], ["300"], [True], [0]):
        response = await shipped_fit_client.post(
            "/api/process/fit", json={**base, "hydration_masked_positions": positions}
        )
        assert response.status_code == (400 if positions == [0] else 422)


def test_excluded_channels_cannot_seed_or_score_the_fit():
    steps = interactive_steps(load_config())
    y = scan_rays().arrays()["difference"][3].astype(float)
    inside = (X >= 2800) & (X <= 3900)
    rows = np.flatnonzero(inside)
    holes = [int(rows[0]), int(rows[70]), int(rows[-1])]
    use = np.ones(X.size, bool)
    use[holes] = False
    y[holes] = [1e5, -1e5, 1e6]
    result = steps.fit(_request(y, holes))
    response = result.response
    assert len(response.peaks) == 1
    r, model, line = fit_hydration_spectrum(X[use], y[use], result.settings, (2800, 3900))
    assert response.peaks[0].center_cm1 == r.peaks[0].m_cm1
    assert response.peaks[0].snr == r.peaks[0].snr
    assert response.hydration_batch_check.r2.value == r.r2
    assert response.r_squared == pytest.approx(compute_r2((y[use] - line)[inside[use]], model[inside[use]]))
    assert result.fit.indices == tuple(np.flatnonzero(inside & use))
    for values in (response.wavenumber, response.baseline, response.corrected, response.residual):
        assert len(values) == X.size
    assert np.array_equal(np.array(response.baseline)[use], line)
    assert np.ptp(np.diff(np.array(response.baseline)[inside]) / np.diff(X[inside])) < 1e-10
    assert np.allclose(np.array(response.corrected) + response.baseline, y)
    assert np.count_nonzero(np.array(response.baseline)[~inside]) == 0
    check = response.hydration_batch_check
    assert "3" in check.screening_note
    assert check.bands[0].kept and check.bands[0].height_over_error.passes
    quiet = y.copy()
    quiet[inside & use] = 0
    gate = steps.fit(_request(quiet, holes)).response.hydration_batch_check
    assert not gate.prefit_snr.passes and gate.prefit_snr.value == 0
    assert gate.outcome == "not_fitted"


def test_height_and_support_failures_are_listed_and_not_confused():
    steps = interactive_steps(load_config())
    spectra = scan_tests().arrays()["difference"].astype(float)
    raw = steps.fit(_request(spectra[2])).response
    assert raw.hydration_batch_check.outcome == "stored"
    assert "not screened for cosmic rays" in raw.hydration_batch_check.screening_note
    screened = steps.fit(_request(spectra[2], [])).response
    assert screened.peaks == raw.peaks
    check = screened.hydration_batch_check
    assert check.outcome == "no_band" and check.bands[0].fitted_channels.passes
    assert not check.bands[0].height_over_error.passes
    assert check.bands[0].height_over_error.threshold == 4
    assert not check.bands[0].kept and "standard error" in check.bands[0].reasons[0]
    c = int(np.argmin(abs(X - 3450)))
    lost = steps.fit(_request(spectra[0], list(range(c-2, c+3)))).response
    assert len(lost.peaks) == 1
    check = lost.hydration_batch_check
    assert check.outcome == "not_measured"
    assert f"O-H not measured at {lost.peaks[0].center_cm1:.1f} cm⁻¹" in check.summary
    assert not check.bands[0].kept
    gate = check.bands[0].fitted_channels
    assert gate.value == 2 and gate.threshold == 3 and not gate.passes
    assert "O-H not measured" in check.bands[0].reasons[0]
    cfg = copy.deepcopy(load_config())
    cfg.fitting["hydration_mask"]["enabled"] = False
    assert interactive_steps(cfg).fit(_request(spectra[2], [])).response == raw


def test_unmeasured_window_is_not_an_absence():
    steps = interactive_steps(load_config())
    y = scan_rays().arrays()["difference"][3].astype(float)
    rows = np.flatnonzero((X >= 2800) & (X <= 3900))
    for n in (0, 1, 9, 10):
        result = steps.fit(_request(y, rows[n:].tolist()))
        check = result.response.hydration_batch_check
        assert check is not None
        assert (check.outcome == "not_measured") == (n < 10)
        if n < 10:
            assert "O-H not measured" in check.summary and "2800–3900" in check.summary
            assert not check.prefit_snr.passes and not result.response.peaks
            assert result.fit.diagnostics["n_samples"] == n


def test_mixed_fit_reports_both_dispositions():
    y = scan_rays().arrays()["difference"][3].astype(float)
    y += 150 * np.exp(-4*np.log(2)*((X-3700) / 75)**2)
    peaks = [SimpleNamespace(m_cm1=m, fwhm=w, snr=12) for m, w in [(3400, 200), (3700, 75)]]
    check = hydration_batch_check(
        load_config(), X, y, y, SimpleNamespace(peaks=peaks, r2=0.9), use=abs(X - 3700) > 40,
        fit_range=(2800, 3900), fwhm_bounds=(50, 300), max_peaks=2,
    )
    assert [b.kept for b in check.bands] == [True, False]
    assert "3700.0" in check.summary and "1 of 2" in check.summary and check.outcome == "stored"


@pytest.mark.asyncio
async def test_legacy_store_without_mask_table_still_serves_the_point(api, database):
    CosmicRayMaskORM.__table__.drop(database)
    async with api() as client:
        response = await client.get(f"/api/spectra/{SCAN}/point/0")
        assert response.status_code == 200
        assert response.json()["hydration_masked_positions"] is None


def test_out_of_range_band_never_generates_a_missing_measurement():
    y = scan_rays().arrays()["difference"][3].astype(float)
    peak = SimpleNamespace(m_cm1=2930, fwhm=100, snr=12)
    check = hydration_batch_check(
        load_config(), X, y, y, SimpleNamespace(peaks=[peak], r2=0.9), use=abs(X - 2930) > 60,
        fit_range=(2800, 3900), fwhm_bounds=(50, 300), max_peaks=2,
    )
    assert check.outcome == "no_band" and not check.bands[0].kept
    assert "O-H not measured" not in str(check.bands[0].reasons)


def test_only_a_screened_hydration_fit_carries_new_settings():
    cfg = load_config()
    original = copy.deepcopy(cfg)
    del original.fitting["hydration_mask"]
    y = scan_tests().arrays()["difference"][2].astype(float)
    for domain, roi in [("hydration", (2800, 3900)), ("minerals", (700, 1200)), ("organics", (1250, 1850))]:
        request = _request(y, domain=domain, wavenumber_range=roi)
        unscreened = interactive_steps(cfg).fit(request)
        assert "hydration_mask" not in unscreened.settings
        assert unscreened.response == interactive_steps(original).fit(request).response
        request.hydration_masked_positions = [300]
        posted = interactive_steps(cfg).fit(request)
        if domain == "hydration":
            assert "hydration_mask" in posted.settings
            assert posted.response.provenance.config_hash != unscreened.response.provenance.config_hash
        else:
            assert posted.response == unscreened.response


def test_the_fitted_line_covers_both_excluded_ends_but_the_score_does_not():
    x = np.arange(1900., 4050., 10.)
    signal = 5 + 0.04 * (x - 1900) + 30 * np.exp(-4*np.log(2)*((x-3420)/120)**2)
    inside = (x >= 2800) & (x <= 3900)
    ends = [int(np.flatnonzero(x == k)[0]) for k in (2800, 3900)]
    y = signal.copy()
    y[ends] += 500
    posted = interactive_steps(load_config()).fit(_request(y, ends, x))
    assert posted.response.r_squared == pytest.approx(1)
    assert posted.response.hydration_batch_check.screening_note.endswith("2 channels excluded.")
    assert posted.fit.indices == tuple(np.flatnonzero((x > 2800) & (x < 3900)))
    line = np.array(posted.response.baseline)
    assert not line[~inside].any()
    np.testing.assert_allclose(line[inside], 5 + 0.04*(x[inside]-1900), atol=1e-6)
    assert np.array_equal(np.array(posted.response.wavenumber), x)


def test_requested_support_and_batch_gate_have_distinct_ranges():
    # The live interval clips the left wing. Use it to assess the displayed
    # band's support, and the configured batch interval for the pre-fit gate.
    x = np.arange(1900., 4050., 10.)
    y = 10 + np.sin(x) + 80*np.exp(-4*np.log(2)*((x-3400)/60)**2)
    p = SimpleNamespace(m_cm1=3400, fwhm=60, snr=10, pass_sharpness=True)
    kwargs = dict(fit_range=(3420, 3900), fwhm_bounds=(50, 300), max_peaks=2)
    use = (x != 3300) & (x != 3420)
    result = SimpleNamespace(peaks=[p], r2=0.9)
    check = hydration_batch_check(load_config(), x, y, y, result, use=use, **kwargs)
    assert check.screening_note.endswith("1 channel excluded.")
    assert check.prefit_snr.passes and check.outcome == "not_measured"
    assert check.bands[0].fitted_channels.value == 1
    assert "stored measurement" in check.store_note
    result.r2 = 0.2
    failed = hydration_batch_check(load_config(), x, y, y, result, use=use, **kwargs)
    assert failed.outcome == "no_band" and not failed.bands[0].kept
    assert not failed.bands[0].reasons  # The batch stops at the point gate.


def test_height_gate_handles_equality_and_missing_values():
    from sherloc_pipeline.core.hydration_mask import BandCheck, HydrationMaskConfig
    from sherloc_pipeline.web.hydration_batch_check import _band_gates

    for value, passes in [(4., True), (3.999, False), (np.nan, False)]:
        gates = _band_gates(BandCheck(3300, value, 3, True, passes), HydrationMaskConfig())
        height = gates["height_over_error"]
        channels = gates["fitted_channels"]
        assert height.passes is passes and height.threshold == 4
        assert (height.value is None) if np.isnan(value) else (height.value == value)
        assert channels.value == channels.threshold == 3 and channels.passes


def test_screened_pre_fit_noise_reads_only_retained_channels(monkeypatch):
    from sherloc_pipeline.web import hydration_batch_check as checks

    y = scan_rays().arrays()["difference"][3].astype(float)
    use = abs(X-3100) > 12
    real = checks.hydration_noise
    seen = []

    def capture(x, full, window, roi, seed):
        seen.append((x, full, roi))
        return real(x, full, window, roi, seed)

    monkeypatch.setattr(checks, "hydration_noise", capture)
    checks.hydration_batch_check(load_config(), X, y, y, SimpleNamespace(peaks=[], r2=0.0),
                                 fit_range=(2800, 3900), fwhm_bounds=(50, 300), max_peaks=2, use=use)
    (x, full, roi), = seen
    assert np.array_equal(x, X[use])
    assert np.array_equal(full, y[use])
    assert np.array_equal(roi, X[use & (X>=2800) & (X<=3900)])


@pytest.mark.asyncio
async def test_active_frame_cannot_supply_hydration_positions(api, database, monkeypatch):
    from sherloc_pipeline.database.models import SpectrumORM
    from sherloc_pipeline.services.cr_masks import CRMaskService

    with get_session_factory(database).begin() as session:
        session.get(SpectrumORM, synthetic_id(9000, 0, "R1")).spectrum_type = "active"

    def unexpected(*args, **kwargs):
        pytest.fail("a laser-on exposure is not the parent of a stored mask")

    monkeypatch.setattr(CRMaskService, "get_masks_for_spectra", unexpected)
    async with api() as client:
        response = await client.get(f"/api/spectra/{SCAN}/point/0?spectrum_type=active")
        assert response.status_code == 200
        assert response.json()["hydration_masked_positions"] is None


def test_display_line_is_zero_outside_the_fit():
    from sherloc_pipeline.services.interactive_hydration import fit_interactive_hydration

    x = np.arange(2650., 4020., 10.)
    use = (x >= 2750) & (x < 3920)
    y = 0.04 * x + 3
    calls = []

    def fit(x, y, cfg, roi):
        calls.append(len(x))
        line = np.where((x >= roi[0]) & (x <= roi[1]), y, 0)
        return SimpleNamespace(), None, line

    fit_interactive_hydration(fit, x, y, {}, (2800, 2880), use)
    assert not calls  # nine samples
    _, line = fit_interactive_hydration(fit, x, y, {}, (2800, 2890), use)
    assert calls == [use.sum()]
    assert np.array_equal(line, np.where((x >= 2800) & (x <= 2890), y, 0))


def test_uses_configured_band_gates():
    y = scan_rays().arrays()["difference"][3].astype(float)
    cfg = copy.deepcopy(load_config())
    cfg.fitting["hydration_mask"].update(band_height_min=99.0, band_channels_min=90)
    check = interactive_steps(cfg).fit(_request(y, [])).response.hydration_batch_check
    assert check.bands[0].height_over_error.threshold == 99
    assert check.bands[0].fitted_channels.threshold == 90
    assert check.outcome == "not_measured"


def test_prior_point_failures_take_precedence():
    # With a quiet interval and large measurement noise, this artificial
    # live fit fails the pre-fit gate despite the reported peak.
    x = np.arange(1900., 4010., 10.)
    y = 20 + np.cos(x)
    y[x < 2200] *= 10
    p = SimpleNamespace(m_cm1=3500, fwhm=80, snr=7, pass_sharpness=True)
    params = dict(fit_range=(2800, 3900), fwhm_bounds=(50, 300), max_peaks=2)
    fit = SimpleNamespace(peaks=[p], r2=0.9)
    check = hydration_batch_check(load_config(), x, y, None, fit, use=np.ones(len(x), bool), **params)
    assert not check.prefit_snr.passes and check.outcome == "not_fitted"
    assert not check.bands[0].kept and check.bands[0].reasons == []
    p.pass_sharpness = False
    y += 80 * np.exp(-4*np.log(2)*((x - 3200)/120)**2)
    check = hydration_batch_check(load_config(), x, y, None, fit, use=np.ones(len(x), bool), **params)
    assert check.prefit_snr.passes and len(check.bands[0].reasons) == 1
    assert "sharpness" in check.bands[0].reasons[0]
    fit.peaks = []
    short = hydration_batch_check(load_config(), x[:12], y[:12], None, fit, **params)
    assert short.outcome == "not_fitted"


@pytest.mark.asyncio
async def test_absent_request_field_does_not_enable_screening(shipped_fit_client):
    y = scan_tests().arrays()["difference"][2]
    response = await shipped_fit_client.post("/api/process/fit", json={
        "wavenumber": X.tolist(), "intensity": y.tolist(), "params": {"fitting": PRESET},
    })
    assert response.status_code == 200
    check = response.json()["hydration_batch_check"]
    assert "not screened for cosmic rays" in check["screening_note"]
    assert check["bands"][0]["kept"] and check["bands"][0]["fitted_channels"] is None


def test_selected_window_with_too_few_channels_is_unmeasured():
    x = np.arange(1900., 4050., 10.)
    y = 50 + np.sin(x) + 80 * np.exp(-4*np.log(2)*((x-3400)/60)**2)
    steps = interactive_steps(load_config())
    gap = np.flatnonzero((x >= 3400) & (x <= 3410)).tolist()
    for hi, remaining in [(3450, 9), (3460, 10)]:
        fit = steps.fit(_request(y, gap, x, wavenumber_range=[3350, hi]))
        check = fit.response.hydration_batch_check
        assert check.prefit_snr.passes  # enough samples over the full batch window
        assert check.setting_differences and len(fit.fit.indices) == remaining
        assert (check.outcome == "not_measured") == (remaining < 10)
        if remaining < 10:
            assert "O-H not measured over 3350–3450 cm⁻¹" in check.summary
            assert "9" in check.summary and not fit.response.peaks


@pytest.mark.parametrize(("region", "method"), [("R1", "none"), ("R123", "none"), ("R123", "ml")])
def test_positions_belong_to_the_actual_r1_constituent(database, region, method):
    """An earlier UUID on a second representation must not redirect screening."""
    from sherloc_pipeline.database.models import ScanORM, SpectrumORM
    from sherloc_pipeline.web.routes.spectra import load_point_spectrum

    with get_session_factory(database).begin() as session:
        original = session.get(SpectrumORM, synthetic_id(9000, 0, "R1"))
        second = SpectrumORM(
            id="00000000-0000-4000-8000-000000000001", scan_point_id=original.scan_point_id,
            region="R1", spectrum_type=original.spectrum_type, processing_level="derived",
            intensities=original.intensities,
        )
        session.add(second)
        session.flush()
        # Follow the query that selects the actual intensity array. The
        # provenance query sorts the two source IDs in the opposite order.
        first = session.query(SpectrumORM).filter_by(
            scan_point_id=original.scan_point_id, region="R1", spectrum_type=original.spectrum_type,
        ).first()
        expected = 402 if first is original else 411
        for source, channel in [(original, 402), (second, 411)]:
            session.add(CosmicRayMaskORM(
                id=synthetic_id(9000, channel), spectrum_id=source.id, method=MASK_METHOD,
                model_sha256="a"*64, tau=5, channel_indices=[channel], n_flagged=1,
            ))
        session.flush()
        point = load_point_spectrum(session, session.get(ScanORM, SCAN), 0, region,
                                    original.spectrum_type, method, load_config())
        assert point.hydration_masked_positions == [point.channel_indices.index(expected)]


@pytest.mark.parametrize("positions", [None, []], ids=["unscreened", "screened"])
def test_a_failed_optimization_is_not_reported_as_no_band(monkeypatch, positions):
    from sherloc_pipeline.core import fitting

    y = scan_tests().arrays()["difference"][1].astype(float)

    def fail(*args, **kwargs):
        raise RuntimeError("no convergence")

    monkeypatch.setattr(fitting, "least_squares", fail)
    fit = interactive_steps(load_config()).fit(_request(y, positions))
    check = fit.response.hydration_batch_check
    assert fit.fit.status == "failed" and check.outcome == "not_assessed"
    assert check.summary == "O-H not assessed. O-H fit failed."


def test_storage_floor_does_not_hide_a_measurement_gap():
    """The batch records coverage after its own R² minimum, whatever the store later refuses."""
    from sherloc_pipeline.services.map_hydration import fit_map_hydration

    y = scan_tests().arrays()["difference"][0].astype(float)
    center = int(np.argmin(abs(X - 3450)))
    gap = list(range(center - 2, center + 3))
    masked = np.isin(np.arange(X.size), gap)
    cfg = load_config()
    shipped = interactive_steps(cfg).fit(_request(y, gap)).response.hydration_batch_check
    assert shipped.outcome == "not_measured"
    strict = copy.deepcopy(cfg)
    strict.fitting["posthoc_filters"] = {**(strict.fitting.get("posthoc_filters") or {}), "r2_min": 0.99}
    check = interactive_steps(strict).fit(_request(y, gap)).response.hydration_batch_check
    assert check.r2.passes and not check.r2_storage_floor.passes
    assert (check.outcome, check.summary) == (shipped.outcome, shipped.summary)
    assert [b.reasons for b in check.bands] == [b.reasons for b in shipped.bands]
    live = fit_map_hydration(X, y, {"fitting": strict.fitting}, masked, 3.0, 0)
    assert live["status"] == check.outcome
    # Below the batch's own minimum it never reaches the coverage test.
    strict.fitting["hydration_r2_min"] = 0.99
    low = interactive_steps(strict).fit(_request(y, gap)).response.hydration_batch_check
    assert low.outcome == "no_band" and not any("not measured" in r for b in low.bands for r in b.reasons)


def test_storage_floor_still_refuses_a_measured_band():
    y = scan_tests().arrays()["difference"][1].astype(float)
    cfg = copy.deepcopy(load_config())
    cfg.fitting["posthoc_filters"] = {**(cfg.fitting.get("posthoc_filters") or {}), "r2_min": 0.9999}
    check = interactive_steps(cfg).fit(_request(y, [])).response.hydration_batch_check
    assert check.outcome == "no_band" and "storage floor" in check.summary
    assert check.bands and not any(b.kept for b in check.bands)
