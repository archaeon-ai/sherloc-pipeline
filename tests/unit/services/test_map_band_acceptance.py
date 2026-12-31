"""The live map filters fitted bands at full precision, before display rounding."""

import threading
from dataclasses import replace

import numpy as np
import pytest

from sherloc_pipeline.config import load_config
from sherloc_pipeline.models.fitting import FitResult, PeakFit
from sherloc_pipeline.services import map_fitting
from tests.unit.services.test_map_fitting_pds import pds_scan as pds_scan


def peak(center=1350.0, *, width=50.0, snr=3.0):
    return PeakFit(center, 18.0, width, 21.0, 956.0, snr, True, True, True)


def fit(monkeypatch, peaks, domain="organics", r2=0.75, **settings):
    config = {**load_config().fitting, **settings}
    result = FitResult(peaks, r2, 1.0, 30, [])
    monkeypatch.setattr(map_fitting, "fit_spectrum", lambda *a, **kw: (result, None))
    return map_fitting._fit_raman_domain(
        np.arange(700.0, 1850.0), np.zeros(1150), {"fitting": config}, domain, preprocessed=True,
    )


@pytest.mark.parametrize("domain,center", [("minerals", 845.0), ("organics", 1600.0)])
@pytest.mark.parametrize("flag", ["pass_snr", "pass_fwhm", "pass_r2", "pass_sharpness"])
def test_each_fit_flag_is_required(monkeypatch, domain, center, flag):
    p = peak(center)
    assert fit(monkeypatch, [p], domain).status == "measured"
    rejected = replace(p, **{flag: False})
    assert fit(monkeypatch, [rejected], domain) == map_fitting.DomainResult("below_threshold")


@pytest.mark.parametrize("domain,center", [("minerals", 845.0), ("organics", 1600.0)])
def test_storage_floors_on_unrounded_bands(monkeypatch, domain, center):
    p = peak(center, snr=4.5, width=54.5)
    settings = dict(store_min_snr=4.5, reviewable_fwhm_min_cm1=54.5, posthoc_filters={"r2_min": 0.5})
    for rejected in (replace(p, snr=np.nextafter(4.5, 0)), replace(p, fwhm=np.nextafter(54.5, 0))):
        assert not fit(monkeypatch, [rejected], domain, **settings).peaks
    for r2 in (0.49999, 0.5):
        assert not fit(monkeypatch, [p], domain, r2, **settings).peaks
    kept = fit(monkeypatch, [p], domain, np.nextafter(0.5, 1), **settings)
    assert kept.status == "measured"
    assert kept.peaks == [{
        "center_cm1": center, "fwhm_cm1": 54.5, "snr": 4.5, "amplitude": 18, "area": 956,
        "r2": 0.5, "assignment": "olivine" if domain == "minerals" else "G_band",
    }]


def test_organic_assignments_have_independent_width_limits(monkeypatch):
    widths = {"D_band": 56.0, "G_band": 63.0, "unidentified": 47.0}
    for center, name in [(1450.0, "D_band"), (1450.001, "unidentified"), (1500.0, "G_band")]:
        width = widths[name]
        narrow = peak(center, width=np.nextafter(width, 0))
        exact = peak(center, width=width)
        result = fit(monkeypatch, [narrow, exact], posthoc_filters={"organics_fwhm": widths})
        assert [(p["assignment"], p["fwhm_cm1"]) for p in result.peaks] == [(name, width)]


def test_display_threshold_applies_only_to_retained_bands(monkeypatch):
    weak = peak(1600, width=40, snr=2.9999)
    strong = peak(1350, width=49.9999, snr=20.0)
    result = fit(monkeypatch, [strong, weak])
    assert result.status == "below_threshold"
    assert [(p["assignment"], p["snr"]) for p in result.peaks] == [("G_band", 3.0)]
    mixed = fit(monkeypatch, [weak, replace(strong, fwhm=50)])
    assert [p.get("below_threshold") for p in mixed.peaks] == [True, None]
    assert fit(monkeypatch, [weak, replace(strong, fwhm=50)]).status == "measured"
    assert fit(monkeypatch, [peak(1600, snr=2)]).status == "below_threshold"
    assert fit(monkeypatch, [peak(1600, snr=2)]).peaks
    assert not fit(monkeypatch, [peak(845)], "minerals", r2=0).peaks


def test_refusals_reach_the_job_log_without_changing_point_shape(monkeypatch, pds_scan):
    session, scan = pds_scan
    points, logs = [], []
    results = iter([
        FitResult([replace(peak(845), pass_r2=False), replace(peak(970), pass_sharpness=False)],
                  -0.1, 1, 30, []),
        FitResult([peak(width=45), peak(1600)], 0.75, 1, 30, []),
    ])
    monkeypatch.setattr(map_fitting, "fit_spectrum", lambda *a, **kw: (next(results), None))
    summary = map_fitting.MapFitService({"fitting": load_config().fitting}).run_map_fit(
        session, scan.id, ["minerals", "organics"], [0], {}, points.append, lambda *a: None,
        lambda i, message: logs.append((i, message)), threading.Event(),
    )
    assert summary.detections == {"minerals": 0, "organics": 1}
    assert points[0].results["minerals"] == map_fitting.DomainResult("below_threshold")
    assert [p["assignment"] for p in points[0].results["organics"].peaks] == ["G_band"]
    log = " ".join(line for i, line in logs if i == 0)
    assert "minerals 845.0 cm⁻¹ rejected (fit R²)" in log
    assert "minerals 970.0 cm⁻¹ rejected (sharpness)" in log
    assert "organics 1350.0 cm⁻¹ rejected (D_band FWHM)" in log
    # The one R² given is that of the organic fit, not of the rejected minerals.
    assert log.endswith(" organics R²=0.750") and log.count("R²=") == 1


@pytest.mark.parametrize("domain,center", [("minerals", 850), ("organics", 1580)])
def test_fitter_flags_at_configured_limits(monkeypatch, domain, center):
    """Fix the optimizer result, then vary each limit by one floating-point step."""
    from types import SimpleNamespace

    from sherloc_pipeline.core import fitting

    x = np.arange(600.0, 2150.0)
    y = np.zeros_like(x)
    height, width = 6.0, 53.0
    y[x == center] = 12.0
    optimizer = SimpleNamespace(x=np.array([center, height, width]))
    monkeypatch.setattr(fitting, "least_squares", lambda *a, **kw: optimizer)
    monkeypatch.setattr(fitting, "compute_noise_std", lambda *a, **kw: 1.0)
    monkeypatch.setattr(fitting, "compute_r2", lambda *a, **kw: 0.5)
    snr = height / (1.0 + 1e-12)
    sharpness = 12.0 / (height + 1e-12)
    organic = domain == "organics"

    def check(snr_min=snr, fwhm_min=width, r2_min=0.5, sharp_max=np.nextafter(sharpness, 3)):
        settings = {
            **load_config().fitting,
            "organics_min_snr" if organic else "min_snr": snr_min,
            "organics_r2_min" if organic else "r_squared_min": r2_min,
            "posthoc_filters": {"sharpness_max": sharp_max},
        }
        if organic:
            settings["organics_fwhm_bounds"] = [fwhm_min, 200]
        else:
            settings["filter_fwhm_min_cm1"] = fwhm_min
        result = map_fitting._fit_raman_domain(x, y, {"fitting": settings}, domain, preprocessed=True)
        return result.status

    assert check() == "measured"
    assert check(snr_min=np.nextafter(snr, np.inf)) == "below_threshold"
    assert check(fwhm_min=np.nextafter(width, np.inf)) == "below_threshold"
    assert check(r2_min=np.nextafter(0.5, 1)) == "below_threshold"
    assert check(sharp_max=sharpness) == "below_threshold"


def test_rejection_reasons_distinguish_fit_and_storage_limits(monkeypatch):
    candidates = [
        replace(peak(), pass_snr=False), replace(peak(), pass_fwhm=False),
        peak(snr=4), peak(width=51, snr=5), peak(width=52, snr=5),
    ]
    messages = []

    def run(r2):
        result = FitResult(candidates, r2, 1, 30, [])
        monkeypatch.setattr(map_fitting, "fit_spectrum", lambda *a, **kw: (result, None))
        cfg = {"fitting": {"min_snr": 5, "reviewable_fwhm_min_cm1": 52}}
        return map_fitting._fit_raman_domain(
            np.arange(600.0, 2150.0), np.zeros(1550), cfg, "organics",
            preprocessed=True, rejections=messages,
        )

    # A profile without store_min_snr uses min_snr for storage.
    assert len(run(0.9).peaks) == 1
    assert messages == [
        f"organics 1350.0 cm⁻¹ rejected ({reason})"
        for reason in ("fit SNR", "fit FWHM", "storage SNR", "storage FWHM")
    ]
    messages.clear()
    assert not run(0).peaks
    assert messages[-1] == "organics 1350.0 cm⁻¹ rejected (storage R²)"


def test_storage_gate_preserves_legacy_settings_and_run_override():
    from sherloc_pipeline.core.mineral_id import classify_hydration_band
    from sherloc_pipeline.services.fitting import _PersistGate

    def gate(settings, override=None):
        return _PersistGate.from_config("hydration", classify_hydration_band, settings, override)

    default = gate({})
    assert (default.min_snr, default.fwhm_min, default.r2_floor) == (3, 25, 0)
    assert default.hydration_center_range == [3000, 3900]
    assert not default.rejects_r2(None)
    assert default.rejects_r2(0) and not default.rejects_r2(np.nextafter(0.0, 1.0))
    older = {"min_snr": 4, "hydration_center_range": [3100, 3800]}
    assert gate(older).min_snr == 4 and gate(older).hydration_center_range == [3100, 3800]
    profile = {**older, "store_min_snr": 2.5, "posthoc_filters": {"hydration_center_range": [3200, 3600]}}
    assert gate(profile).min_snr == 2.5
    assert gate(profile, 1.5).min_snr == 1.5
    assert gate(profile).hydration_center_range == [3200, 3600]
