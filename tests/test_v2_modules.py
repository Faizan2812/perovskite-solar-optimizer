"""Validation tests for the v2 modules: spectra, observables, experiment
design, degradation, bifacial and uncertainty-first reporting.

Each test asserts against either a closed-form result or a published value.
"""
import numpy as np
import pytest

from physics.spectra_library import (get_spectrum, list_spectra, optimal_bandgap,
                                     photopic_response, from_measured)
from physics.observables import DeviceParams, MODALITIES, evaluate
from physics.experiment_design import (elasticity_matrix, parameter_uncertainty,
                                       recommend_next, greedy_campaign,
                                       exhaustive_best_set, design_criteria)
from physics.degradation import (ISOS, DegradationParams, lifetime_metrics,
                                 fit_arrhenius, project_lifetime,
                                 acceleration_factor, degradation_identifiability)
from physics.bifacial import (ModuleConfig, bifacial_gain, ground_view_factor,
                              annual_energy, lcoe, SITE_LIBRARY)
from utils.reporting import (from_experiment_design, thermodynamic_guard,
                             guard_optimum, ReportedValue)


# ---------------------------------------------------------------- spectra
def test_photopic_peaks_at_555nm():
    lam = np.linspace(380, 780, 4001)
    v = photopic_response(lam)
    assert abs(lam[int(np.argmax(v))] - 555.0) < 3.0
    assert 0.99 < v.max() < 1.03


def test_am15g_matches_standard_total():
    """AM1.5G must be referenced to the certified 1000.37 W/m^2, not the
    truncated grid integral."""
    sp = get_spectrum("AM1.5G")
    assert abs(sp.total_irradiance_mW_cm2() - 100.037) < 0.05


def test_am15g_shockley_queisser_limit():
    """Detailed balance under AM1.5G: optimum near 1.34 eV at ~33.7%."""
    sp = get_spectrum("AM1.5G")
    eg, pce = optimal_bandgap(sp)
    assert 1.28 <= eg <= 1.42, f"optimal Eg {eg}"
    assert 32.5 <= pce <= 34.5, f"SQ limit {pce}"
    # Voc at the optimum is ~1.08 V
    assert abs(sp.sq_limit(1.34)["Voc"] - 1.08) < 0.05


def test_indoor_optimal_bandgap_matches_literature():
    """Xue et al. 2020 (doi:10.1039/C9TA11894B): indoor optimum 1.82-1.96 eV,
    far from the 1.34 eV AM1.5G optimum. Tolerance allows for the PARAMETRIC
    source model."""
    for name in ["White LED 4000K", "White LED 6500K", "Fluorescent"]:
        sp = get_spectrum(name, lux=1000)
        eg, pce = optimal_bandgap(sp)
        assert 1.75 <= eg <= 2.10, f"{name}: indoor optimum {eg:.2f} eV"
        assert pce > 45.0, f"{name}: indoor limit {pce:.0f}%"


def test_silicon_is_a_poor_indoor_choice():
    """The central indoor-PV claim: c-Si's 1.12 eV gap is far off-optimum."""
    sp = get_spectrum("White LED 4000K", lux=1000)
    si = sp.sq_limit(1.12)["PCE"]
    wide = sp.sq_limit(1.90)["PCE"]
    assert wide > si + 15.0


def test_indoor_irradiance_scale():
    """1000 lx of white LED is sub-mW/cm^2, i.e. 100-1000x below one sun."""
    sp = get_spectrum("White LED 4000K", lux=1000)
    assert 0.2 < sp.total_irradiance_mW_cm2() < 0.8
    assert abs(sp.illuminance_lux() - 1000.0) < 1.0


def test_am0_solar_constant():
    sp = get_spectrum("AM0 (space)")
    assert abs(sp.total_irradiance_mW_cm2() - 136.61) < 0.5


def test_measured_spectrum_validation_rejects_bad_input():
    lam = np.linspace(500, 600, 20)
    with pytest.raises(ValueError):
        from_measured(lam, np.ones_like(lam))          # too narrow
    with pytest.raises(ValueError):
        from_measured(np.linspace(400, 800, 20), -np.ones(20))   # negative


# ------------------------------------------------------------ observables
def test_all_modalities_evaluate():
    p = DeviceParams()
    for k in MODALITIES:
        out = MODALITIES[k].fn(p)
        assert out and all(np.isfinite(v) for v in out.values()), k


def test_dark_current_is_exponential_in_bias():
    p = DeviceParams()
    d = MODALITIES["dark_jv"].fn(p)
    keys = sorted(d, key=lambda k: float(k.split("@")[1].rstrip("V")))
    vals = [d[k] for k in keys]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    # a decade of bias must give many decades of current
    assert vals[-1] / vals[0] > 100.0


def test_trap_density_raises_j0_and_lowers_voc():
    lo = DeviceParams(Nt=1e13)
    hi = DeviceParams(Nt=1e16)
    assert MODALITIES["light_jv"].fn(hi)["Voc"] < MODALITIES["light_jv"].fn(lo)["Voc"]


# ------------------------------------------------------ experiment design
def test_light_jv_alone_is_rank_deficient():
    """The published identifiability result: one light J-V curve does not
    determine six parameters."""
    p = DeviceParams()
    er = elasticity_matrix(p, ["light_jv"])
    assert er.n_identifiable < len(er.par_names)
    scores = dict(zip(er.par_names, er.scores))
    assert scores["eps_r"] < 1e-6, "permittivity must be invisible to light J-V"
    assert scores["Eg"] > scores["NA"], "band gap must dominate doping"


def test_adding_dark_curve_improves_trap_density():
    """Section 4.1 of the identifiability paper: change the observable, not the
    fit, to recover trap density."""
    p = DeviceParams()
    a = elasticity_matrix(p, ["light_jv"])
    b = elasticity_matrix(p, ["light_jv", "dark_jv"])
    ia = a.par_names.index("Nt")
    assert b.scores[ia] > 3.0 * a.scores[ia]


def test_cv_is_the_only_route_to_permittivity():
    """Physically: capacitance measures the dielectric directly."""
    p = DeviceParams()
    without = elasticity_matrix(p, ["light_jv", "dark_jv", "eqe"])
    with_cv = elasticity_matrix(p, ["light_jv", "dark_jv", "eqe", "cv"])
    j = without.par_names.index("eps_r")
    assert without.scores[j] < 1e-6
    assert with_cv.scores[j] > 0.1


def test_more_measurements_never_reduce_information():
    """log det Fisher information is monotone under adding measurements."""
    p = DeviceParams()
    a = design_criteria(elasticity_matrix(p, ["light_jv"]).S)["logdetF"]
    b = design_criteria(elasticity_matrix(p, ["light_jv", "eqe"]).S)["logdetF"]
    assert b >= a - 1e-9


def test_recommendation_is_ordered_and_nonempty():
    p = DeviceParams()
    recs = recommend_next(p, ["light_jv"])
    assert recs
    gains = [r.gain_per_hour for r in recs]
    assert gains == sorted(gains, reverse=True)


def test_greedy_campaign_respects_budget():
    p = DeviceParams()
    c = greedy_campaign(p, budget_hours=3.0)
    assert c["hours"] <= 3.0 + 1e-9


def test_greedy_is_within_reach_of_exhaustive_optimum():
    """A heuristic must be auditable: greedy should not be far from the true
    optimum on a small menu."""
    p = DeviceParams()
    ex = exhaustive_best_set(p, max_size=2, budget_hours=2.5)
    assert ex
    best = ex[0]["logdetF"]
    g = greedy_campaign(p, budget_hours=2.5)
    got = design_criteria(elasticity_matrix(p, g["campaign"]).S)["logdetF"]
    assert got > best - 25.0        # same order of magnitude in log space


def test_crlb_improves_with_more_measurements():
    p = DeviceParams()
    one = {r["parameter"]: r["rel_sigma_pct"]
           for r in parameter_uncertainty(p, ["light_jv"])}
    many = {r["parameter"]: r["rel_sigma_pct"]
            for r in parameter_uncertainty(p, ["light_jv", "dark_jv", "eqe", "cv"])}
    assert many["Eg"] < one["Eg"]
    assert many["eps_r"] < one["eps_r"]


# ------------------------------------------------------------- degradation
def test_degradation_is_monotone_and_bounded():
    dp = DegradationParams()
    from physics.degradation import degradation_curve
    t = np.linspace(0, 5000, 500)
    P = degradation_curve(ISOS["ISOS-L-2"], dp, t)["P"]
    assert P[0] <= 1.0 + 1e-9 and P.min() >= 0.0
    assert np.all(np.diff(P) <= 1e-9)


def test_harsher_protocol_shortens_life():
    dp = DegradationParams()
    mild = lifetime_metrics(ISOS["ISOS-D-1"], dp)["T80_h"]
    harsh = lifetime_metrics(ISOS["ISOS-D-3"], dp)["T80_h"]
    assert harsh < mild


def test_arrhenius_recovers_a_known_activation_energy():
    """Synthesise T80 from a known Ea and recover it."""
    Ea_true = 0.80
    k = 8.617333262e-5
    Ts = np.array([85.0, 75.0, 65.0, 55.0])
    t80 = 500.0 * np.exp(Ea_true * (1 / (k * (Ts + 273.15)) - 1 / (k * 358.15)))
    fit = fit_arrhenius(Ts.tolist(), t80.tolist())
    assert abs(fit["Ea_eV"] - Ea_true) < 0.01
    assert fit["r2"] > 0.999


def test_two_point_arrhenius_is_flagged_as_exactly_determined():
    fit = fit_arrhenius([85.0, 65.0], [500.0, 2200.0])
    assert fit["exactly_determined"] is True
    assert "no evidence" in fit["warning"]


def test_extrapolation_warning_fires():
    pj = project_lifetime(0.8, 500.0, 85.0, 25.0)
    assert pj["extrapolation_gap_C"] == 60.0
    assert pj["warning"]


def test_acceleration_factor_exceeds_unity_for_harsher_stress():
    af = acceleration_factor(DegradationParams(), (85.0, 85.0), (35.0, 60.0))
    assert af["AF_total"] > 1.0
    assert af["AF_thermal"] > 1.0 and af["AF_humidity"] > 1.0


def test_single_isothermal_run_cannot_determine_all_kinetics():
    """The honest finding: one decay curve does not separate a rate constant
    from its activation energy."""
    rows = degradation_identifiability(DegradationParams(), ISOS["ISOS-L-2"])
    assert sum(1 for r in rows if r["identifiable"]) < len(rows)


# ---------------------------------------------------------------- bifacial
def test_view_factor_is_bounded():
    for tilt in [0, 15, 30, 45, 60]:
        vf = ground_view_factor(ModuleConfig(tilt_deg=tilt))
        assert 0.0 <= vf <= 1.0


def test_bifacial_gain_rises_with_albedo():
    gains = [bifacial_gain(ModuleConfig(albedo=a))["bifacial_gain_pct"]
             for a in (0.1, 0.25, 0.5, 0.75)]
    assert gains == sorted(gains)
    # published bifacial gains are typically 5-30%
    assert 3.0 < gains[1] < 30.0


def test_zero_bifaciality_gives_zero_gain():
    assert bifacial_gain(ModuleConfig(bifaciality=0.0))["bifacial_gain_pct"] == 0.0


def test_annual_yield_is_physically_plausible():
    """Specific yield must track site irradiance and stay within known bounds."""
    cfg = ModuleConfig(albedo=0.25)
    desert = annual_energy(26.7, -0.195, cfg, SITE_LIBRARY["Hot desert (Karachi-like)"])
    nordic = annual_energy(26.7, -0.195, cfg, SITE_LIBRARY["High-latitude"])
    assert desert["specific_yield_kWh_kWp"] > nordic["specific_yield_kWh_kWp"]
    assert 800 < desert["specific_yield_kWh_kWp"] < 2600
    assert 0.6 < desert["performance_ratio"] < 1.0
    assert desert["mean_cell_T_C"] > nordic["mean_cell_T_C"]


def test_lcoe_responds_correctly_to_inputs():
    base = lcoe(700, 12, 1750)["lcoe_per_kWh"]
    dearer = lcoe(1400, 12, 1750)["lcoe_per_kWh"]
    sunnier = lcoe(700, 12, 2200)["lcoe_per_kWh"]
    worse_deg = lcoe(700, 12, 1750, degradation_pct_yr=2.0)["lcoe_per_kWh"]
    assert dearer > base and sunnier < base and worse_deg > base
    assert 0.005 < base < 0.20


# --------------------------------------------------------------- reporting
def test_unidentifiable_parameter_is_never_printed_as_a_value():
    p = DeviceParams()
    rep = from_experiment_design(p, ["light_jv"])
    bounds = rep.bounds_only()
    assert bounds, "light J-V alone must leave some parameter undetermined"
    for b in bounds:
        assert "not determined" in b.format()


def test_report_improves_with_a_better_measurement_set():
    p = DeviceParams()
    a = from_experiment_design(p, ["light_jv"])
    b = from_experiment_design(p, ["light_jv", "dark_jv", "eqe", "cv"])
    assert len(b.determined()) > len(a.determined())


def test_thermodynamic_guard_rejects_superlimit_efficiency():
    assert thermodynamic_guard(45.0, 1.60) is not None
    assert thermodynamic_guard(22.0, 1.60) is None


def test_boundary_optimum_is_flagged_as_a_constraint():
    flags = guard_optimum({"d": 100.0}, {"d": (100.0, 1000.0)})
    assert flags and "LOWER bound" in flags[0]


def test_reported_value_formats_interval():
    rv = ReportedValue("band gap", 1.6, "eV", 1.55, 1.65)
    s = rv.format()
    assert "1.6" in s and "1.55" in s and "eV" in s


# ------------------------------------------------ reduced vs full solver
def test_reduced_model_disagreement_is_documented():
    """The reduced observable models are NOT the validated engine.

    This test does not assert agreement -- it asserts that the disagreement is
    within the bounds documented in physics/observables.py, so that the
    docstring cannot silently drift away from reality.
    """
    from physics.device import simulate_iv_curve
    from physics.materials import PEROVSKITE_DB, HTL_DB, ETL_DB
    from physics.observables import light_jv

    p = DeviceParams(Eg=1.55, d=500.0, Nt=1e14)
    red = light_jv(p)
    full = simulate_iv_curve(HTL_DB["Spiro-OMeTAD"], PEROVSKITE_DB["MAPbI3"],
                             ETL_DB["SnO2"], 150, 500, 50, 1e14, 300, mode="fast")
    err = {k: abs(red[k] - full[k]) / full[k] for k in ("Jsc", "Voc", "PCE")}
    # Bounds tightened after calibration (scripts/calibrate_observables.py).
    assert err["Jsc"] < 0.12, f"Jsc disagreement grew beyond calibrated bound: {err}"
    assert err["Voc"] < 0.05, f"Voc disagreement grew beyond calibrated bound: {err}"
    assert err["PCE"] < 0.12, f"PCE disagreement grew beyond calibrated bound: {err}"


def test_elasticity_sign_agrees_with_full_solver():
    """What the reduced models ARE good for: directions, not magnitudes.

    Raising the trap density must lower Voc in both the reduced model and the
    validated engine. Sign agreement is the property the identifiability
    machinery actually relies on.
    """
    from physics.device import simulate_iv_curve
    from physics.materials import PEROVSKITE_DB, HTL_DB, ETL_DB
    from physics.observables import light_jv

    lo, hi = DeviceParams(Nt=1e14), DeviceParams(Nt=1e16)
    d_red = light_jv(hi)["Voc"] - light_jv(lo)["Voc"]

    def full(nt):
        return simulate_iv_curve(HTL_DB["Spiro-OMeTAD"], PEROVSKITE_DB["MAPbI3"],
                                 ETL_DB["SnO2"], 150, 500, 50, nt, 300,
                                 mode="fast")["Voc"]
    d_full = full(1e16) - full(1e14)
    assert d_red < 0 and d_full < 0, "both models must show Voc falling with traps"


# ------------------------------------------------- calibrated / cited models
def test_calibration_residual_is_declared_and_met():
    """The declared calibration residual must match reality on a fresh grid."""
    from physics.observables import CAL, CAL_RESIDUAL, light_jv
    from physics.device import simulate_iv_curve
    from physics.materials import PEROVSKITE_DB, HTL_DB, ETL_DB
    errs = []
    for d in (300, 500, 700, 900):
        for nt in (1e14, 1e15, 1e16):
            f = simulate_iv_curve(HTL_DB["Spiro-OMeTAD"], PEROVSKITE_DB["MAPbI3"],
                                  ETL_DB["SnO2"], 150, d, 50, nt, 300, mode="fast")
            r = light_jv(DeviceParams(Eg=1.55, d=float(d), Nt=nt))
            errs.append(abs(r["Jsc"] / f["Jsc"] - 1) * 100)
    assert np.mean(errs) < CAL_RESIDUAL["jsc_mean_pct"] * 1.8
    assert set(CAL) == {"k_abs", "k_L", "k_j0", "k_jsc", "n_coll"}


def test_martin_ruiz_iam_limits():
    """IAM must be 1 at normal incidence and 0 at grazing (Martin & Ruiz 2001)."""
    from physics.bifacial import martin_ruiz_iam
    assert abs(float(martin_ruiz_iam(0.0)) - 1.0) < 1e-9
    assert abs(float(martin_ruiz_iam(90.0))) < 1e-9
    assert float(martin_ruiz_iam(30.0)) > float(martin_ruiz_iam(70.0))
    # a_r within the published 0.08-0.25 band must stay monotone in AOI
    for a_r in (0.08, 0.16, 0.25):
        v = [float(martin_ruiz_iam(a, a_r)) for a in (0, 20, 40, 60, 80)]
        assert v == sorted(v, reverse=True)


def test_view_factor_rises_with_mounting_height():
    """Elevating the array recovers rear irradiance (Marion et al. 2017)."""
    from physics.bifacial import ground_view_factor
    vfs = [ground_view_factor(ModuleConfig(height_m=h)) for h in (0.3, 1.0, 2.0, 3.0)]
    assert vfs == sorted(vfs)
    assert all(0.0 <= v <= 1.0 for v in vfs)


def test_annual_angular_loss_matches_published_band():
    """Martin & Ruiz report 1-5% annual angular losses for utility PV."""
    r = annual_energy(26.7, -0.195, ModuleConfig(albedo=0.25),
                      SITE_LIBRARY["Hot desert (Karachi-like)"])
    ang = r["loss_breakdown"]["angular"] * 100
    assert 1.0 <= ang <= 5.0, f"annual angular loss {ang:.2f}% outside published band"


def test_performance_ratio_in_field_observed_range():
    """Utility-scale PR is typically 0.75-0.85; the model must not exceed the
    physically plausible envelope once all loss terms are applied."""
    for name in SITE_LIBRARY:
        r = annual_energy(26.7, -0.195, ModuleConfig(albedo=0.25), SITE_LIBRARY[name])
        assert 0.70 <= r["performance_ratio"] <= 0.92, (name, r["performance_ratio"])


def test_loss_breakdown_is_complete_and_positive():
    r = annual_energy(26.7, -0.195, ModuleConfig(albedo=0.25),
                      SITE_LIBRARY["Continental (central US)"])
    lb = r["loss_breakdown"]
    for k in ("cell_to_module", "soiling", "dc_wiring", "mismatch", "spectral",
              "inverter", "availability", "angular", "low_irradiance"):
        assert k in lb and lb[k] >= 0.0, k
    assert 0.05 < sum(lb.values()) < 0.30
