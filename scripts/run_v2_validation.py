#!/usr/bin/env python3
"""
Extended Validation Suite
===================
Every assertion below compares a computed result against a published value or
a closed-form limit. Run:  python scripts/run_v2_validation.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics.spectra_library import get_spectrum, optimal_bandgap
from physics.observables import DeviceParams
from physics.experiment_design import (elasticity_matrix, parameter_uncertainty,
                                       recommend_next)
from physics.degradation import ISOS, DegradationParams, fit_arrhenius, lifetime_metrics
from physics.bifacial import ModuleConfig, SITE_LIBRARY, annual_energy, bifacial_gain
from utils.reporting import thermodynamic_guard

PASS, FAIL = 0, 0
ROWS = []


def check(name, got, expect, tol, unit="", source=""):
    global PASS, FAIL
    ok = abs(got - expect) <= tol
    PASS, FAIL = PASS + ok, FAIL + (not ok)
    ROWS.append((("PASS" if ok else "FAIL"), name, f"{got:.4g}", f"{expect:.4g}",
                 f"+/-{tol:g}", unit, source))
    return ok


def check_bool(name, ok, source=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)
    ROWS.append((("PASS" if ok else "FAIL"), name, "-", "-", "-", "", source))
    return ok


print("=" * 100)
print("V2 VALIDATION SUITE — computed vs published")
print("=" * 100)

# ---- A. spectra ------------------------------------------------------
am = get_spectrum("AM1.5G")
check("A1 AM1.5G total irradiance", am.total_irradiance_mW_cm2(), 100.04, 0.10,
      "mW/cm2", "ASTM G173-03, doi:10.1520/G0173-03R20")
eg, pce = optimal_bandgap(am)
check("A2 AM1.5G optimal bandgap", eg, 1.34, 0.06, "eV", "Shockley-Queisser 1961")
check("A3 AM1.5G detailed-balance limit", pce, 33.7, 1.2, "%", "Shockley-Queisser 1961")
check("A4 AM1.5G Voc at 1.34 eV", am.sq_limit(1.34)["Voc"], 1.08, 0.05, "V",
      "Shockley-Queisser construction")
check("A5 AM0 solar constant", get_spectrum("AM0 (space)").total_irradiance_mW_cm2(),
      136.61, 0.5, "mW/cm2", "ASTM E490-00a")

led = get_spectrum("White LED 4000K", lux=1000)
check("A6 white LED efficacy of radiation", led.luminous_efficacy(), 357.0, 40.0,
      "lm/W", "pc-white LED, CRI>=80 typical 300-380")
check("A7 1000 lx -> irradiance", led.total_irradiance_mW_cm2(), 0.28, 0.08,
      "mW/cm2", "Indoor PV reviews, doi:10.1039/D0TA06950G")
eg_in, pce_in = optimal_bandgap(led)
check("A8 indoor optimal bandgap", eg_in, 1.89, 0.10, "eV",
      "Xue et al. 2020, doi:10.1039/C9TA11894B (1.82-1.96 eV)")
check("A9 indoor limiting PCE", pce_in, 54.0, 6.0, "%",
      "Xue et al. 2020 (51-57%)")
check_bool("A10 wide gap beats silicon indoors",
           led.sq_limit(1.90)["PCE"] > led.sq_limit(1.12)["PCE"] + 15,
           "Indoor PV reviews")

# ---- B. identifiability / experiment design --------------------------
p = DeviceParams()
er1 = elasticity_matrix(p, ["light_jv"])
check_bool("B1 light J-V is rank deficient", er1.n_identifiable < len(er1.par_names),
           "This project's identifiability paper")
check("B2 permittivity invisible to light J-V",
      er1.scores[er1.par_names.index("eps_r")], 0.0, 1e-6, "", "same")
er2 = elasticity_matrix(p, ["light_jv", "dark_jv"])
gain = er2.scores[er2.par_names.index("Nt")] / max(er1.scores[er1.par_names.index("Nt")], 1e-12)
check_bool(f"B3 dark curve lifts trap-density sensitivity ({gain:.1f}x)", gain > 3.0,
           "identifiability paper Section 4.1")
er3 = elasticity_matrix(p, ["light_jv", "dark_jv", "eqe", "cv"])
check_bool("B4 C-V makes permittivity identifiable",
           er3.scores[er3.par_names.index("eps_r")] > 0.1, "Sze & Ng (2007)")
recs = recommend_next(p, ["light_jv"])
check_bool("B5 recommendations ordered by gain/hour",
           [r.gain_per_hour for r in recs] == sorted([r.gain_per_hour for r in recs],
                                                     reverse=True),
           "Atkinson & Donev (1992)")
u1 = {r["parameter"]: r["rel_sigma_pct"] for r in parameter_uncertainty(p, ["light_jv"])}
u2 = {r["parameter"]: r["rel_sigma_pct"]
      for r in parameter_uncertainty(p, ["light_jv", "dark_jv", "eqe", "cv"])}
check_bool("B6 Cramer-Rao bound tightens with more data", u2["Eg"] < u1["Eg"],
           "Cramer-Rao")

# ---- C. degradation --------------------------------------------------
dp = DegradationParams()
mild = lifetime_metrics(ISOS["ISOS-D-1"], dp)["T80_h"]
harsh = lifetime_metrics(ISOS["ISOS-D-3"], dp)["T80_h"]
check_bool("C1 damp heat is harsher than ambient storage", harsh < mild,
           "Khenkin et al. 2020, doi:10.1038/s41560-019-0529-5")
Ea_true, k = 0.80, 8.617333262e-5
Ts = np.array([85.0, 75.0, 65.0, 55.0])
t80 = 500.0 * np.exp(Ea_true * (1 / (k * (Ts + 273.15)) - 1 / (k * 358.15)))
fit = fit_arrhenius(Ts.tolist(), t80.tolist())
check("C2 Arrhenius recovers known Ea", fit["Ea_eV"], Ea_true, 0.01, "eV",
      "synthetic ground truth")
check("C3 Arrhenius fit quality", fit["r2"], 1.0, 0.001, "", "synthetic")
check_bool("C4 two-point fit flagged as exactly determined",
           fit_arrhenius([85, 65], [500, 2200])["exactly_determined"], "statistics")

# ---- D. bifacial / yield --------------------------------------------
g = [bifacial_gain(ModuleConfig(albedo=a))["bifacial_gain_pct"]
     for a in (0.1, 0.25, 0.5, 0.75)]
check_bool("D1 bifacial gain monotone in albedo", g == sorted(g),
           "Duffie & Beckman (2013)")
check("D2 bifacial gain on grass (rho=0.25)", g[1], 15.0, 10.0, "%",
      "typical published bifacial gains 5-30%")
cfg = ModuleConfig(albedo=0.25)
des = annual_energy(26.7, -0.195, cfg, SITE_LIBRARY["Hot desert (Karachi-like)"])
nor = annual_energy(26.7, -0.195, cfg, SITE_LIBRARY["High-latitude"])
check_bool("D3 desert out-yields high latitude",
           des["specific_yield_kWh_kWp"] > nor["specific_yield_kWh_kWp"], "physics")
check_bool("D4 specific yield in plausible band",
           800 < des["specific_yield_kWh_kWp"] < 2600, "field data")
check_bool("D5 desert runs hotter", des["mean_cell_T_C"] > nor["mean_cell_T_C"],
           "Skoplaki & Palyvos 2009")

# ---- D6-D9. calibrated & cited models --------------------------------
from physics.observables import CAL_RESIDUAL, light_jv
from physics.device import simulate_iv_curve
from physics.materials import PEROVSKITE_DB, HTL_DB, ETL_DB
from physics.bifacial import martin_ruiz_iam, ground_view_factor

errs = []
for d_ in (300, 500, 700, 900):
    for nt_ in (1e14, 1e15, 1e16):
        f_ = simulate_iv_curve(HTL_DB["Spiro-OMeTAD"], PEROVSKITE_DB["MAPbI3"],
                               ETL_DB["SnO2"], 150, d_, 50, nt_, 300, mode="fast")
        r_ = light_jv(DeviceParams(Eg=1.55, d=float(d_), Nt=nt_))
        errs.append(abs(r_["Jsc"] / f_["Jsc"] - 1) * 100)
check("D6 reduced model Jsc vs exact solver", float(np.mean(errs)), 0.0, 12.0, "%",
      "calibrated; scripts/calibrate_observables.py")
check("D7 Martin-Ruiz IAM at normal incidence", float(martin_ruiz_iam(0.0)), 1.0,
      1e-9, "", "Martin & Ruiz 2001, doi:10.1016/S0927-0248(00)00408-6")
check("D8 Martin-Ruiz IAM at grazing incidence", float(martin_ruiz_iam(90.0)), 0.0,
      1e-9, "", "same")
r_ang = annual_energy(26.7, -0.195, ModuleConfig(albedo=0.25),
                      SITE_LIBRARY["Hot desert (Karachi-like)"])
check("D9 annual angular loss", r_ang["loss_breakdown"]["angular"] * 100, 3.0, 2.0,
      "%", "Martin & Ruiz: published band 1-5%")
check("D10 performance ratio", r_ang["performance_ratio"], 0.80, 0.06, "",
      "utility-scale field PR typically 0.75-0.85")
check_bool("D11 view factor rises with mounting height",
           ground_view_factor(ModuleConfig(height_m=3.0)) >
           ground_view_factor(ModuleConfig(height_m=0.3)),
           "Marion et al. 2017, NREL/CP-5J00-67847")

# ---- E. reporting guards --------------------------------------------
check_bool("E1 super-limit efficiency rejected",
           thermodynamic_guard(45.0, 1.60) is not None,
           "Saidarsan et al. 2025, doi:10.1016/j.solmat.2024.113230")
check_bool("E2 physical efficiency accepted", thermodynamic_guard(22.0, 1.60) is None,
           "same")

# ---- report ----------------------------------------------------------
print(f"{'':<5}{'check':<48}{'got':>10}{'expected':>10}{'tol':>10}  source")
print("-" * 100)
for st, nm, got, exp, tol, unit, src in ROWS:
    print(f"{st:<5}{nm:<48}{got:>10}{exp:>10}{tol:>10}  {src[:38]}")
print("-" * 100)
print(f"{PASS} passed, {FAIL} failed  ({100*PASS/max(PASS+FAIL,1):.0f}%)")
sys.exit(1 if FAIL else 0)
