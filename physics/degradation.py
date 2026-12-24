"""
Degradation and Operational Stability
=====================================
Stability, not efficiency, is the binding constraint on perovskite
commercialisation. This module provides ISOS-protocol-aware degradation
modelling with the same epistemic discipline as the rest of the tool: every
kinetic form is cited, every extrapolation is bounded, and the identifiability
question is asked of degradation parameters too.

ISOS PROTOCOLS
--------------
The consensus stability-testing and reporting protocols are:

    M. V. Khenkin et al., "Consensus statement for stability assessment and
    reporting for perovskite photovoltaics based on ISOS procedures",
    Nature Energy 5 (2020) 35-49. doi:10.1038/s41560-019-0529-5

Implemented protocol families (per that consensus):
    ISOS-D   dark storage        (D-1 ambient, D-2 85 C, D-3 85 C/85% RH)
    ISOS-L   light soaking       (L-1 25 C, L-2 65-85 C, L-3 65 C/50% RH)
    ISOS-T   thermal cycling     (T-1 to T-3, -40 to +85 C)
    ISOS-LC  light cycling       (diurnal)
    ISOS-O   outdoor             (O-1 to O-3)

Reported metrics follow the consensus: T80 (time to 80% of initial PCE), Ts80
(time to 80% of the *stabilised* value after burn-in), and the burn-in
fraction.

DEGRADATION KINETICS
--------------------
Three superposed channels, each with an Arrhenius temperature dependence and,
where appropriate, a humidity and illumination dependence:

  1. Burn-in (fast, saturating). Empirically a stretched exponential;
     attributed to reversible ion redistribution and shallow trap filling.
        P(t) = 1 - A_b (1 - exp(-(t/tau_b)^beta))

  2. Intrinsic linear-in-time defect accumulation, Arrhenius-activated:
        k_intr = k0 exp(-Ea / kT)

  3. Moisture-driven degradation, first order in relative humidity with a
     power-law acceleration exponent n (Peck's model, standard in reliability
     engineering):
        k_RH = k_RH0 (RH/RH_ref)^n exp(-Ea_RH / kT)

Acceleration-factor formalism (Arrhenius x Peck) is the standard reliability
construction used for PV module qualification:
    D. S. Peck, "Comprehensive model for humidity testing correlation",
    IEEE International Reliability Physics Symposium (1986) 44-50.
    doi:10.1109/IRPS.1986.362110

Photo-degradation scales with absorbed photon flux and is switched on only for
ISOS-L / -LC / -O protocols.

Ion migration activation energies for halide perovskites fall in the
0.1-0.6 eV range for iodide vacancies:
    C. Eames et al., "Ionic transport in hybrid lead iodide perovskite solar
    cells", Nat. Commun. 6 (2015) 7497. doi:10.1038/ncomms8497

Large-scale empirical stability statistics for context:
    Z. Zhang et al., "Big data driven perovskite solar cell stability
    analysis", Nat. Commun. 13 (2022) 7639. doi:10.1038/s41467-022-35400-4

HONEST LIMITS
-------------
This is a reduced-order kinetic model with cited functional forms, not a
first-principles degradation simulator. It is calibrated by the user against
their own measured decay curves; the fitted parameters carry confidence
intervals and an identifiability verdict, because a two-point Arrhenius fit
determines Ea far less well than most papers imply.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

K_B_EV = 8.617333262e-5     # eV/K


# ----------------------------------------------------------------------
@dataclass
class ISOSProtocol:
    key: str
    label: str
    T_C: float
    RH_pct: float
    illumination_suns: float
    cycling: bool
    citation: str = ("Khenkin et al., Nat. Energy 5 (2020) 35, "
                     "doi:10.1038/s41560-019-0529-5")


ISOS: Dict[str, ISOSProtocol] = {
    "ISOS-D-1": ISOSProtocol("ISOS-D-1", "Dark storage, ambient", 25, 50, 0.0, False),
    "ISOS-D-2": ISOSProtocol("ISOS-D-2", "Dark storage, 65 C", 65, 50, 0.0, False),
    "ISOS-D-3": ISOSProtocol("ISOS-D-3", "Damp heat 85 C / 85% RH", 85, 85, 0.0, False),
    "ISOS-L-1": ISOSProtocol("ISOS-L-1", "Light soak, 25 C", 25, 50, 1.0, False),
    "ISOS-L-2": ISOSProtocol("ISOS-L-2", "Light soak, 65 C", 65, 50, 1.0, False),
    "ISOS-L-3": ISOSProtocol("ISOS-L-3", "Light soak, 65 C / 50% RH", 65, 50, 1.0, False),
    "ISOS-T-1": ISOSProtocol("ISOS-T-1", "Thermal cycling -40/+85 C", 62, 50, 0.0, True),
    "ISOS-LC-1": ISOSProtocol("ISOS-LC-1", "Light cycling (diurnal)", 45, 50, 0.5, True),
    "ISOS-O-1": ISOSProtocol("ISOS-O-1", "Outdoor, real weather", 35, 60, 0.6, True),
}


@dataclass
class DegradationParams:
    """Kinetic parameters. Defaults are order-of-magnitude placeholders for
    an encapsulated triple-cation device; calibrate against your own data."""
    # burn-in
    A_burnin: float = 0.08        # fraction lost in burn-in
    tau_burnin_h: float = 40.0
    beta: float = 0.6             # stretch exponent
    # intrinsic thermal
    k0_intr: float = 4.0e6        # 1/h prefactor
    Ea_intr: float = 0.85         # eV
    # moisture (Peck)
    k0_RH: float = 2.0e5          # 1/h at RH_ref
    Ea_RH: float = 0.60           # eV
    RH_ref: float = 85.0          # %
    n_peck: float = 2.7           # humidity exponent
    # photo
    k0_photo: float = 1.2e-4      # 1/h per sun at 300 K
    Ea_photo: float = 0.30        # eV (ion-migration-like)
    # cycling
    per_cycle_loss: float = 2.0e-4  # fractional loss per thermal cycle
    cycles_per_day: float = 1.0

    def rates(self, T_C: float, RH: float, suns: float) -> Dict[str, float]:
        T = T_C + 273.15
        kT = K_B_EV * T
        k_intr = self.k0_intr * np.exp(-self.Ea_intr / kT)
        k_rh = (self.k0_RH * (max(RH, 0.0) / self.RH_ref) ** self.n_peck
                * np.exp(-self.Ea_RH / kT)) if RH > 0 else 0.0
        k_ph = (self.k0_photo * suns * np.exp(-self.Ea_photo / kT)
                / np.exp(-self.Ea_photo / (K_B_EV * 300.0))) if suns > 0 else 0.0
        return dict(intrinsic=float(k_intr), moisture=float(k_rh), photo=float(k_ph))


# ----------------------------------------------------------------------
def degradation_curve(protocol: ISOSProtocol,
                      params: DegradationParams,
                      hours: np.ndarray) -> Dict[str, np.ndarray]:
    """Normalised performance P(t)/P(0) under an ISOS protocol."""
    t = np.asarray(hours, dtype=float)
    r = params.rates(protocol.T_C, protocol.RH_pct, protocol.illumination_suns)
    k_total = r["intrinsic"] + r["moisture"] + r["photo"]

    burn = params.A_burnin * (1.0 - np.exp(-((t / params.tau_burnin_h) ** params.beta)))
    linear = k_total * t
    cyc = 0.0
    if protocol.cycling:
        cyc = params.per_cycle_loss * params.cycles_per_day * (t / 24.0)

    P = (1.0 - burn) * np.exp(-(linear + cyc))
    return dict(t=t, P=np.clip(P, 0.0, 1.0), burnin=burn,
                k_total=k_total, components=r)


def _crossing(t: np.ndarray, P: np.ndarray, level: float) -> float:
    idx = np.where(P <= level)[0]
    if idx.size == 0:
        return float("nan")
    i = idx[0]
    if i == 0:
        return float(t[0])
    t0, t1, p0, p1 = t[i - 1], t[i], P[i - 1], P[i]
    return float(t0 + (level - p0) * (t1 - t0) / (p1 - p0)) if p1 != p0 else float(t1)


def lifetime_metrics(protocol: ISOSProtocol, params: DegradationParams,
                     max_hours: float = 200000.0, n: int = 40000) -> Dict[str, float]:
    """T80, Ts80 and burn-in fraction per the ISOS consensus definitions."""
    t = np.linspace(0.0, max_hours, n)
    c = degradation_curve(protocol, params, t)
    P = c["P"]
    T80 = _crossing(t, P, 0.80)

    # Stabilised reference: value after burn-in has saturated (5 tau_burnin)
    t_stab = min(5.0 * params.tau_burnin_h, max_hours * 0.1)
    P_stab = float(np.interp(t_stab, t, P))
    Ts80 = _crossing(t, P / P_stab if P_stab > 0 else P, 0.80)
    return dict(T80_h=T80, T80_years=T80 / 8766.0 if np.isfinite(T80) else float("nan"),
                Ts80_h=Ts80, Ts80_years=Ts80 / 8766.0 if np.isfinite(Ts80) else float("nan"),
                burnin_fraction=float(params.A_burnin),
                P_stabilised=P_stab, k_total_per_h=c["k_total"],
                components=c["components"])


# ----------------------------------------------------------------------
def acceleration_factor(params: DegradationParams,
                        stress: Tuple[float, float],
                        use: Tuple[float, float] = (35.0, 60.0)) -> Dict[str, float]:
    """Arrhenius x Peck acceleration factor between a stress and a use condition.

    stress/use are (T_C, RH_pct). Peck, IRPS (1986).
    """
    Ts, RHs = stress
    Tu, RHu = use
    kTs = K_B_EV * (Ts + 273.15)
    kTu = K_B_EV * (Tu + 273.15)
    AF_T = np.exp(params.Ea_RH / kTu - params.Ea_RH / kTs)
    AF_RH = (max(RHs, 1e-6) / max(RHu, 1e-6)) ** params.n_peck
    return dict(AF_thermal=float(AF_T), AF_humidity=float(AF_RH),
                AF_total=float(AF_T * AF_RH),
                note="Arrhenius x Peck; valid only if the same mechanism dominates "
                     "at both conditions, which must be verified independently.")


def fit_arrhenius(temps_C: Sequence[float], t80_hours: Sequence[float]
                  ) -> Dict[str, object]:
    """Fit Ea from measured T80 at several temperatures, with uncertainty.

    Reports the standard error on Ea and, when only two temperatures are
    supplied, states plainly that the fit is exactly determined and carries no
    residual information about model adequacy.
    """
    T = np.asarray(temps_C, dtype=float) + 273.15
    y = np.log(np.asarray(t80_hours, dtype=float))
    x = 1.0 / (K_B_EV * T)
    n = len(T)
    if n < 2:
        raise ValueError("need at least two temperatures")
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    Ea, lnA = float(coef[0]), float(coef[1])
    resid = y - A @ coef
    dof = n - 2
    if dof > 0:
        s2 = float(resid @ resid) / dof
        cov = s2 * np.linalg.inv(A.T @ A)
        se_Ea = float(np.sqrt(cov[0, 0]))
        r2 = 1.0 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())
    else:
        se_Ea, r2 = float("nan"), float("nan")
    return dict(Ea_eV=Ea, se_Ea_eV=se_Ea, lnA=lnA, r2=r2, n_points=n,
                exactly_determined=(dof == 0),
                warning=("Two temperatures give an exactly determined fit: Ea is "
                         "reproduced with zero residual by construction, so the fit "
                         "carries no evidence that the Arrhenius form is correct. "
                         "Use three or more."
                         if dof == 0 else ""))


def project_lifetime(Ea_eV: float, t80_ref_h: float, T_ref_C: float,
                     T_target_C: float, se_Ea_eV: float = 0.0
                     ) -> Dict[str, float]:
    """Arrhenius projection of T80 to a target temperature, with an interval
    propagated from the uncertainty in Ea, and an extrapolation warning."""
    kTr = K_B_EV * (T_ref_C + 273.15)
    kTt = K_B_EV * (T_target_C + 273.15)
    expo = Ea_eV * (1.0 / kTt - 1.0 / kTr)
    t80 = t80_ref_h * np.exp(expo)
    d_expo = abs(1.0 / kTt - 1.0 / kTr) * se_Ea_eV
    lo, hi = t80 * np.exp(-d_expo), t80 * np.exp(d_expo)
    gap = T_ref_C - T_target_C
    return dict(t80_h=float(t80), t80_years=float(t80 / 8766.0),
                lo_years=float(lo / 8766.0), hi_years=float(hi / 8766.0),
                extrapolation_gap_C=float(gap),
                warning=("Extrapolating more than 30 C below the lowest stress "
                         "temperature is not supported by the data; treat as an "
                         "order-of-magnitude estimate."
                         if gap > 30 else ""))


# ----------------------------------------------------------------------
def degradation_identifiability(params: DegradationParams,
                                protocol: ISOSProtocol,
                                sample_hours: Sequence[float] = (100, 300, 600, 1000),
                                rel_step: float = 0.05,
                                noise: float = 0.01) -> List[Dict[str, object]]:
    """Which degradation parameters does an ISOS run actually determine?

    The same elasticity construction as the device-parameter analysis, applied
    to the kinetic parameters. The usual finding is that a single isothermal
    decay curve cannot separate the burn-in amplitude from the intrinsic rate,
    which is why multi-temperature campaigns matter.
    """
    names = ["A_burnin", "tau_burnin_h", "k0_intr", "Ea_intr", "k0_RH", "Ea_RH",
             "k0_photo", "Ea_photo"]
    t = np.asarray(sample_hours, dtype=float)

    def obs(p: DegradationParams) -> np.ndarray:
        return degradation_curve(protocol, p, t)["P"]

    base = obs(params)
    S = np.zeros((len(t), len(names)))
    for j, nm in enumerate(names):
        v = getattr(params, nm)
        if v == 0:
            continue
        up = DegradationParams(**{**params.__dict__}); setattr(up, nm, v * np.exp(rel_step))
        dn = DegradationParams(**{**params.__dict__}); setattr(dn, nm, v * np.exp(-rel_step))
        a, b = obs(up), obs(dn)
        S[:, j] = (np.log(np.clip(a, 1e-12, None)) - np.log(np.clip(b, 1e-12, None))) / (2 * rel_step)

    scores = np.linalg.norm(S, axis=0)
    F = S.T @ S / noise ** 2
    Fr = F + 1e-12 * np.eye(len(names)) * max(np.trace(F) / len(names), 1e-30)
    try:
        rel_sigma = np.sqrt(np.clip(np.diag(np.linalg.inv(Fr)), 0, None))
    except np.linalg.LinAlgError:
        rel_sigma = np.full(len(names), np.inf)

    rows = []
    for j, nm in enumerate(names):
        rs = float(rel_sigma[j])
        rows.append(dict(parameter=nm, score=float(scores[j]),
                         rel_sigma_pct=100.0 * rs if np.isfinite(rs) else float("inf"),
                         identifiable=bool(np.isfinite(rs) and rs < 0.5 and scores[j] > 1e-3)))
    return sorted(rows, key=lambda r: r["rel_sigma_pct"])
