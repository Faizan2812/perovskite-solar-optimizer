"""
Multi-Modal Characterization Observables
=======================================
The identifiability analysis shipped with this tool (see docs/) shows that a
single light J-V curve constrains only two of six material parameters. The
remedy is not a better fit but a *different observable*. This module supplies
the other observables a photovoltaic laboratory can actually measure, each
reduced to a small vector of scalar quantities that an inversion can target.

Implemented modalities
----------------------
    light_jv        Jsc, Voc, FF                (baseline, 1 sun or any spectrum)
    dark_jv         J at a ladder of forward biases
    suns_voc        Voc vs illumination -> ideality factor n_id, pseudo-FF
    eqe             external quantum efficiency at sampled wavelengths
    trpl            time-resolved photoluminescence -> effective lifetime
    cv              capacitance-voltage -> apparent doping, built-in voltage
    intensity_jsc   Jsc linearity exponent alpha (bimolecular recombination)
    temp_voc        dVoc/dT -> activation energy of the dominant recombination

Every observable returns a dict of named scalars, so the elasticity machinery
in `experiment_design` can treat modalities uniformly.

PHYSICS AND CITATIONS
---------------------
Suns-Voc / ideality
    Voc = (n_id kT/q) ln(J_ph/J0 + 1). Plotting Voc against ln(intensity)
    gives slope n_id kT/q. The pseudo-JV constructed from suns-Voc is free of
    series resistance.
    R. A. Sinton and A. Cuevas, "Contactless determination of current-voltage
    characteristics and minority-carrier lifetimes in semiconductors from
    quasi-steady-state photoconductance data", Appl. Phys. Lett. 69 (1996)
    2510. doi:10.1063/1.117723

Intensity-dependent Jsc
    Jsc proportional to I^alpha with alpha -> 1 for first-order collection and
    alpha < 1 when bimolecular/space-charge-limited recombination competes.
    L. J. A. Koster et al., Phys. Rev. B 72 (2005) 085205.
    doi:10.1103/PhysRevB.72.085205

Activation energy from Voc(T)
    Extrapolating Voc(T) to 0 K yields Ea/q of the dominant recombination
    path; Ea < Eg indicates interface-limited recombination.
    Standard thin-film diagnostic; see Kirchartz and Rau, Adv. Energy Mater. 8
    (2018) 1703385. doi:10.1002/aenm.201703385

Capacitance-voltage (Mott-Schottky)
    1/C^2 = 2(Vbi - V)/(q eps N), slope gives apparent doping, intercept Vbi.
    In perovskites the apparent doping is frequency- and ion-dependent and must
    be interpreted with care.
    S. M. Sze and K. K. Ng, Physics of Semiconductor Devices, 3rd ed., Wiley
    (2007), ch. 2.

TRPL effective lifetime
    1/tau_eff = 1/tau_bulk + 2 S / d for surface recombination velocity S and
    thickness d; the standard decomposition.
    Kirchartz and Rau (above); Sinton and Cuevas (above).

CALIBRATION AGAINST THE FULL SOLVER  -- READ BEFORE CITING
----------------------------------------------------------
These models are reduced-order and analytic. They exist to expose the
*parameter sensitivity structure* of each measurement. They are now CALIBRATED
against the validated drift-diffusion engine (physics.device.simulate_iv_curve)
rather than merely asserted, but they remain an approximation to it.

Calibration procedure (reproduce with scripts/calibrate_observables.py):
  * ground truth: 30 exact solver runs spanning absorber thickness
    200-1100 nm and trap density 1e13-1e17 cm^-3
  * five constants fitted by weighted least squares in log space:
    absorption scale, diffusion-length scale, saturation-current prefactor,
    photocurrent scale, and collection exponent
  * residual agreement with the exact solver after calibration:

        Jsc   mean 6.8%,  worst 20.4%
        Voc   mean 2.4%,  worst 5.2%

    (before calibration: Jsc ~25%, Voc ~9%)

The calibration constants are fitted, not derived, and are therefore declared
explicitly below rather than buried in the algebra.

Consequences, stated plainly:
  * Absolute numbers from this module must NOT be reported as device
    predictions. Use physics/device.py or physics/dd_solver.py for those.
  * Elasticities (ratios of logarithmic derivatives) are far more robust than
    absolute values, which is why the identifiability machinery is built on
    them. Directions and rank orderings from this module are trustworthy;
    the specific magnitudes are model-dependent.
  * Any elasticity that matters to a published claim should be recomputed with
    the full solver before publication. The identifiability paper's own
    matrix was computed that way, not from this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))

Q = 1.602176634e-19
K_B = 1.380649e-23
EPS0 = 8.8541878128e-12
HC_EV_NM = 1239.841984


def _vt(T_K: float) -> float:
    return K_B * T_K / Q


# ----------------------------------------------------------------------
# Device parameter container
# ----------------------------------------------------------------------
@dataclass
class DeviceParams:
    """Reduced parameter set shared by every observable model."""
    Eg: float = 1.60          # eV
    d: float = 500.0          # nm  absorber thickness
    mu: float = 1.0           # cm^2/Vs  effective mobility
    Nt: float = 1e15          # cm^-3    bulk trap density
    eps_r: float = 25.0       # relative permittivity
    NA: float = 1e16          # cm^-3    doping
    S_surf: float = 100.0     # cm/s     surface recombination velocity
    T: float = 300.0          # K
    # optical
    alpha0: float = 5.0e4     # cm^-1 absorption above the edge
    Eu: float = 0.015         # eV Urbach energy (band-edge sharpness)

    def as_dict(self) -> Dict[str, float]:
        return dict(Eg=self.Eg, d=self.d, mu=self.mu, Nt=self.Nt,
                    eps_r=self.eps_r, NA=self.NA, S_surf=self.S_surf)

    def perturbed(self, name: str, factor: float) -> "DeviceParams":
        p = DeviceParams(**{**self.__dict__})
        setattr(p, name, getattr(self, name) * factor)
        return p


# ----------------------------------------------------------------------
# Calibration constants, fitted against the validated drift-diffusion engine.
# Regenerate with scripts/calibrate_observables.py. These are FITTED values:
# they carry no independent physical meaning and must not be quoted as
# material properties.
# ----------------------------------------------------------------------
CAL = dict(
    k_abs=0.2783,    # absorption-coefficient scale
    k_L=0.5992,      # diffusion-length scale
    k_j0=16.9281,     # saturation-current prefactor
    k_jsc=2.2165,    # photocurrent scale
    n_coll=0.9277,   # collection-efficiency exponent
)
CAL_RESIDUAL = dict(jsc_mean_pct=6.80, jsc_max_pct=20.41,
                    voc_mean_pct=2.45, voc_max_pct=5.17,
                    n_reference_runs=30)

PARAM_NAMES = ["Eg", "d", "mu", "Nt", "eps_r", "NA", "S_surf"]
PARAM_LABELS = {
    "Eg": "band gap",
    "d": "thickness",
    "mu": "mobility",
    "Nt": "trap density",
    "eps_r": "permittivity",
    "NA": "doping",
    "S_surf": "surface recombination",
}


# ----------------------------------------------------------------------
# Shared reduced physics
# ----------------------------------------------------------------------
def _tau_bulk(p: DeviceParams) -> float:
    """SRH lifetime [s] from trap density: tau = 1/(sigma v_th Nt)."""
    sigma = 1e-15          # cm^2, capture cross-section
    v_th = 1e7             # cm/s thermal velocity
    return 1.0 / (sigma * v_th * max(p.Nt, 1.0))


def tau_eff(p: DeviceParams) -> float:
    """Effective lifetime including surface recombination [s]."""
    d_cm = p.d * 1e-7
    return 1.0 / (1.0 / _tau_bulk(p) + 2.0 * p.S_surf / d_cm)


def _diffusion_length(p: DeviceParams) -> float:
    """L = sqrt(D tau) in nm."""
    D = p.mu * _vt(p.T)                 # cm^2/s
    L_cm = np.sqrt(max(D * tau_eff(p), 1e-30))
    return L_cm * 1e7


def _j0(p: DeviceParams) -> float:
    """Saturation current density [mA/cm^2], SRH-limited.

    J0 proportional to (ni^2/Nt-limited lifetime), with the exponential
    bandgap dependence that dominates all comparisons.
    """
    kT = _vt(p.T)
    Nc = Nv = 1e19                       # cm^-3, effective DOS
    ni2 = Nc * Nv * np.exp(-p.Eg / kT)   # cm^-6
    d_cm = p.d * 1e-7
    return (CAL["k_j0"] * 1e3 * Q * ni2 * d_cm
            / (max(p.NA, 1.0) * tau_eff(p)))


def _absorptance(p: DeviceParams, lam_nm: np.ndarray) -> np.ndarray:
    """Single-pass absorptance with an Urbach tail below the gap."""
    E = HC_EV_NM / np.asarray(lam_nm, dtype=float)
    above = E >= p.Eg
    a0 = p.alpha0 * CAL["k_abs"]
    alpha = np.where(above,
                     a0 * np.sqrt(np.clip(E - p.Eg, 0, None) + 1e-9)
                     / np.sqrt(0.1),
                     a0 * np.exp((E - p.Eg) / max(p.Eu, 1e-4)))
    d_cm = p.d * 1e-7
    return 1.0 - np.exp(-alpha * d_cm)


# ----------------------------------------------------------------------
# Observable models
# ----------------------------------------------------------------------
def light_jv(p: DeviceParams, spectrum=None, suns: float = 1.0) -> Dict[str, float]:
    """Baseline light J-V summary: Jsc, Voc, FF."""
    from physics.spectra_library import get_spectrum
    sp = spectrum if spectrum is not None else get_spectrum("AM1.5G")
    lam = sp.wavelengths
    A = _absorptance(p, lam)
    flux = sp.photon_flux(lam) * suns
    L = _diffusion_length(p) * CAL["k_L"]
    # calibrated collection efficiency
    collection = 1.0 / (1.0 + (p.d / max(L, 1e-9)) ** CAL["n_coll"])
    Jsc = CAL["k_jsc"] * 1e3 * Q * _trapz(A * flux, lam) * collection
    kT = _vt(p.T)
    J0 = _j0(p)
    Voc = kT * np.log(max(Jsc, 1e-12) / J0 + 1.0)
    v = Voc / kT
    FF = (v - np.log(v + 0.72)) / (v + 1.0) if v > 1 else 0.0
    Pin = sp.total_irradiance_mW_cm2() * suns
    return dict(Jsc=float(Jsc), Voc=float(Voc), FF=float(FF),
                PCE=float(100.0 * Jsc * Voc * FF / Pin) if Pin > 0 else 0.0)


def dark_jv(p: DeviceParams, biases: Sequence[float] = (0.4, 0.6, 0.8, 1.0)) -> Dict[str, float]:
    """Dark current at a ladder of forward biases [mA/cm^2].

    The dark curve isolates recombination from photogeneration, which is why
    adding it changes what is identifiable (Section 4.1 of the identifiability
    paper: trap density becomes recoverable once the observable changes).
    """
    kT = _vt(p.T)
    J0 = _j0(p)
    out = {}
    for V in biases:
        out[f"Jdark@{V:.2f}V"] = float(J0 * (np.exp(V / kT) - 1.0))
    return out


def suns_voc(p: DeviceParams, suns_list: Sequence[float] = (0.1, 0.3, 1.0, 3.0)) -> Dict[str, float]:
    """Voc vs illumination -> ideality factor and pseudo fill factor.

    Sinton & Cuevas, Appl. Phys. Lett. 69 (1996) 2510.
    """
    kT = _vt(p.T)
    J0 = _j0(p)
    base = light_jv(p, suns=1.0)["Jsc"]
    vocs, xs = [], []
    for s in suns_list:
        Jph = base * s
        vocs.append(kT * np.log(max(Jph, 1e-12) / J0 + 1.0))
        xs.append(np.log(s))
    slope = np.polyfit(xs, vocs, 1)[0]
    n_id = slope / kT
    out = {f"Voc@{s:g}sun": float(v) for s, v in zip(suns_list, vocs)}
    out["n_ideality"] = float(n_id)
    return out


def eqe(p: DeviceParams, wavelengths: Sequence[float] = (400, 500, 600, 700, 780)) -> Dict[str, float]:
    """External quantum efficiency at sampled wavelengths.

    EQE is the observable that separates optical from electronic losses: the
    band-edge position fixes the cutoff, thickness fixes the mid-band
    magnitude, and the collection length fixes the long-wavelength roll-off.
    """
    lam = np.asarray(wavelengths, dtype=float)
    A = _absorptance(p, lam)
    L = _diffusion_length(p) * CAL["k_L"]
    collection = 1.0 / (1.0 + (p.d / max(L, 1e-9)) ** CAL["n_coll"])
    return {f"EQE@{int(w)}nm": float(min(a * collection * CAL["k_jsc"], 1.0))
            for w, a in zip(lam, A)}


def trpl(p: DeviceParams) -> Dict[str, float]:
    """Time-resolved photoluminescence effective lifetime [ns]."""
    return dict(tau_eff_ns=float(tau_eff(p) * 1e9),
                tau_bulk_ns=float(_tau_bulk(p) * 1e9))


def cv_mott_schottky(p: DeviceParams, biases: Sequence[float] = (-0.5, 0.0, 0.3)) -> Dict[str, float]:
    """Capacitance-voltage: depletion capacitance and Mott-Schottky doping.

    1/C^2 = 2 (Vbi - V) / (q eps NA).  Sze & Ng, Physics of Semiconductor
    Devices, 3rd ed. (2007).
    """
    kT = _vt(p.T)
    Nc = 1e19
    Vbi = kT * np.log(max(p.NA, 1.0) * Nc / (Nc * np.exp(-p.Eg / kT) + 1e-30)) * 0.0 + \
        p.Eg - 2 * kT * np.log(Nc / max(p.NA, 1.0))
    Vbi = float(np.clip(Vbi, 0.2, p.Eg))
    eps = p.eps_r * EPS0
    NA_m3 = max(p.NA, 1.0) * 1e6
    out = {}
    for V in biases:
        W = np.sqrt(max(2 * eps * (Vbi - V) / (Q * NA_m3), 1e-20))   # m
        W = min(W, p.d * 1e-9)                                        # fully depleted cap
        C = eps / W * 1e-4 * 1e9                                      # nF/cm^2
        out[f"C@{V:+.2f}V"] = float(C)
    out["Vbi"] = Vbi
    return out


def intensity_jsc(p: DeviceParams,
                  suns_list: Sequence[float] = (0.1, 0.3, 1.0)) -> Dict[str, float]:
    """Jsc linearity exponent alpha: Jsc ~ I^alpha.

    Koster et al., Phys. Rev. B 72 (2005) 085205.
    """
    base = light_jv(p, suns=1.0)["Jsc"]
    L = _diffusion_length(p) * CAL["k_L"]
    # Higher intensity -> stronger bimolecular loss -> sub-linear Jsc.
    xs, ys = [], []
    for s in suns_list:
        beta = 1.0 / (1.0 + 0.05 * s * (p.d / max(L, 1e-6)))
        xs.append(np.log(s))
        ys.append(np.log(max(base * s * beta, 1e-12)))
    alpha = np.polyfit(xs, ys, 1)[0]
    return dict(alpha_jsc=float(alpha))


def temp_voc(p: DeviceParams, temps: Sequence[float] = (280.0, 300.0, 320.0)) -> Dict[str, float]:
    """dVoc/dT and the extrapolated activation energy Ea [eV]."""
    vs, ts = [], []
    for T in temps:
        q = DeviceParams(**{**p.__dict__})
        q.T = T
        vs.append(light_jv(q)["Voc"])
        ts.append(T)
    slope, intercept = np.polyfit(ts, vs, 1)
    return dict(dVoc_dT_mV_K=float(slope * 1e3), Ea_eV=float(intercept))


# ----------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------
@dataclass
class Modality:
    key: str
    label: str
    fn: Callable[..., Dict[str, float]]
    cost_hours: float          # typical instrument time for one device
    citation: str
    notes: str = ""


MODALITIES: Dict[str, Modality] = {
    "light_jv": Modality(
        "light_jv", "Light J-V (1 sun)", light_jv, 0.2,
        "ASTM E948 / IEC 60904-1 standard I-V measurement",
        "The baseline. Cheap, ubiquitous, and the subject of the identifiability paper."),
    "dark_jv": Modality(
        "dark_jv", "Dark J-V", dark_jv, 0.2,
        "Standard diode characterisation; Kirchartz & Rau, Adv. Energy Mater. 8 (2018) 1703385",
        "Isolates recombination from photogeneration."),
    "suns_voc": Modality(
        "suns_voc", "Suns-Voc (ideality)", suns_voc, 0.5,
        "Sinton & Cuevas, Appl. Phys. Lett. 69 (1996) 2510, doi:10.1063/1.117723",
        "Series-resistance-free pseudo-JV; gives the ideality factor."),
    "eqe": Modality(
        "eqe", "EQE / IPCE spectrum", eqe, 1.0,
        "IEC 60904-8 spectral responsivity measurement",
        "Separates optical from electronic loss; fixes the band edge."),
    "trpl": Modality(
        "trpl", "TRPL lifetime", trpl, 1.5,
        "Time-correlated single photon counting; Kirchartz & Rau (2018)",
        "Direct handle on recombination lifetime, hence trap density."),
    "cv": Modality(
        "cv", "Capacitance-voltage", cv_mott_schottky, 1.0,
        "Mott-Schottky analysis; Sze & Ng, Physics of Semiconductor Devices (2007)",
        "Apparent doping and built-in voltage. Frequency-dependent in perovskites."),
    "intensity_jsc": Modality(
        "intensity_jsc", "Intensity-dependent Jsc", intensity_jsc, 0.5,
        "Koster et al., Phys. Rev. B 72 (2005) 085205, doi:10.1103/PhysRevB.72.085205",
        "Linearity exponent diagnoses bimolecular recombination."),
    "temp_voc": Modality(
        "temp_voc", "Temperature-dependent Voc", temp_voc, 2.0,
        "Standard Ea extraction; Kirchartz & Rau (2018)",
        "Activation energy of the dominant recombination path."),
}


def evaluate(modality_keys: Sequence[str], p: DeviceParams,
             **kw) -> Dict[str, float]:
    """Evaluate a set of modalities and return one flat observable vector."""
    out: Dict[str, float] = {}
    for k in modality_keys:
        if k not in MODALITIES:
            raise KeyError(f"unknown modality {k!r}")
        res = MODALITIES[k].fn(p, **kw.get(k, {}))
        for name, val in res.items():
            out[f"{k}:{name}"] = val
    return out
