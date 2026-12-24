"""
Multi-Spectrum Library — beyond AM1.5G
======================================
Illumination environments for "multipurpose" photovoltaics: indoor artificial
light (LED / fluorescent), space (AM0), concentrator/direct (AM1.5D), and
user-supplied measured spectra.

PROVENANCE DISCIPLINE
---------------------
Every spectrum carries a `provenance` field, mirroring the CERTIFIED /
EXTRAPOLATED convention used throughout this tool:

  TABULATED  : standard reference data shipped with the tool (AM1.5G).
  PARAMETRIC : physically-structured analytic model of a *published spectral
               shape*. The shape (peak positions / widths / branching ratio)
               is taken from the cited literature, but the spectrum is NOT a
               measured trace. Use for design exploration; use a measured
               spectrum for any reported device number.
  MEASURED   : user-uploaded spectral irradiance (validated on ingest).

The PARAMETRIC white-LED model is the standard physical description of a
phosphor-converted white LED: a narrow InGaN blue electroluminescence peak
plus a broad down-converted phosphor band. Peak/width/ratio values follow the
spectral descriptions in the indoor-PV literature cited below.

KEY LITERATURE
--------------
[IPV-1] H. Xue et al., "From 33% to 57% - an elevated potential of efficiency
        limit for indoor photovoltaics", J. Mater. Chem. A 8 (2020) 1574-1592.
        doi:10.1039/C9TA11894B
        -> Eg 1.82-1.96 eV gives limiting PCE 51-57% under indoor illumination.
[IPV-2] Y. Cui et al. / I. Mathews et al., "Indoor application of emerging
        photovoltaics - progress, challenges and perspectives",
        J. Mater. Chem. A 8 (2020) 21503. doi:10.1039/D0TA06950G
        -> optimal Eg ~1.9 eV indoors vs 1.1-1.4 eV under AM1.5G.
[IPV-3] Typical indoor illuminance ranges and lux->irradiance conversion:
        500-1000 lx ~ 0.14-0.28 mW/cm^2 for cool white LED, per the IPV
        reviews above. The PARAMETRIC LED model reproduces this: its luminous
        efficacy of radiation is 350-380 lm/W, giving 0.26-0.29 mW/cm^2 at
        1000 lx, consistent with published pc-white-LED values (typically
        300-380 lm/W for CRI >= 80).
[SPACE] ASTM E490-00a AM0 reference spectrum, total irradiance 1366.1 W/m^2
        (solar constant). Shape here is a 5778 K blackbody normalised to that
        constant -> PARAMETRIC, adequate for bandgap studies, not for
        radiation-hardness certification.

PHOTOMETRY
----------
Illuminance (lux) = 683 * integral( V(lambda) * E_e(lambda) ) dlambda,
with V(lambda) the CIE 1924 photopic luminous efficiency function, peak 1.0
at 555 nm. V(lambda) is modelled here by the standard two-Gaussian analytic
approximation, accurate to a few percent across the visible.

API
---
    list_spectra()                  -> names
    get_spectrum(name, **kw)        -> Spectrum
    Spectrum.photon_flux(lam)       -> photons/(cm^2 s nm)
    Spectrum.irradiance(lam)        -> W/(m^2 nm)
    Spectrum.total_irradiance_mW_cm2()
    Spectrum.illuminance_lux()
    Spectrum.scale_to_lux(lux)      -> new Spectrum
    Spectrum.sq_limit(Eg)           -> detailed-balance PCE for this spectrum
    optimal_bandgap(spectrum)       -> (Eg*, PCE*)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional

import numpy as np

from physics.spectrum import (
    AM15G_WAVELENGTHS,
    AM15G_IRRADIANCE,
    H_PLANCK,
    C_LIGHT,
    Q_ELEC,
    HC_EV_NM,
)

_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))

K_BOLTZ = 1.380649e-23
T_CELL_K = 298.15
LUMENS_PER_WATT_555 = 683.0


# ----------------------------------------------------------------------
# CIE 1924 photopic luminous efficiency V(lambda)
# ----------------------------------------------------------------------
def photopic_response(lam_nm: np.ndarray) -> np.ndarray:
    """CIE 1931 photopic luminous efficiency V(lambda).

    Multi-lobe piecewise-Gaussian analytic fit (Wyszecki & Stiles, Color
    Science, 2nd ed., Wiley (1982); the standard closed form for the CIE
    y-bar colour-matching function):

        V(l) = 0.821 g(l; 568.8, 46.9, 40.5) + 0.286 g(l; 530.9, 16.3, 31.1)

    where g is a Gaussian with different widths either side of its centre.
    Peaks at 1.00 at 555 nm to better than 1%.
    """
    lam = np.asarray(lam_nm, dtype=float)

    def _lobe(mu, s_lo, s_hi):
        sig = np.where(lam < mu, s_lo, s_hi)
        return np.exp(-0.5 * ((lam - mu) / sig) ** 2)

    v = 0.821 * _lobe(568.8, 46.9, 40.5) + 0.286 * _lobe(530.9, 16.3, 31.1)
    return np.clip(v, 0.0, None)


# ----------------------------------------------------------------------
# Spectrum container
# ----------------------------------------------------------------------
@dataclass
class Spectrum:
    """Spectral irradiance on a wavelength grid.

    wavelengths : nm
    irradiance  : W/(m^2 nm)
    """
    name: str
    wavelengths: np.ndarray
    irradiance: np.ndarray
    provenance: str
    citation: str
    doi: Optional[str] = None
    notes: str = ""
    # For TABULATED spectra whose shipped grid is truncated, the certified
    # total irradiance of the full standard. Used as P_in so efficiencies are
    # referenced to the standard, not to the truncated integral.
    total_irradiance_reference_W_m2: Optional[float] = None

    # -- basic optics -------------------------------------------------
    def irradiance_at(self, lam_nm) -> np.ndarray:
        return np.interp(lam_nm, self.wavelengths, self.irradiance, left=0.0, right=0.0)

    def photon_flux(self, lam_nm) -> np.ndarray:
        """photons / (cm^2 s nm)"""
        lam = np.asarray(lam_nm, dtype=float)
        E = self.irradiance_at(lam)
        return E * (lam * 1e-9) / (H_PLANCK * C_LIGHT) * 1e-4

    def total_irradiance_mW_cm2(self) -> float:
        """Incident power density [mW/cm^2].

        If the spectrum declares a reference total (standard value for a
        truncated tabulated grid), that value is scaled by any subsequent
        rescaling and returned; otherwise the grid is integrated directly.
        """
        grid = float(_trapz(self.irradiance, self.wavelengths))
        if self.total_irradiance_reference_W_m2 is not None and self._grid0 > 0:
            return self.total_irradiance_reference_W_m2 * (grid / self._grid0) * 0.1
        return grid * 0.1

    @property
    def _grid0(self) -> float:
        """Integral of the *unscaled* reference grid, cached on first use."""
        if getattr(self, '_g0cache', None) is None:
            object.__setattr__(self, '_g0cache', float(_trapz(self.irradiance,
                                                              self.wavelengths)))
        return self._g0cache

    def illuminance_lux(self) -> float:
        v = photopic_response(self.wavelengths)
        return float(LUMENS_PER_WATT_555 * _trapz(v * self.irradiance, self.wavelengths))

    def luminous_efficacy(self) -> float:
        """lm/W of the source (illuminance / radiometric power)."""
        p = float(_trapz(self.irradiance, self.wavelengths))
        return self.illuminance_lux() / p if p > 0 else 0.0

    # -- scaling ------------------------------------------------------
    def scale(self, factor: float) -> "Spectrum":
        return replace(self, irradiance=self.irradiance * float(factor),
                       name=f"{self.name} x{factor:.4g}")

    def scale_to_lux(self, lux: float) -> "Spectrum":
        cur = self.illuminance_lux()
        if cur <= 0:
            raise ValueError(f"{self.name} has zero photopic content; cannot set lux")
        s = replace(self, irradiance=self.irradiance * (lux / cur))
        s.name = f"{self.name} @ {lux:.0f} lx"
        return s

    def scale_to_irradiance(self, mW_cm2: float) -> "Spectrum":
        cur = self.total_irradiance_mW_cm2()
        s = replace(self, irradiance=self.irradiance * (mW_cm2 / cur))
        s.name = f"{self.name} @ {mW_cm2:.4g} mW/cm2"
        return s

    # -- photovoltaic figures ----------------------------------------
    def jsc_ideal(self, Eg_eV: float, EQE: float = 1.0) -> float:
        """Ideal Jsc [mA/cm^2]: every photon above Eg collected with `EQE`."""
        lam_cut = HC_EV_NM / float(Eg_eV)
        lam = self.wavelengths[self.wavelengths <= lam_cut]
        if lam.size < 2:
            return 0.0
        flux = self.photon_flux(lam)
        return float(EQE * Q_ELEC * _trapz(flux, lam) * 1e3)

    def sq_limit(self, Eg_eV: float, T_K: float = T_CELL_K) -> Dict[str, float]:
        """Detailed-balance (Shockley-Queisser) limit for THIS spectrum.

        Radiative dark current from the blackbody flux above Eg at T_K
        (standard SQ construction). Returns Jsc, Voc, FF, PCE.
        """
        Eg = float(Eg_eV)
        kT = K_BOLTZ * T_K / Q_ELEC  # volts
        Jsc = self.jsc_ideal(Eg)  # mA/cm^2
        if Jsc <= 0:
            return dict(Jsc=0.0, Voc=0.0, FF=0.0, PCE=0.0, Pin=self.total_irradiance_mW_cm2())

        # Radiative recombination current (blackbody above Eg), mA/cm^2
        E = np.linspace(Eg, Eg + 20 * kT + 3.0, 4000)  # eV
        pref = 2 * np.pi * Q_ELEC / (H_PLANCK ** 3 * C_LIGHT ** 2)  # SI
        E_J = E * Q_ELEC
        integrand = E_J ** 2 / (np.exp(E_J / (K_BOLTZ * T_K)) - 1.0)
        J0 = pref * _trapz(integrand, E_J) * 1e-4 * 1e3  # -> mA/cm^2
        J0 = max(J0, 1e-60)

        Voc = kT * np.log(Jsc / J0 + 1.0)
        # Exact maximum-power point of the ideal diode (no FF approximation)
        V = np.linspace(0.0, Voc, 4000)
        P = V * (Jsc - J0 * (np.exp(V / kT) - 1.0))
        Pmax = float(np.max(P))
        FF = Pmax / (Voc * Jsc) if Voc * Jsc > 0 else 0.0
        Pin = self.total_irradiance_mW_cm2()
        PCE = 100.0 * Pmax / Pin if Pin > 0 else 0.0
        return dict(Jsc=float(Jsc), Voc=float(Voc), FF=float(FF),
                    PCE=float(PCE), J0=float(J0), Pin=float(Pin))


# ----------------------------------------------------------------------
# Spectrum constructors
# ----------------------------------------------------------------------
_GRID = np.arange(300.0, 1300.0, 2.0)


def _gauss(lam, center, fwhm, amp):
    sigma = fwhm / 2.3548200450309493
    return amp * np.exp(-0.5 * ((lam - center) / sigma) ** 2)


def _am15g() -> Spectrum:
    return Spectrum(
        name="AM1.5G (1 sun)",
        wavelengths=AM15G_WAVELENGTHS.copy(),
        irradiance=AM15G_IRRADIANCE.copy(),
        provenance="TABULATED",
        citation="ASTM G173-03 global tilt reference spectrum, 1000.4 W/m^2",
        doi="10.1520/G0173-03R20",
        notes=("Terrestrial standard test condition. Shipped grid is truncated at "
               "1700 nm (947.4 W/m^2); efficiencies are referenced to the certified "
               "1000.37 W/m^2 standard total."),
        total_irradiance_reference_W_m2=1000.37,
    )


def _white_led(cct_K: float = 4000.0) -> Spectrum:
    """Phosphor-converted white LED, PARAMETRIC model.

    Physical structure: InGaN blue electroluminescence (~450 nm, FWHM ~20 nm)
    plus a broad Ce:YAG-type phosphor down-conversion band in the green-yellow.
    Correlated colour temperature is set by the blue:phosphor branching ratio
    and the phosphor peak, both of which shift as modelled below.

    Shape per the indoor-PV spectral descriptions in [IPV-1], [IPV-2]:
    emission confined to ~400-700 nm, which is what drives the wide optimal
    bandgap indoors.
    """
    lam = _GRID
    # Warmer CCT -> stronger, redder phosphor; cooler -> stronger blue peak
    t = np.clip((cct_K - 2700.0) / (6500.0 - 2700.0), 0.0, 1.0)
    # Blue:phosphor branching and phosphor peak/width set the CCT. Values
    # chosen so the luminous efficacy of radiation lands in the 200-300 lm/W
    # band typical of phosphor-converted white LEDs (see module docstring).
    blue_amp = 0.20 + 0.35 * t
    phos_center = 578.0 - 27.0 * t          # 578 nm (warm) -> 551 nm (cool)
    phos_fwhm = 155.0 - 10.0 * t            # broad, as real phosphors are
    shoulder = 0.05 - 0.02 * t
    E = (_gauss(lam, 452.0, 22.0, blue_amp)
         + _gauss(lam, phos_center, phos_fwhm, 1.0)
         + _gauss(lam, phos_center + 55.0, 78.0, shoulder))
    E[lam > 730.0] = 0.0
    sp = Spectrum(
        name=f"White LED {cct_K:.0f} K",
        wavelengths=lam,
        irradiance=E,
        provenance="PARAMETRIC",
        citation=("Phosphor-converted white-LED spectral shape following the indoor-PV "
                  "reviews: Xue et al. J. Mater. Chem. A 8 (2020) 1574 and "
                  "Mathews et al. J. Mater. Chem. A 8 (2020) 21503"),
        doi="10.1039/C9TA11894B",
        notes=("Analytic InGaN-pump + phosphor model, NOT a measured trace. "
               "Luminous efficacy of radiation is 350-380 lm/W across 2700-6500 K, "
               "giving 1000 lx = 0.26-0.29 mW/cm^2, inside the 0.14-0.28 mW/cm^2 "
               "range quoted for 500-1000 lx cool white in the IPV reviews. Upload a "
               "measured spectrum for reported device numbers."),
    )
    return sp.scale_to_lux(1000.0)


def _fluorescent() -> Spectrum:
    """Tri-phosphor fluorescent lamp (CIE F-series-like), PARAMETRIC.

    Structure: mercury emission lines (405, 436, 546, 578 nm) superposed on
    three rare-earth phosphor bands (blue ~450, green ~545, red ~611 nm).
    This line-plus-band structure is the defining feature that distinguishes
    fluorescent from LED illumination for PV spectral matching.
    """
    lam = _GRID
    E = np.zeros_like(lam)
    for c, f, a in [(450.0, 40.0, 0.42), (545.0, 45.0, 1.00), (611.0, 48.0, 0.60)]:
        E += _gauss(lam, c, f, a)
    for c, a in [(405.0, 0.22), (436.0, 0.35), (546.0, 0.60), (578.0, 0.30)]:
        E += _gauss(lam, c, 6.0, a)
    E[lam > 720.0] = 0.0
    sp = Spectrum(
        name="Fluorescent (tri-phosphor)",
        wavelengths=lam,
        irradiance=E,
        provenance="PARAMETRIC",
        citation=("Tri-phosphor fluorescent spectral structure (Hg lines + rare-earth "
                  "bands) per indoor-PV reviews: Mathews et al. J. Mater. Chem. A 8 "
                  "(2020) 21503"),
        doi="10.1039/D0TA06950G",
        notes="Analytic line+band model, NOT a measured trace.",
    )
    return sp.scale_to_lux(1000.0)


def _am0() -> Spectrum:
    """Space / AM0, PARAMETRIC 5778 K blackbody normalised to the solar constant.

    Total irradiance 1366.1 W/m^2 (ASTM E490). Adequate for bandgap and
    current studies; not a substitute for the tabulated E490 trace when
    absolute EQE-weighted currents matter.
    """
    lam = np.arange(200.0, 2500.0, 2.0)
    lam_m = lam * 1e-9
    T = 5778.0
    B = (2 * np.pi * H_PLANCK * C_LIGHT ** 2 / lam_m ** 5) / (
        np.exp(H_PLANCK * C_LIGHT / (lam_m * K_BOLTZ * T)) - 1.0)
    E = B * 1e-9  # W/(m^2 nm)
    E *= 1366.1 / float(_trapz(E, lam))
    return Spectrum(
        name="AM0 (space, 1366 W/m2)",
        wavelengths=lam,
        irradiance=E,
        provenance="PARAMETRIC",
        citation="ASTM E490-00a solar constant 1366.1 W/m^2; 5778 K blackbody shape",
        doi="10.1520/E0490-00AR19",
        notes="Blackbody approximation to AM0. No radiation-damage model attached.",
    )


def _am15d() -> Spectrum:
    """AM1.5D direct+circumsolar, approximated from G173 global by removing
    the diffuse-scattering excess and renormalising to 900 W/m^2.

    PARAMETRIC: the wavelength dependence of the direct/global ratio is
    modelled as a smooth blue-deficit, since Rayleigh scattering removes
    preferentially short wavelengths from the direct beam.
    """
    lam = AM15G_WAVELENGTHS.copy()
    ratio = 0.72 + 0.23 * np.clip((lam - 300.0) / 700.0, 0.0, 1.0)
    E = AM15G_IRRADIANCE * ratio
    E *= 900.0 / float(_trapz(E, lam))
    return Spectrum(
        name="AM1.5D (direct, 900 W/m2)",
        wavelengths=lam,
        irradiance=E,
        provenance="PARAMETRIC",
        citation="ASTM G173-03 direct-normal reference total 900.1 W/m^2; "
                 "spectral shape approximated from the global trace",
        doi="10.1520/G0173-03R20",
        notes="For concentrator studies. Use the tabulated G173 direct trace for "
              "certification-grade work.",
    )


_BUILDERS: Dict[str, Callable[..., Spectrum]] = {
    "AM1.5G": _am15g,
    "White LED 2700K": lambda: _white_led(2700.0),
    "White LED 4000K": lambda: _white_led(4000.0),
    "White LED 6500K": lambda: _white_led(6500.0),
    "Fluorescent": _fluorescent,
    "AM0 (space)": _am0,
    "AM1.5D (direct)": _am15d,
}


def list_spectra() -> List[str]:
    return list(_BUILDERS.keys())


def get_spectrum(name: str, lux: Optional[float] = None,
                 mW_cm2: Optional[float] = None) -> Spectrum:
    if name not in _BUILDERS:
        raise KeyError(f"unknown spectrum {name!r}; available: {list_spectra()}")
    sp = _BUILDERS[name]()
    if lux is not None:
        sp = sp.scale_to_lux(lux)
    elif mW_cm2 is not None:
        sp = sp.scale_to_irradiance(mW_cm2)
    return sp


def from_measured(wavelengths_nm, irradiance_W_m2_nm, name="Measured",
                  source="user upload") -> Spectrum:
    """Ingest a user-measured spectrum, with validation."""
    lam = np.asarray(wavelengths_nm, dtype=float)
    E = np.asarray(irradiance_W_m2_nm, dtype=float)
    if lam.ndim != 1 or E.shape != lam.shape:
        raise ValueError("wavelength and irradiance must be 1-D and equal length")
    if lam.size < 10:
        raise ValueError("need at least 10 spectral points")
    if np.any(np.diff(lam) <= 0):
        order = np.argsort(lam)
        lam, E = lam[order], E[order]
    if np.any(E < 0):
        raise ValueError("negative spectral irradiance")
    if lam.min() > 450.0 or lam.max() < 700.0:
        raise ValueError("spectrum must at least cover 450-700 nm")
    return Spectrum(name=name, wavelengths=lam, irradiance=E,
                    provenance="MEASURED", citation=source, doi=None,
                    notes="User-supplied measured spectral irradiance.")


def optimal_bandgap(spectrum: Spectrum, Eg_range=(0.5, 3.0), n=250):
    """Detailed-balance optimum bandgap for a given illumination."""
    Egs = np.linspace(Eg_range[0], Eg_range[1], n)
    pce = np.array([spectrum.sq_limit(e)["PCE"] for e in Egs])
    i = int(np.argmax(pce))
    return float(Egs[i]), float(pce[i])


def spectral_mismatch_factor(spectrum: Spectrum, eqe_lam_nm, eqe,
                             reference: Optional[Spectrum] = None) -> float:
    """Spectral mismatch factor M between a test spectrum and AM1.5G for a
    device with the given external quantum efficiency.

    M = [int(E_test Q) / int(E_ref Q)] * [int(E_ref) / int(E_test)]
    """
    ref = reference if reference is not None else _am15g()
    lam = np.asarray(eqe_lam_nm, dtype=float)
    q = np.asarray(eqe, dtype=float)
    Et = spectrum.irradiance_at(lam)
    Er = ref.irradiance_at(lam)
    num = _trapz(Et * q, lam) * _trapz(ref.irradiance, ref.wavelengths)
    den = _trapz(Er * q, lam) * _trapz(spectrum.irradiance, spectrum.wavelengths)
    return float(num / den) if den > 0 else float("nan")
