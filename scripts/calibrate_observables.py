#!/usr/bin/env python3
"""Refit the reduced-observable calibration constants against the validated
drift-diffusion engine. Prints the constants to paste into physics/observables.py
and reports residual agreement.  Usage:  python scripts/calibrate_observables.py
"""
import json, os, sys
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physics.device import simulate_iv_curve
from physics.materials import PEROVSKITE_DB, HTL_DB, ETL_DB
from physics.spectra_library import get_spectrum
from physics.observables import DeviceParams, _absorptance, _diffusion_length, _j0, _vt

_tz = getattr(np, "trapezoid", getattr(np, "trapz", None))
Q = 1.602176634e-19
THICK = [200, 300, 500, 700, 900, 1100]
TRAPS = [1e13, 1e14, 1e15, 1e16, 1e17]


def reference_grid():
    g = []
    for d in THICK:
        for nt in TRAPS:
            f = simulate_iv_curve(HTL_DB["Spiro-OMeTAD"], PEROVSKITE_DB["MAPbI3"],
                                  ETL_DB["SnO2"], 150, d, 50, nt, 300, mode="fast")
            g.append((d, nt, f["Jsc"], f["Voc"]))
    return g


def main():
    grid = reference_grid()
    sp = get_spectrum("AM1.5G")
    lam, flux = sp.wavelengths, sp.photon_flux(sp.wavelengths)

    def model(th, d, nt):
        ka, kL, kj, ks, ne = th
        p = DeviceParams(Eg=1.55, d=float(d), Nt=nt, alpha0=5e4 * ka)
        A = _absorptance(p, lam)
        L = _diffusion_length(p) * kL
        Jsc = ks * 1e3 * Q * _tz(A * flux, lam) / (1.0 + (p.d / max(L, 1e-9)) ** ne)
        Voc = _vt(300) * np.log(max(Jsc, 1e-12) / (_j0(p) * kj) + 1.0)
        return Jsc, Voc

    def resid(th):
        r = []
        for d, nt, Jt, Vt in grid:
            Jm, Vm = model(th, d, nt)
            r += [np.log(Jm / Jt), 3.0 * np.log(Vm / Vt)]
        return np.array(r)

    sol = least_squares(resid, [1., 1., 1., 1., 1.],
                        bounds=([.1, .05, .01, .2, .3], [20, 50, 1e5, 5, 3]))
    eJ, eV = [], []
    for d, nt, Jt, Vt in grid:
        Jm, Vm = model(sol.x, d, nt)
        eJ.append(abs(Jm / Jt - 1) * 100)
        eV.append(abs(Vm / Vt - 1) * 100)
    out = dict(k_abs=sol.x[0], k_L=sol.x[1], k_j0=sol.x[2], k_jsc=sol.x[3],
               n_coll=sol.x[4], jsc_mean_pct=float(np.mean(eJ)),
               jsc_max_pct=float(np.max(eJ)), voc_mean_pct=float(np.mean(eV)),
               voc_max_pct=float(np.max(eV)), n_reference_runs=len(grid))
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in out.items()}, indent=1))
    print(f"\nJsc mean {np.mean(eJ):.2f}%  max {np.max(eJ):.2f}%")
    print(f"Voc mean {np.mean(eV):.2f}%  max {np.max(eV):.2f}%")
    return out


if __name__ == "__main__":
    main()
