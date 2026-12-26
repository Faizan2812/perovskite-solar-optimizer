"""
Identifiability check with the full drift-diffusion solver
==========================================================
Tells, before any fitting, which absorber properties a light current-voltage
curve can determine for a given perovskite stack.

METHOD
------
1. Every property p_j (band gap, thickness, mobility, trap density,
   permittivity, doping) is raised and lowered by a step of 0.03 in ln p, and
   Jsc, Voc and FF are calculated with the strictly converged solver
   (`physics.dd_strict`). With the starting device this takes 13 simulations.
2. The elasticities S_ij = d ln O_i / d ln p_j follow by central differences.
3. The identifiability score s_j is the root of the summed squares of column j.
   With relative noise sigma, the expected error of a property fitted alone is
   sigma / (s_j ln 10) decades.
4. The singular values of S show how many combinations of properties the
   measurement determines when several properties are fitted together.

A low score is conclusive: the curve does not contain the property. A high
score only means that recovery is possible, because another property can hide
the effect. Trap density is an example and also needs a dark curve.

The simplified models of `physics.observables` are for measurement planning
only. They overestimate the effect of mobility on the photocurrent and must not
be used for the scores of a light current-voltage curve.

CITATIONS
---------
Identifiability from sensitivity: R. Bellman and K. J. Astrom, Math. Biosci. 7
(1970) 329, doi:10.1016/0025-5564(70)90132-X; A. Raue et al., Bioinformatics 25
(2009) 1923, doi:10.1093/bioinformatics/btp358.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from physics import dd_strict

PARAMS = ["E_g", "d", "mu", "N_t", "eps_r", "N_A"]
LABELS = {"E_g": "Band gap", "d": "Thickness", "mu": "Mobility",
          "N_t": "Trap density", "eps_r": "Permittivity", "N_A": "Doping"}
OBSERVABLES = ["Jsc", "Voc", "FF"]
LOG_STEP = 0.03
CUTOFF = 0.05          # score cutoff at REF_NOISE, about 0.1 decade of error
REF_NOISE = 0.01       # 1 % relative noise
MARGIN = 2.0           # scores below MARGIN x cutoff are reported as marginal


@dataclass
class IdentifiabilityResult:
    outputs: np.ndarray            # Jsc (mA/cm2), Voc (V), FF of the device
    S: np.ndarray                  # elasticities, OBSERVABLES x PARAMS
    scores: np.ndarray
    singular_values: np.ndarray
    condition_number: float
    n_simulations: int

    def table(self, noise: float = REF_NOISE) -> List[Dict[str, object]]:
        """One row per property, highest score first."""
        cut = CUTOFF * noise / REF_NOISE
        rows = []
        for j, p in enumerate(PARAMS):
            s = float(self.scores[j])
            rows.append(dict(
                parameter=p, label=LABELS[p], score=s,
                error_decades=noise / (s * np.log(10.0)) if s > 0 else float("inf"),
                verdict=("not recoverable" if s < cut
                         else "marginal" if s < MARGIN * cut else "recoverable")))
        return sorted(rows, key=lambda r: -r["score"])


def _with_property(absorber, d_abs, Nt, name, factor):
    a = copy.deepcopy(absorber)
    if name == "E_g":
        a.Eg = absorber.Eg * factor
    elif name == "d":
        d_abs = d_abs * factor
    elif name == "mu":
        a.mu_e = a.mu_h = absorber.mu_e * factor
    elif name == "N_t":
        Nt = Nt * factor
    elif name == "eps_r":
        a.eps = absorber.eps * factor
    elif name == "N_A":
        a.doping = absorber.doping * factor
    else:
        raise ValueError(f"unknown property {name!r}")
    return a, d_abs, Nt


def identifiability_check(htl, absorber, etl, d_htl: float, d_abs: float,
                          d_etl: float, Nt: float, step: float = LOG_STEP,
                          progress: Optional[Callable[[float], None]] = None
                          ) -> IdentifiabilityResult:
    """Scores of the six absorber properties for a light J-V curve.

    Materials come from `physics.materials`, thicknesses are in nm and the
    absorber trap density in cm-3. `progress` is called with the finished
    fraction after each simulation."""
    total, done = 2 * len(PARAMS) + 1, 0

    def run(a, d, nt):
        nonlocal done
        o = dd_strict.light_jv(htl, a, etl, d_htl, d, d_etl, nt)
        done += 1
        if progress is not None:
            progress(done / total)
        return o

    base = run(absorber, d_abs, Nt)
    S = np.zeros((len(OBSERVABLES), len(PARAMS)))
    for j, p in enumerate(PARAMS):
        up = run(*_with_property(absorber, d_abs, Nt, p, np.exp(step)))
        dn = run(*_with_property(absorber, d_abs, Nt, p, np.exp(-step)))
        S[:, j] = (np.log(up) - np.log(dn)) / (2 * step)
    sv = np.linalg.svd(S, compute_uv=False)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
    return IdentifiabilityResult(base, S, np.linalg.norm(S, axis=0), sv, cond, total)
