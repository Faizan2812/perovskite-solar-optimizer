"""
Characterization Experiment Design
==================================
The prescriptive counterpart to the identifiability analysis. Given a device
and a menu of measurements the laboratory can perform, this module answers the
question an experimentalist actually asks:

    "Which measurement should I run next, and what will it buy me?"

SCOPE
-----
Planning only. The observables come from the simplified models of
`physics.observables`, which overestimate the effect of mobility on the
photocurrent. The scores of a light J-V curve for a given device come from the
full solver in `physics.identifiability`.

METHOD
------
1. Elasticity. For every observable O_i in a candidate measurement set and
   every material parameter p_j, form the dimensionless log-sensitivity

       S_ij = d ln O_i / d ln p_j

   by central differences on the reduced-order observable models. Working in
   logarithms makes parameters with wildly different units comparable, exactly
   as in the single-modality analysis.

2. Identifiability. Two readings of S, as in the published analysis:
     - per-parameter score  s_j = || column j ||_2
     - joint structure via the singular values of S; the condition number
       cond(S) = sigma_max / sigma_min measures how badly the *combination*
       is determined, and the number of singular values above a tolerance
       counts how many independent parameter combinations the measurement set
       actually fixes.

3. Information gain. For a measurement set M the Fisher information under
   independent relative noise sigma is

       F(M) = S^T S / sigma^2

   The D-optimal criterion log det F is the standard scalar summary of how
   much an experiment constrains a parameter vector; the A-optimal criterion
   trace(F^-1) summarises the expected variance. Both are reported because
   they can disagree, and a user should see when they do.

4. Greedy design. Starting from what has already been measured, the next
   measurement is the one maximising information gain per unit instrument
   time. Greedy selection is not globally optimal, but for submodular-like
   information criteria it is the standard and defensible heuristic, and the
   full exhaustive search over small menus is also provided.

CITATIONS
---------
Optimal experimental design (D-, A-optimality; Fisher information):
    A. C. Atkinson and A. N. Donev, Optimum Experimental Designs,
    Oxford University Press (1992).
    F. Pukelsheim, Optimal Design of Experiments, SIAM Classics (2006).
    doi:10.1137/1.9780898719109

Identifiability from sensitivity structure and profile likelihood:
    R. Bellman and K. J. Astrom, Math. Biosci. 7 (1970) 329.
    doi:10.1016/0025-5564(70)90132-X
    A. Raue et al., Bioinformatics 25 (2009) 1923.
    doi:10.1093/bioinformatics/btp358
    R. N. Gutenkunst et al., PLoS Comput. Biol. 3 (2007) e189 (sloppy models).
    doi:10.1371/journal.pcbi.0030189

Greedy maximisation of submodular information criteria:
    A. Krause, A. Singh, C. Guestrin, J. Mach. Learn. Res. 9 (2008) 235.

The measurement-cost figures come from `physics.observables.MODALITIES` and
are editable by the user: instrument time differs between laboratories, and
the recommendation should follow the user's own costs.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from physics.observables import (
    MODALITIES,
    PARAM_LABELS,
    PARAM_NAMES,
    DeviceParams,
    evaluate,
)

DEFAULT_REL_STEP = 0.03          # 3% log-step for central differences
DEFAULT_NOISE = 0.01             # 1% relative measurement noise
SCORE_TOL = 0.05                 # identifiability-score acceptance threshold
SV_TOL = 1e-3                    # singular values below this count as null


# ----------------------------------------------------------------------
@dataclass
class ElasticityResult:
    S: np.ndarray                # (n_obs, n_par)
    obs_names: List[str]
    par_names: List[str]
    scores: np.ndarray           # per-parameter L2 column norms
    singular_values: np.ndarray
    condition_number: float
    n_identifiable: int

    def score_table(self) -> List[Dict[str, object]]:
        rows = []
        for j, p in enumerate(self.par_names):
            s = float(self.scores[j])
            rows.append(dict(parameter=p, label=PARAM_LABELS.get(p, p),
                             score=s,
                             verdict=("recoverable" if s >= SCORE_TOL
                                      else "weak" if s >= SCORE_TOL / 5
                                      else "not identifiable")))
        return sorted(rows, key=lambda r: -r["score"])


def elasticity_matrix(params: DeviceParams,
                      modality_keys: Sequence[str],
                      par_names: Sequence[str] = tuple(PARAM_NAMES),
                      rel_step: float = DEFAULT_REL_STEP,
                      modality_kwargs: Optional[Dict[str, dict]] = None
                      ) -> ElasticityResult:
    """Central-difference log-sensitivity matrix for a measurement set."""
    kw = modality_kwargs or {}
    base = evaluate(modality_keys, params, **kw)
    obs_names = list(base.keys())
    n_obs, n_par = len(obs_names), len(par_names)
    S = np.zeros((n_obs, n_par))

    for j, pname in enumerate(par_names):
        up = evaluate(modality_keys, params.perturbed(pname, np.exp(rel_step)), **kw)
        dn = evaluate(modality_keys, params.perturbed(pname, np.exp(-rel_step)), **kw)
        for i, oname in enumerate(obs_names):
            a, b = up[oname], dn[oname]
            if a > 0 and b > 0:
                S[i, j] = (np.log(a) - np.log(b)) / (2 * rel_step)
            else:                              # signed or zero-crossing observable
                mid = abs(base[oname]) if base[oname] != 0 else 1.0
                S[i, j] = (a - b) / (2 * rel_step * mid)

    scores = np.linalg.norm(S, axis=0)
    sv = np.linalg.svd(S, compute_uv=False) if S.size else np.array([0.0])
    smax = float(sv[0]) if sv.size else 0.0
    smin = float(sv[-1]) if sv.size else 0.0
    cond = smax / smin if smin > SV_TOL * max(smax, 1e-30) else float("inf")
    n_ident = int(np.sum(sv > SV_TOL * max(smax, 1e-30)))
    return ElasticityResult(S=S, obs_names=obs_names, par_names=list(par_names),
                            scores=scores, singular_values=sv,
                            condition_number=cond, n_identifiable=n_ident)


# ----------------------------------------------------------------------
def fisher_information(S: np.ndarray, noise: float = DEFAULT_NOISE) -> np.ndarray:
    """F = S^T S / sigma^2 for independent relative noise."""
    return S.T @ S / (noise ** 2)


def design_criteria(S: np.ndarray, noise: float = DEFAULT_NOISE,
                    ridge: float = 1e-12) -> Dict[str, float]:
    """D- and A-optimality summaries plus per-parameter standard errors.

    log det F is the D-criterion (volume of the confidence ellipsoid);
    trace(F^-1) is the A-criterion (sum of parameter variances). A tiny ridge
    keeps the inverse finite when the design is singular, which is itself the
    finding rather than an error to hide.
    """
    F = fisher_information(S, noise)
    n = F.shape[0]
    Fr = F + ridge * np.eye(n) * max(np.trace(F) / n, 1e-30)
    sign, logdet = np.linalg.slogdet(Fr)
    try:
        Finv = np.linalg.inv(Fr)
        a_crit = float(np.trace(Finv))
        rel_sigma = np.sqrt(np.clip(np.diag(Finv), 0, None))
    except np.linalg.LinAlgError:
        a_crit = float("inf")
        rel_sigma = np.full(n, np.inf)
    return dict(logdetF=float(logdet if sign > 0 else -np.inf),
                A_criterion=a_crit,
                rel_sigma=rel_sigma)


# ----------------------------------------------------------------------
@dataclass
class Recommendation:
    modality: str
    label: str
    gain: float                  # increase in log det F
    gain_per_hour: float
    cost_hours: float
    newly_identified: List[str]
    citation: str


def recommend_next(params: DeviceParams,
                   already: Sequence[str],
                   candidates: Optional[Sequence[str]] = None,
                   par_names: Sequence[str] = tuple(PARAM_NAMES),
                   noise: float = DEFAULT_NOISE,
                   rel_step: float = DEFAULT_REL_STEP) -> List[Recommendation]:
    """Rank the measurements not yet performed by information gain per hour."""
    cands = [k for k in (candidates or MODALITIES.keys()) if k not in already]
    if not cands:
        return []

    if already:
        base = elasticity_matrix(params, already, par_names, rel_step)
        base_ld = design_criteria(base.S, noise)["logdetF"]
        base_ident = {r["parameter"] for r in base.score_table()
                      if r["verdict"] == "recoverable"}
    else:
        base_ld = -np.inf
        base_ident = set()

    out: List[Recommendation] = []
    for c in cands:
        er = elasticity_matrix(params, list(already) + [c], par_names, rel_step)
        ld = design_criteria(er.S, noise)["logdetF"]
        gain = ld - base_ld if np.isfinite(base_ld) else ld
        new = sorted({r["parameter"] for r in er.score_table()
                      if r["verdict"] == "recoverable"} - base_ident)
        m = MODALITIES[c]
        out.append(Recommendation(
            modality=c, label=m.label,
            gain=float(gain),
            gain_per_hour=float(gain / m.cost_hours) if m.cost_hours > 0 else float("inf"),
            cost_hours=m.cost_hours,
            newly_identified=[PARAM_LABELS.get(p, p) for p in new],
            citation=m.citation))
    return sorted(out, key=lambda r: -r.gain_per_hour)


def greedy_campaign(params: DeviceParams,
                    target_params: Sequence[str] = tuple(PARAM_NAMES),
                    budget_hours: float = 6.0,
                    start: Sequence[str] = ("light_jv",),
                    noise: float = DEFAULT_NOISE) -> Dict[str, object]:
    """Build a measurement campaign greedily under a time budget."""
    chosen = list(start)
    spent = sum(MODALITIES[k].cost_hours for k in chosen)
    trace = []
    while True:
        recs = [r for r in recommend_next(params, chosen, par_names=target_params,
                                          noise=noise)
                if spent + r.cost_hours <= budget_hours]
        if not recs:
            break
        best = recs[0]
        chosen.append(best.modality)
        spent += best.cost_hours
        er = elasticity_matrix(params, chosen, target_params)
        trace.append(dict(added=best.label, cost_h=best.cost_hours,
                          cum_hours=spent, gain=best.gain,
                          n_identifiable=er.n_identifiable,
                          cond=er.condition_number,
                          newly_identified=best.newly_identified))
    final = elasticity_matrix(params, chosen, target_params)
    return dict(campaign=chosen, hours=spent, trace=trace,
                final=final,
                identified=[r for r in final.score_table()
                            if r["verdict"] == "recoverable"])


def exhaustive_best_set(params: DeviceParams,
                        max_size: int = 3,
                        par_names: Sequence[str] = tuple(PARAM_NAMES),
                        budget_hours: Optional[float] = None,
                        noise: float = DEFAULT_NOISE) -> List[Dict[str, object]]:
    """Exhaustive search over measurement sets up to `max_size`.

    Provided so the greedy heuristic can be checked against the true optimum
    on small menus, which is how a heuristic should be reported.
    """
    keys = list(MODALITIES.keys())
    results = []
    for r in range(1, max_size + 1):
        for combo in combinations(keys, r):
            cost = sum(MODALITIES[k].cost_hours for k in combo)
            if budget_hours is not None and cost > budget_hours:
                continue
            er = elasticity_matrix(params, list(combo), par_names)
            dc = design_criteria(er.S, noise)
            results.append(dict(set=list(combo), hours=cost,
                                logdetF=dc["logdetF"],
                                n_identifiable=er.n_identifiable,
                                cond=er.condition_number))
    return sorted(results, key=lambda d: -d["logdetF"])


# ----------------------------------------------------------------------
def parameter_uncertainty(params: DeviceParams,
                          modality_keys: Sequence[str],
                          par_names: Sequence[str] = tuple(PARAM_NAMES),
                          noise: float = DEFAULT_NOISE) -> List[Dict[str, object]]:
    """Predicted relative standard error on each parameter for a measurement set.

    This is the Cramer-Rao lower bound: the best any unbiased estimator can do
    with this experiment. It is what turns "identifiable" from a yes/no label
    into a number a user can act on.
    """
    er = elasticity_matrix(params, modality_keys, par_names)
    dc = design_criteria(er.S, noise)
    rows = []
    for j, p in enumerate(par_names):
        rs = float(dc["rel_sigma"][j])
        rows.append(dict(
            parameter=p, label=PARAM_LABELS.get(p, p),
            score=float(er.scores[j]),
            rel_sigma_pct=(100.0 * rs) if np.isfinite(rs) else float("inf"),
            recoverable=bool(np.isfinite(rs) and rs < 0.5 and er.scores[j] >= SCORE_TOL),
        ))
    return sorted(rows, key=lambda r: r["rel_sigma_pct"])
