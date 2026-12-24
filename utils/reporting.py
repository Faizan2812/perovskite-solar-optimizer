"""
Uncertainty-First Reporting
===========================
The tool's signature discipline, made structural: no parameter is ever
reported as a bare number. Every reported value carries

    - an interval (confidence or Cramer-Rao bound),
    - an identifiability verdict from the measurement that produced it,
    - a provenance tag (CERTIFIED / EXTRAPOLATED / PARAMETRIC / MEASURED / FITTED),
    - the citation, where the value came from the literature.

Rationale
---------
A survey of over 250 published perovskite simulation studies found widespread
reporting of physically unrealistic parameter sets, traced to inputs that the
underlying measurements never constrained:

    A. Saidarsan, S. Guruprasad, A. Malik, P. Basumatary, D. S. Ghosh,
    "A critical review of unrealistic results in SCAPS-1D simulations: causes,
    practical solutions and roadmap ahead", Sol. Energy Mater. Sol. Cells 279
    (2025) 113230. doi:10.1016/j.solmat.2024.113230

The response implemented here is mechanical rather than advisory: a value that
the observable cannot support is rendered as a bound, and is labelled as such
everywhere it appears.

Interval conventions
--------------------
    crlb      Cramer-Rao lower bound from the Fisher information of the
              measurement set (best possible for an unbiased estimator).
    bootstrap residual-bootstrap percentile interval from a fit.
    profile   profile-likelihood interval (handles non-Gaussian, and is the
              only one of the three that detects a flat direction honestly).
              A. Raue et al., Bioinformatics 25 (2009) 1923.
              doi:10.1093/bioinformatics/btp358
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

VERDICTS = ("recoverable", "weak", "not identifiable")
PROVENANCE = ("CERTIFIED", "EXTRAPOLATED", "PARAMETRIC", "MEASURED", "FITTED")


@dataclass
class ReportedValue:
    """A number the tool is willing to print, with everything a reader needs."""
    name: str
    value: float
    unit: str = ""
    lo: Optional[float] = None
    hi: Optional[float] = None
    interval_kind: str = "crlb"
    verdict: str = "recoverable"
    provenance: str = "FITTED"
    citation: str = ""
    note: str = ""

    @property
    def is_bound(self) -> bool:
        return self.verdict == "not identifiable"

    def format(self, sig: int = 4) -> str:
        """Render honestly: a bound is never printed as a point estimate."""
        if self.is_bound:
            return f"not determined by this measurement ({self.name})"
        v = f"{self.value:.{sig}g}"
        if self.lo is not None and self.hi is not None and np.isfinite(self.lo):
            v += f" [{self.lo:.{sig}g}, {self.hi:.{sig}g}]"
        if self.unit:
            v += f" {self.unit}"
        if self.verdict == "weak":
            v += "  (weakly determined - treat as indicative)"
        return v

    def as_row(self) -> Dict[str, object]:
        return dict(parameter=self.name, value=self.value, unit=self.unit,
                    lo=self.lo, hi=self.hi, interval=self.interval_kind,
                    verdict=self.verdict, provenance=self.provenance,
                    citation=self.citation, note=self.note)


@dataclass
class Report:
    """A set of reported values plus the measurement context that produced them."""
    title: str
    values: List[ReportedValue] = field(default_factory=list)
    measurement_set: List[str] = field(default_factory=list)
    context: Dict[str, object] = field(default_factory=dict)

    def add(self, rv: ReportedValue) -> None:
        self.values.append(rv)

    def table(self) -> List[Dict[str, object]]:
        return [v.as_row() for v in self.values]

    def determined(self) -> List[ReportedValue]:
        return [v for v in self.values if v.verdict == "recoverable"]

    def bounds_only(self) -> List[ReportedValue]:
        return [v for v in self.values if v.is_bound]

    def summary(self) -> str:
        n_ok = len(self.determined())
        n_tot = len(self.values)
        s = [f"{self.title}: {n_ok} of {n_tot} parameters determined "
             f"by {', '.join(self.measurement_set) or 'the supplied data'}."]
        if self.bounds_only():
            s.append("Reported as bounds only: "
                     + ", ".join(v.name for v in self.bounds_only()) + ".")
        return " ".join(s)

    def to_markdown(self) -> str:
        lines = ["| parameter | value | verdict | provenance |",
                 "|---|---|---|---|"]
        for v in self.values:
            lines.append(f"| {v.name} | {v.format()} | {v.verdict} | {v.provenance} |")
        return "\n".join(lines)


# ----------------------------------------------------------------------
def from_experiment_design(params, modality_keys: Sequence[str],
                           par_names: Optional[Sequence[str]] = None,
                           noise: float = 0.01,
                           title: str = "Parameter recovery") -> Report:
    """Build a Report directly from an identifiability analysis.

    This is the function that makes uncertainty structural: it is the intended
    entry point for any workflow that reports fitted material parameters.
    """
    from physics.experiment_design import parameter_uncertainty
    from physics.observables import PARAM_NAMES, PARAM_LABELS

    names = list(par_names or PARAM_NAMES)
    rows = parameter_uncertainty(params, list(modality_keys), names, noise=noise)
    rep = Report(title=title, measurement_set=list(modality_keys),
                 context=dict(rel_noise=noise))
    for r in rows:
        val = float(getattr(params, r["parameter"]))
        rs = r["rel_sigma_pct"] / 100.0
        if not np.isfinite(rs) or rs > 2.0:
            verdict, lo, hi = "not identifiable", None, None
        elif rs > 0.5:
            verdict, lo, hi = "weak", val * (1 - rs), val * (1 + rs)
        else:
            verdict, lo, hi = "recoverable", val * (1 - rs), val * (1 + rs)
        rep.add(ReportedValue(
            name=PARAM_LABELS.get(r["parameter"], r["parameter"]),
            value=val, lo=lo, hi=hi, interval_kind="crlb",
            verdict=verdict, provenance="FITTED",
            note=f"identifiability score {r['score']:.3g}"))
    return rep


def guard_optimum(result: Dict[str, float], bounds: Dict[str, tuple],
                  tol: float = 1e-3) -> List[str]:
    """Flag optimiser results that sit on a search bound.

    A boundary optimum is a constraint finding, not a recipe, and must be
    reported as such rather than as an optimal design.
    """
    flags = []
    for k, (lo, hi) in bounds.items():
        if k not in result:
            continue
        v = float(result[k])
        span = max(abs(hi - lo), 1e-30)
        if abs(v - lo) / span < tol:
            flags.append(f"{k} sits on its LOWER bound ({lo:g}): constraint finding, "
                         f"not an optimum - widen the bound or accept it as a limit.")
        elif abs(v - hi) / span < tol:
            flags.append(f"{k} sits on its UPPER bound ({hi:g}): constraint finding, "
                         f"not an optimum - widen the bound or accept it as a limit.")
    return flags


def thermodynamic_guard(pce_pct: float, Eg_eV: float, spectrum=None) -> Optional[str]:
    """Refuse to report an efficiency above the detailed-balance limit."""
    from physics.spectra_library import get_spectrum
    sp = spectrum if spectrum is not None else get_spectrum("AM1.5G")
    lim = sp.sq_limit(Eg_eV)["PCE"]
    if pce_pct > lim:
        return (f"REJECTED: {pce_pct:.2f}% exceeds the detailed-balance limit "
                f"{lim:.2f}% for Eg = {Eg_eV:.3f} eV under {sp.name}. This is "
                f"unphysical; check the input parameter set. "
                f"(Saidarsan et al. 2025, doi:10.1016/j.solmat.2024.113230, "
                f"documents this failure mode across the SCAPS literature.)")
    return None
