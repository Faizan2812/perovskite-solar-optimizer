"""
Published-simulation check and thickness identifiability
=========================================================
Two questions a reviewer asks of any device model, answered on the production
drift-diffusion solver (physics.dd_solver):

1. Does the tool reproduce a published simulation when it is given the SAME
   inputs? The stack, contacts, interface defects and illumination side are
   rebuilt from the paper's own tables, and no parameter is adjusted to improve
   agreement. Built in: the nine CsPbI3 cells of Hossain et al., ACS Omega 7,
   43210 (2022), doi:10.1021/acsomega.2c05912, whose SCAPS-1D (Table 4) and
   wxAMPS (Table 5) results are stored in data/published_scaps_hossain2022.json.

2. Can the absorber thickness be read back from Jsc, Voc and FF alone?
   - The thickness elasticities S_O,d = d ln O / d ln d are central differences
     in ln d (step 0.03). Their norm over (Jsc, Voc, FF) is the thickness score.
   - Blind recovery tabulates Jsc, Voc and FF on a log-spaced thickness grid,
     interpolates ln O with a cubic spline in log10 d, and minimises the summed
     squared relative misfit to the measured triple. It uses a grid pre-scan and
     then a bounded search.
   A recovered value at the edge of the search window means the data do not fix
   the thickness inside that window. It is reported as such and is never clipped
   into a result.

HONEST SCOPE
------------
- The published numbers are SIMULATION outputs of other codes, not
  measurements. Agreement shows that the model formulations agree. It does not
  show agreement with experiment.
- SCAPS and wxAMPS themselves disagree by up to 23% in Jsc for the same inputs
  (C60 cell). The paper does not give the transport-layer absorption, so Jsc
  differences of a few percent are expected for the ETLs that absorb.
- Agreement criteria (Jsc within 2%, Voc within 20 mV, FF within 2 points) are
  this tool's choice and are stated in every result.

The routines also work for a user-defined stack (`StackSpec`), with measured
Jsc, Voc and FF from the user's own cell.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from physics import dd_solver as dds
from physics.device import _dd_beer_lambert_generation
from physics.materials import ETL_DB, HTL_DB, PEROVSKITE_DB

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "published_scaps_hossain2022.json"

T_K = 300.0
N_V = 26                      # coarse sweep points
STEP = 0.03                   # ln-step for elasticities
D_LO, D_HI = 300.0, 1300.0    # blind-recovery window [nm]
CRITERIA = {"Jsc_pct": 2.0, "Voc_mV": 20.0, "FF_pts": 2.0}


# ═════════════════════════════════════════════════════════════════════════════
# STACK SPECIFICATION
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class StackSpec:
    """Everything the solver needs for one cell, beyond the three materials.

    htl, absorber, etl : Material objects (left = HTL at x=0, right = ETL)
    d_htl, d_abs, d_etl: thicknesses [nm]
    Nt_layers          : bulk trap density per layer [cm^-3]; None keeps the
                         material's own value
    interfaces         : list of {"between": (i, j), "S_n", "S_p", "Nt_if"}
                         for physics.dd_solver.build_mesh
    light_side         : "htl" (tool default) or "etl"
    window             : list of (Material, thickness_nm) the light crosses
                         before the absorber (e.g. ITO and the ETL)
    contacts           : None (ohmic) or {"wf_left": eV, "wf_right": eV}
    """
    name: str
    htl: object
    absorber: object
    etl: object
    d_htl: float
    d_abs: float
    d_etl: float
    Nt_layers: List[Optional[float]] = field(default_factory=lambda: [None, None, None])
    interfaces: Optional[List[Dict]] = None
    light_side: str = "htl"
    window: Optional[List[Tuple[object, float]]] = None
    contacts: Optional[Dict] = None

    def with_thickness(self, d_abs: float) -> "StackSpec":
        s = copy.copy(self)
        s.d_abs = float(d_abs)
        return s


def interface_velocity(sigma_cm2: float, N_if_cm2: float, v_th: float = 1e7) -> float:
    """Interface recombination velocity S = sigma * v_th * N [cm/s] (SCAPS)."""
    return float(sigma_cm2) * float(v_th) * float(N_if_cm2)


# ═════════════════════════════════════════════════════════════════════════════
# LIGHT J-V AND FIGURES OF MERIT
# ═════════════════════════════════════════════════════════════════════════════
def _mesh_and_G(spec: StackSpec):
    mesh = dds.build_mesh([spec.htl, spec.absorber, spec.etl],
                          [spec.d_htl, spec.d_abs, spec.d_etl],
                          Nt_override=list(spec.Nt_layers), T=T_K,
                          interfaces=spec.interfaces)
    G = _dd_beer_lambert_generation(mesh, spec.absorber, light_side=spec.light_side,
                                    window_filter=spec.window)
    return mesh, G


def _solve(spec, mesh, G, V, start, max_gummel=40):
    return dds.solve_dd(mesh, G, V, spec.htl, spec.etl, T_K, max_gummel=max_gummel,
                        warm_start=start, contacts=spec.contacts)


def _coarse_only(Vs, J, i0, k, Jsc):
    Voc = Vs[i0] - J[i0] * (Vs[k] - Vs[i0]) / (J[k] - J[i0])
    ok = np.isfinite(J) & (Vs <= Voc)
    P = np.where(ok, -Vs * J, -np.inf)
    b = min(max(int(np.argmax(P)), 1), len(Vs) - 2)
    sel = [q for q in (b - 1, b, b + 1) if np.isfinite(P[q])]
    if len(sel) == 3:
        cp = np.polyfit(Vs[sel], P[sel], 2)
        Pmax = np.polyval(cp, -cp[1] / (2 * cp[0])) if cp[0] < 0 else P[b]
    else:
        Pmax = P[b]
    return Voc, Pmax * 1e3 / (Jsc * Voc)


def light_metrics(spec: StackSpec, refine: bool = True) -> Dict:
    """Jsc [mA/cm2], Voc [V], FF [0-1], PCE [%] and the coarse J-V curve.

    Coarse sweep 0 to 0.95 Eg with warm starts. With refine=True, Voc comes from
    a secant search for J = 0 and the maximum-power point from a golden-section
    search, each with further solves. If the refinement leaves its bracket, the
    coarse extraction is used and `extraction` says so.
    """
    mesh, G = _mesh_and_G(spec)
    Vs = np.linspace(0.0, 0.95 * spec.absorber.Eg, N_V)
    J = np.full(N_V, np.nan)
    st = [None] * N_V
    prev = None
    for i, V in enumerate(Vs):
        r = _solve(spec, mesh, G, V, prev, max_gummel=40 if i == 0 else 30)
        if r.converged:
            J[i] = r.J_total
            prev = st[i] = (r.psi, r.n, r.p)
    ok = np.isfinite(J)
    Jsc = -J[0] * 1e3
    idx = np.flatnonzero(ok)
    pair = next(((a, b) for a, b in zip(idx[:-1], idx[1:]) if J[a] < 0 <= J[b]), None)
    if pair is None:
        raise RuntimeError("open-circuit voltage not bracketed by the sweep")
    i0, k = pair
    extraction = "coarse"
    if not refine:
        Voc, FF = _coarse_only(Vs, J, i0, k, Jsc)
    else:
        def J_at(V, start):
            r = _solve(spec, mesh, G, V, start)
            return (r.J_total if r.converged else np.nan), ((r.psi, r.n, r.p) if r.converged else start)
        v0, v1, j0, j1, s0 = Vs[i0], Vs[k], J[i0], J[k], st[i0]
        for _ in range(8):
            v2 = v1 - j1 * (v1 - v0) / (j1 - j0)
            j2, s0 = J_at(v2, s0)
            v0, j0, v1, j1 = v1, j1, v2, j2
            if abs(j2) < 1e-10 or abs(v1 - v0) < 1e-7:
                break
        Voc = v1
        P = np.where(ok & (Vs <= Voc), -Vs * J, -np.inf)
        i = int(np.argmax(P))
        lo, hi = Vs[max(i - 1, 0)], min(Vs[min(i + 1, N_V - 1)], Voc)
        gr = (np.sqrt(5) - 1) / 2
        seed = st[i]
        c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
        jc, seed = J_at(c, seed)
        jd, seed = J_at(d, seed)
        for _ in range(14):
            if -c * jc > -d * jd:
                hi, d, jd = d, c, jc
                c = hi - gr * (hi - lo)
                jc, seed = J_at(c, seed)
            else:
                lo, c, jc = c, d, jd
                d = lo + gr * (hi - lo)
                jd, seed = J_at(d, seed)
        Pmax = max(-c * jc, -d * jd) * 1e3
        FF = Pmax / (Jsc * Voc)
        P_best = P[i] * 1e3
        good = (np.isfinite(Voc) and Vs[i0] <= Voc <= Vs[k] and np.isfinite(FF) and 0 < FF < 1
                and 0.99 * P_best <= Pmax <= 1.1 * P_best)
        if good:
            extraction = "refined"
        else:
            Voc, FF = _coarse_only(Vs, J, i0, k, Jsc)
    return {"Jsc": float(Jsc), "Voc": float(Voc), "FF": float(FF),
            "PCE": float(Jsc * Voc * FF), "n_converged": int(ok.sum()),
            "extraction": extraction,
            "V": Vs.tolist(), "J_mA_cm2": [float(-x * 1e3) if np.isfinite(x) else None for x in J]}


def _triple(spec: StackSpec, refine: bool = True) -> np.ndarray:
    """(Jsc, Voc, FF) or NaNs where the solve fails."""
    try:
        m = light_metrics(spec, refine=refine)
        o = np.array([m["Jsc"], m["Voc"], m["FF"]])
        return o if np.all(np.isfinite(o)) and np.all(o > 0) and o[2] < 1 else np.full(3, np.nan)
    except Exception:
        return np.full(3, np.nan)


# ═════════════════════════════════════════════════════════════════════════════
# PUBLISHED DATA (Hossain et al. 2022)
# ═════════════════════════════════════════════════════════════════════════════
def load_published(path: Path = DATA_PATH) -> Dict:
    with open(path) as f:
        return json.load(f)


def _material(base, row, dtype, nt):
    m = copy.deepcopy(base)
    _, m.Eg, m.chi, m.eps, m.Nc, m.Nv, m.mu_e, m.mu_h, m.doping = row
    m.doping_type, m.Nt = dtype, nt
    return m


def published_devices(data: Optional[Dict] = None) -> List[str]:
    data = data or load_published()
    return list(data["devices"])


def published_stack(device_id: str, data: Optional[Dict] = None, *,
                    contacts: bool = True, interfaces: bool = True,
                    etl_light: bool = True) -> StackSpec:
    """Rebuild one cell of the published study from its tables.

    The three switches turn the published contact, interface and illumination
    settings off, one at a time, to show what each contributes.
    """
    data = data or load_published()
    dev = data["devices"][device_id]
    nt = data["bulk_trap_density_all_layers_cm3"]
    erow, hrow = data["etl"][dev["etl"]], data["htl"][dev["htl"]]
    etl = _material(ETL_DB[dev["etl"]], erow, "n", nt)
    htl = _material(HTL_DB[dev["htl"]], hrow, "p", nt)
    ab = copy.deepcopy(PEROVSKITE_DB[data["absorber"]["name"]])
    for k, v in data["absorber"].items():
        if k != "name":
            setattr(ab, k, v)
    ito = _material(ETL_DB["AZO"], data["window"]["ITO"], "n", nt)
    ifs = None
    if interfaces:
        idf = data["interface_defects"]
        N, vth = idf["density_cm2"], data["thermal_velocity_cm_s"]
        h, e = idf["absorber_htl"], idf["etl_absorber"]
        ifs = [{"between": (0, 1), "S_n": interface_velocity(h["sigma_n_cm2"], N, vth),
                "S_p": interface_velocity(h["sigma_p_cm2"], N, vth), "Nt_if": N},
               {"between": (1, 2), "S_n": interface_velocity(e["sigma_n_cm2"], N, vth),
                "S_p": interface_velocity(e["sigma_p_cm2"], N, vth), "Nt_if": N}]
    c = data["contacts"]
    return StackSpec(
        name=device_id, htl=htl, absorber=ab, etl=etl,
        d_htl=float(hrow[0]), d_abs=float(data["absorber_thickness_nm"]), d_etl=float(erow[0]),
        Nt_layers=[nt, ab.Nt, nt], interfaces=ifs,
        light_side="etl" if etl_light else "htl",
        window=[(ito, float(data["window"]["ITO"][0])), (etl, float(erow[0]))] if etl_light else None,
        contacts={"wf_left": c["back_work_function_eV"], "wf_right": c["front_work_function_eV"]}
        if contacts else None,
    )


def published_values(device_id: str, code: str = "scaps", data: Optional[Dict] = None) -> Optional[Dict]:
    """Published Voc, Jsc, FF, PCE for code 'scaps' or 'wxamps' (None if absent)."""
    data = data or load_published()
    row = data["devices"][device_id].get(code)
    if row is None:
        return None
    return dict(zip(("Voc", "Jsc", "FF", "PCE"), row))


def compare_device(device_id: str, data: Optional[Dict] = None, **stack_kw) -> Dict:
    """Simulate one published cell at its published inputs and compare."""
    data = data or load_published()
    spec = published_stack(device_id, data, **stack_kw)
    m = light_metrics(spec, refine=True)
    dev = data["devices"][device_id]
    out = {"device": device_id, "etl": dev["etl"], "htl": dev["htl"],
           "d_etl": spec.d_etl, "d_htl": spec.d_htl, "d_abs": spec.d_abs,
           "Jsc": m["Jsc"], "Voc": m["Voc"], "FF": m["FF"] * 100, "PCE": m["PCE"],
           "n_converged": m["n_converged"], "extraction": m["extraction"],
           "criteria": CRITERIA}
    for code in ("scaps", "wxamps"):
        pub = published_values(device_id, code, data)
        if pub is None:
            continue
        r = dict(pub)
        r["dJsc_pct"] = (m["Jsc"] / pub["Jsc"] - 1) * 100
        r["dVoc_mV"] = (m["Voc"] - pub["Voc"]) * 1000
        r["dFF_pts"] = m["FF"] * 100 - pub["FF"]
        r["dPCE_pts"] = m["PCE"] - pub["PCE"]
        r["pass"] = bool(abs(r["dJsc_pct"]) <= CRITERIA["Jsc_pct"]
                         and abs(r["dVoc_mV"]) <= CRITERIA["Voc_mV"]
                         and abs(r["dFF_pts"]) <= CRITERIA["FF_pts"])
        out[code] = r
    if "pce_text" in dev:
        out["pce_text"] = dev["pce_text"]
        out["dPCE_text_pts"] = m["PCE"] - dev["pce_text"]
    return out


def contact_reduction_check(device_id: str = "D2", data: Optional[Dict] = None) -> Dict:
    """Metal contacts whose work functions equal the doped Fermi levels must give
    back the ohmic-contact result (consistency check of the contact model)."""
    spec = published_stack(device_id, data)
    wf = (dds.doped_fermi_work_function(spec.htl), dds.doped_fermi_work_function(spec.etl))
    s_metal = copy.copy(spec)
    s_metal.contacts = {"wf_left": wf[0], "wf_right": wf[1]}
    s_ohm = copy.copy(spec)
    s_ohm.contacts = None
    a, b = _triple(s_metal), _triple(s_ohm)
    return {"wf_used": list(wf), "metal": a.tolist(), "ohmic": b.tolist(),
            "max_rel_diff": float(np.max(np.abs(a / b - 1)))}


# ═════════════════════════════════════════════════════════════════════════════
# THICKNESS IDENTIFIABILITY AND BLIND RECOVERY
# ═════════════════════════════════════════════════════════════════════════════
def thickness_elasticity(spec: StackSpec, step: float = STEP, refine: bool = True) -> Dict:
    """S_O,d = d ln O / d ln d for O = Jsc, Voc, FF, and the thickness score."""
    up = _triple(spec.with_thickness(spec.d_abs * np.exp(step)), refine)
    dn = _triple(spec.with_thickness(spec.d_abs * np.exp(-step)), refine)
    S = (np.log(up) - np.log(dn)) / (2 * step)
    return {"S_Jsc_d": float(S[0]), "S_Voc_d": float(S[1]), "S_FF_d": float(S[2]),
            "score_d": float(np.sqrt(np.sum(S ** 2))), "step": step}


def thickness_grid(n_points: int = 41, d_lo: float = D_LO, d_hi: float = D_HI) -> np.ndarray:
    return np.logspace(np.log10(d_lo), np.log10(d_hi), int(n_points))


def tabulate_thickness(spec: StackSpec, grid: Optional[Sequence[float]] = None,
                       refine: bool = True, progress=None) -> Dict:
    """Jsc, Voc, FF on a thickness grid. `progress(i, n)` is called per point."""
    grid = thickness_grid() if grid is None else np.asarray(grid, float)
    tab = []
    for i, d in enumerate(grid):
        tab.append(_triple(spec.with_thickness(d), refine))
        if progress is not None:
            progress(i + 1, len(grid))
    tab = np.array(tab)
    return {"grid": grid, "table": tab, "n_valid": int(np.all(np.isfinite(tab), axis=1).sum())}


def recover_thickness(table: Dict, measured: Sequence[float]) -> Dict:
    """Blind thickness from measured (Jsc mA/cm2, Voc V, FF 0-1) and a table
    from `tabulate_thickness`."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import minimize_scalar
    grid, tab = np.asarray(table["grid"]), np.asarray(table["table"])
    ok = np.all(np.isfinite(tab), axis=1)
    if ok.sum() < 4:
        raise RuntimeError("fewer than four converged thickness points")
    g = grid[ok]
    sp = CubicSpline(np.log10(g), np.log(tab[ok]), axis=0)
    meas = np.asarray(measured, float)

    def loss(ld):
        o = np.exp(sp(ld))
        return float(np.sum(((o - meas) / np.abs(meas)) ** 2))
    lo_w, hi_w = np.log10(g[0]), np.log10(g[-1])
    pre = np.linspace(lo_w, hi_w, 90)
    best = min(pre, key=loss)
    lo, hi = max(best - 0.04, lo_w), min(best + 0.04, hi_w)
    ld = minimize_scalar(loss, bounds=(lo, hi), method="bounded", options={"xatol": 1e-6}).x
    d_rec = float(10 ** ld)
    fit = np.exp(sp(ld))
    return {"recovered_d_nm": d_rec,
            "at_window_edge": bool(d_rec < 1.02 * g[0] or d_rec > 0.98 * g[-1]),
            "window_nm": [float(g[0]), float(g[-1])],
            "fit_Jsc": float(fit[0]), "fit_Voc": float(fit[1]), "fit_FF": float(fit[2]),
            "resid_pct": [float(x) for x in (fit / meas - 1) * 100],
            "loss": float(loss(ld)),
            "loss_curve": {"d_nm": (10 ** pre).tolist(), "loss": [loss(x) for x in pre]}}
