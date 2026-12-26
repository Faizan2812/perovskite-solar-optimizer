"""
Strictly converged drift-diffusion solves
=========================================
Same mesh, generation, boundary conditions, Scharfetter-Gummel fluxes, bulk and
interface recombination as `physics.dd_solver`, so the discrete equations are
identical. Two numerical points differ:

  * recombination is linearised in the unknown density and placed on the
    diagonal (Newton form), which keeps the iteration stable near open circuit
    for absorbers with strong recombination;
  * a voltage point is accepted only when the potential has settled to TOL_PSI
    and the total current is the same at every mesh edge to within TOL_J
    (absolute) or TOL_REL (relative to the current), whichever is larger.

Voc is the root of J(V) = 0 and the maximum-power point is found by a bounded
search, both with further solves, so Voc and FF vary smoothly with every
material property. This matters when small sensitivities are calculated
(`physics.identifiability`). For design work the standard solver is sufficient.
"""
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq, minimize_scalar

import physics.dd_solver as dds
from physics.device import _dd_beer_lambert_generation

N_V = 26          # voltage points of the light J-V sweep
TOL_PSI, TOL_J, TOL_REL, T = 1e-9, 1e-4, 1e-6, 300.0      # V, mA/cm2, -, K


def _continuity(mesh, xi, mu, sign, dens, other, G, left, right, kind, ni):
    q, VT = dds.Q, dds.K_B * T / dds.Q
    dx = np.diff(mesh.x)
    co = q * 0.5 * (mu[:-1] + mu[1:]) * VT / dx
    Bp, Bm = dds.bernoulli(xi), dds.bernoulli(-xi)
    dxa = 0.5 * (dx[:-1] + dx[1:])
    a, b, c = co[:-1] * Bm[:-1] / dxa, -(co[1:] * Bm[1:] + co[:-1] * Bp[:-1]) / dxa, co[1:] * Bp[1:] / dxa

    def R(z):
        n, p = (z, other) if kind == "n" else (other, z)
        r_ = dds.net_recombination(n, p, ni, mesh.tau_n, mesh.tau_p, mesh.B_rad, mesh.Cn, mesh.Cp)
        for f in (mesh.interfaces or []):
            if f.get("active", False):
                k = f["node_index"]
                if 0 < k < len(n) - 1:
                    r_[k] += dds.interface_recombination_rate(n[k], p[k], ni[k], f["S_n"], f["S_p"]) / dxa[k - 1]
        return r_
    N = len(dens)
    z = dens.copy()
    for _ in range(30):
        h = 1e-4 * z
        r0 = R(z)
        dR = np.maximum((R(z + h) - R(z - h)) / (2 * h), 0.0)
        A = np.zeros((3, N)); rhs = np.zeros(N)
        A[1, 0] = A[1, -1] = 1.0
        rhs[0], rhs[-1] = left, right
        A[2, :-2] = a; A[1, 1:-1] = b - q * dR[1:-1]; A[0, 2:] = c
        rhs[1:-1] = q * (r0 - dR * z - G)[1:-1]
        s = np.abs(A[1]); A[1] /= s; rhs /= s; A[0, 1:] /= s[:-1]; A[2, :-1] /= s[1:]
        new = np.clip(solve_banded((1, 1), A, rhs), 1e-20, 1e22)
        ch = np.max(np.abs(np.log(new / z)))
        z = new
        if ch < 1e-9:
            break
    return z


def solve(mesh, G, V, h, e, start=None, max_iter=400, tol_j=None):
    """One voltage point: (current density in mA/cm2, photocurrent positive; edge-to-edge
    spread of the current; iterations; state for warm starts)."""
    tol_j = TOL_J if tol_j is None else tol_j
    VT = dds.K_B * T / dds.Q
    bc = dds.ohmic_bc(h, e, V, T)
    if start is None:
        psi, n, p = dds.initial_guess(mesh, bc, T)
    else:
        psi, n, p = (s.copy() for s in start)
        psi[0], psi[-1] = bc["psi_left"], bc["psi_right"]
        n[0], n[-1], p[0], p[-1] = bc["n_left"], bc["n_right"], bc["p_left"], bc["p_right"]
    ni = dds.intrinsic_density(mesh.Nc, mesh.Nv, mesh.Eg, T)
    ln, lp = np.diff(np.log(mesh.Nc)), np.diff(np.log(mesh.Nv))
    dchi, dEg = np.diff(mesh.chi), np.diff(mesh.Eg)
    small = 0
    for it in range(1, max_iter + 1):
        old = psi
        psi, n, p = dds.solve_poisson_newton(mesh, psi, n, p, bc, T, max_iter=20, tol=1e-11)
        dp = np.diff(psi)
        n = _continuity(mesh, (dp + dchi) / VT + ln, mesh.mu_n, 1, n, p, G, bc["n_left"], bc["n_right"], "n", ni)
        p = _continuity(mesh, (-dp - dchi - dEg) / VT + lp, mesh.mu_p, -1, p, n, G, bc["p_left"], bc["p_right"], "p", ni)
        small = small + 1 if np.max(np.abs(psi - old)) < TOL_PSI else 0
        if small >= 1:
            Jn, Jp = dds.sg_currents(mesh, psi, n, p, T)
            E = -(Jn + Jp) * 1e3
            if np.ptp(E) < max(tol_j, TOL_REL * abs(np.median(E))):
                break
    Jn, Jp = dds.sg_currents(mesh, psi, n, p, T)
    E = -(Jn + Jp) * 1e3
    return float(np.median(E)), float(np.ptp(E)), it, (psi, n, p)


def setup(htl, absorber, etl, d_htl, d_abs, d_etl, Nt):
    """Mesh and Beer-Lambert generation of an HTL / absorber / ETL stack (nm, cm-3)."""
    m = dds.build_mesh([htl, absorber, etl], [d_htl, d_abs, d_etl],
                       Nt_override=[None, Nt, None], T=T)
    return m, _dd_beer_lambert_generation(m, absorber)


def sweep(htl, absorber, etl, d_htl, d_abs, d_etl, Nt, extra=1):
    """Current on a 26-point voltage grid (0 to 0.95 Eg), stopped `extra` points past Voc."""
    m, G = setup(htl, absorber, etl, d_htl, d_abs, d_etl, Nt)
    h, e = htl, etl
    V = np.linspace(0.0, 0.95 * absorber.Eg, N_V)
    J, st, sp, s, past = [], [], [], None, 0
    for v in V:
        j, ptp, it, s = solve(m, G, v, h, e, s)
        J.append(j); st.append(s); sp.append(ptp)
        past += j < 0
        if past >= extra:
            break
    return V[:len(J)], np.array(J), st, np.array(sp), (m, G, h, e)


def light_jv(htl, absorber, etl, d_htl, d_abs, d_etl, Nt, details=False):
    """Jsc (mA/cm2), Voc (V), FF; with details also Vmp and the largest edge-to-edge current spread."""
    V, J, st, sp, (m, G, h, e) = sweep(
        htl, absorber, etl, d_htl, d_abs, d_etl, Nt)
    worst = [sp.max()]
    k = len(J) - 1
    if not J[k] < 0:
        raise RuntimeError("open-circuit voltage not bracketed by the sweep")

    def cur(v):
        q = max(int(np.searchsorted(V, v, side="right")) - 1, 0)
        j, ptp, _, _ = solve(m, G, v, h, e, st[q])
        worst[0] = max(worst[0], ptp)
        return j
    Voc = brentq(cur, V[k - 1], V[k], xtol=1e-7)
    i = int(np.argmax(V * J))
    r = minimize_scalar(lambda v: -v * cur(v), bounds=(V[max(i - 1, 0)], min(V[i + 1], Voc)), method="bounded",
                        options={"xatol": 1e-5})
    if worst[0] > 0.01 * max(J[0], 1e-3) / 10:
        raise RuntimeError(f"current not uniform across the device (spread {worst[0]:.1e} mA/cm2)")
    o = np.array([J[0], Voc, -r.fun / (J[0] * Voc)])
    return (o, float(r.x), worst[0]) if details else o
