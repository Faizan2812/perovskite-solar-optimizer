"""Tests for the heterojunction density-of-states fix, the metal-contact model
and the published-data check (physics/published_validation.py)."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from physics import dd_solver as dds                      # noqa: E402
from physics import published_validation as pv            # noqa: E402


# ───────────────────────── solver: DOS term at heterojunctions ──────────────
def test_dark_equilibrium_has_no_current_across_dos_steps():
    """At V = 0 in the dark a device is in equilibrium: no current and flat
    quasi-Fermi levels, even where Nc and Nv jump between layers. Without the
    ln(N) term in the Scharfetter-Gummel argument, the D2 stack (Nv 1.8e19 ->
    8.2e20, Nc 1.1e20 -> 2e18) showed 0.1 eV quasi-Fermi-level jumps and a
    spurious current."""
    spec = pv.published_stack("D2", contacts=False, interfaces=False, etl_light=False)
    assert spec.htl.Nv != spec.absorber.Nv and spec.absorber.Nc != spec.etl.Nc
    mesh, _ = pv._mesh_and_G(spec)
    r = dds.solve_dd(mesh, np.zeros(mesh.N), 0.0, spec.htl, spec.etl, 300.0, max_gummel=60)
    assert r.converged
    assert abs(r.J_total) < 1e-10        # A/cm2 (1.2e-8 before the fix)
    # majority-carrier quasi-Fermi levels are flat across both junctions (the bug
    # gave 0.10 eV jumps here); minority densities below ~1e-12 cm-3 in the
    # transport layers are at rounding level and are not tested
    L = mesh.layer
    assert np.ptp(r.E_Fp[L < 2]) < 1e-6      # holes: HTL and absorber, eV
    assert np.ptp(r.E_Fn[L > 0]) < 1e-6      # electrons: absorber and ETL, eV


def test_sg_currents_vanish_for_equilibrium_profile_with_dos_step():
    """Direct check of sg_currents: carrier densities in equilibrium with a
    common Fermi level carry zero current across a DOS discontinuity."""
    spec = pv.published_stack("D2", contacts=False, interfaces=False, etl_light=False)
    mesh, _ = pv._mesh_and_G(spec)
    psi = np.linspace(-4.5, -4.0, mesh.N)
    kT = dds.K_B * 300.0 / dds.Q
    Ec = -psi - mesh.chi
    Ev = Ec - mesh.Eg
    n = mesh.Nc * np.exp(-Ec / kT)          # E_F = 0 everywhere
    p = mesh.Nv * np.exp(Ev / kT)
    Jn, Jp = dds.sg_currents(mesh, psi, n, p)
    # each edge's current relative to the size of one of its two flux terms
    # (about 1e-14 with the DOS term, about 2 without it)
    h = np.diff(mesh.x)
    mun = 0.5 * (mesh.mu_n[1:] + mesh.mu_n[:-1])
    mup = 0.5 * (mesh.mu_p[1:] + mesh.mu_p[:-1])
    tn = dds.Q * mun * kT * np.maximum(n[1:], n[:-1]) / h
    tp = dds.Q * mup * kT * np.maximum(p[1:], p[:-1]) / h
    assert np.max(np.abs(Jn) / tn) < 1e-10
    assert np.max(np.abs(Jp) / tp) < 1e-10


# ───────────────────────── solver: metal contacts ───────────────────────────
@pytest.mark.parametrize("V", [0.0, 0.5, 0.9])
def test_metal_contacts_reduce_to_ohmic_at_doped_fermi_level(V):
    spec = pv.published_stack("D2")
    wl = dds.doped_fermi_work_function(spec.htl)
    wr = dds.doped_fermi_work_function(spec.etl)
    a = dds.ohmic_bc(spec.htl, spec.etl, V)
    b = dds.contact_bc(spec.htl, spec.etl, V, contacts={"wf_left": wl, "wf_right": wr})
    for k in ("psi_left", "psi_right", "n_left", "n_right", "p_left", "p_right", "Vbi"):
        assert b[k] == pytest.approx(a[k], rel=1e-9, abs=1e-12), k


def test_contact_bc_default_is_ohmic():
    spec = pv.published_stack("D2")
    assert dds.contact_bc(spec.htl, spec.etl, 0.3) == dds.ohmic_bc(spec.htl, spec.etl, 0.3)
    assert dds.contact_bc(spec.htl, spec.etl, 0.3, contacts="ohmic") == dds.ohmic_bc(spec.htl, spec.etl, 0.3)


def test_metal_contact_built_in_potential_is_work_function_difference():
    spec = pv.published_stack("D2")
    bc = dds.metal_contact_bc(spec.htl, spec.etl, 0.0, 5.1, 4.0)
    assert bc["Vbi"] == pytest.approx(1.1)


# ───────────────────────── published data file ──────────────────────────────
def test_published_data_file_is_complete_and_cited():
    d = pv.load_published()
    assert d["reference"]["doi"] == "10.1021/acsomega.2c05912"
    db = json.load(open(os.path.join(ROOT, "data", "materials_database.json")))
    assert "10.1021/acsomega.2c05912" in json.dumps(db)
    assert pv.published_devices(d) == ["D1", "D2", "D3", "D4", "D5", "D6", "D8", "D9", "D10"]
    for k in ("D1", "D2", "D3", "D4", "D5", "D6"):
        for code in ("scaps", "wxamps"):
            v = pv.published_values(k, code, d)
            assert set(v) == {"Voc", "Jsc", "FF", "PCE"}
            assert v["PCE"] == pytest.approx(v["Voc"] * v["Jsc"] * v["FF"] / 100, rel=0.01)
    assert pv.published_values("D10", "scaps", d) is None


def test_interface_velocity():
    assert pv.interface_velocity(1e-17, 1e10) == pytest.approx(1.0)
    assert pv.interface_velocity(1e-18, 1e10, v_th=1e7) == pytest.approx(0.1)


# ───────────────────────── recovery algorithm (no solver) ───────────────────
def _synthetic_table():
    grid = pv.thickness_grid(41)
    J = 22.0 * (1 - np.exp(-grid / 250.0))
    V = 1.0 - 0.02 * np.log(grid / 800.0)
    F = 0.85 - 0.03 * np.log(grid / 800.0)
    return {"grid": grid, "table": np.column_stack([J, V, F])}


@pytest.mark.parametrize("d_true", [350.0, 640.0, 1100.0])
def test_recover_thickness_exact_on_synthetic_table(d_true):
    t = _synthetic_table()
    meas = [22.0 * (1 - np.exp(-d_true / 250.0)), 1.0 - 0.02 * np.log(d_true / 800.0),
            0.85 - 0.03 * np.log(d_true / 800.0)]
    r = pv.recover_thickness(t, meas)
    assert r["recovered_d_nm"] == pytest.approx(d_true, rel=2e-3)
    assert not r["at_window_edge"]
    assert max(abs(x) for x in r["resid_pct"]) < 0.05


def test_recover_thickness_flags_window_edge():
    t = _synthetic_table()
    d = 2000.0                                    # outside 300-1300 nm
    meas = [22.0 * (1 - np.exp(-d / 250.0)), 1.0 - 0.02 * np.log(d / 800.0),
            0.85 - 0.03 * np.log(d / 800.0)]
    r = pv.recover_thickness(t, meas)
    assert r["at_window_edge"]


# ───────────────────────── solver against the published stack ───────────────
def test_published_d2_reproduces_scaps_without_tuning():
    """D2 (ITO/TiO2/CsPbI3/CBTS/Au) at the published inputs passes all three
    criteria against SCAPS-1D Table 4 (Voc 0.997 V, Jsc 21.07, FF 85.21)."""
    r = pv.compare_device("D2")
    assert r["n_converged"] >= 15        # points far above Voc may not converge
    assert r["extraction"] == "refined"
    assert r["Voc"] == pytest.approx(1.0079, abs=0.002)
    assert r["Jsc"] == pytest.approx(20.79, abs=0.05)
    assert r["scaps"]["pass"]


def test_contact_reduction_check_on_full_solve():
    c = pv.contact_reduction_check("D2")
    assert c["max_rel_diff"] < 1e-6


def test_published_check_artifact_is_not_stale():
    """The page shows artifacts/published_check_hossain2022.json; its D2 row must
    match what the solver gives now (regenerate with
    scripts/run_published_check.py if this fails)."""
    path = os.path.join(ROOT, "artifacts", "published_check_hossain2022.json")
    art = json.load(open(path))
    row = next(r for r in art["compare"] if r["device"] == "D2")
    now = pv.compare_device("D2")
    for k in ("Jsc", "Voc", "FF", "PCE"):
        assert now[k] == pytest.approx(row[k], rel=1e-6), k
    assert art["tuned_parameters"] == []
