"""
Stability and Degradation (ISOS protocols)
==========================================
Stability, not efficiency, is the binding constraint on perovskite
commercialisation.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from physics.degradation import (ISOS, DegradationParams, acceleration_factor,
                                 degradation_curve, degradation_identifiability,
                                 fit_arrhenius, lifetime_metrics,
                                 project_lifetime)

st.set_page_config(page_title="Stability", layout="wide")

from ui.theme import apply_theme, page_header, render_footer, callout
apply_theme()
page_header("Stability and Degradation", "Operational lifetime modelling under the internationally agreed ISOS protocols, with acceleration factors and projection intervals.", "Reliability")
with st.sidebar:
    st.header("Degradation kinetics")
    st.caption("Defaults are order-of-magnitude for an encapsulated triple-cation "
               "device. Calibrate against your own decay curves.")
    A_b = st.slider("Burn-in loss fraction", 0.0, 0.30, 0.08, 0.01)
    tau_b = st.slider("Burn-in time constant (h)", 1.0, 500.0, 40.0, 1.0)
    Ea_i = st.slider("Intrinsic Ea (eV)", 0.3, 1.5, 0.85, 0.01)
    Ea_rh = st.slider("Moisture Ea (eV)", 0.2, 1.2, 0.60, 0.01)
    n_peck = st.slider("Peck humidity exponent n", 1.0, 4.0, 2.7, 0.1,
                       help="Peck, IRPS (1986), doi:10.1109/IRPS.1986.362110")
    Ea_ph = st.slider("Photo Ea (eV)", 0.05, 0.8, 0.30, 0.01,
                      help="Ion-migration-like; Eames et al., Nat. Commun. 6 (2015) 7497")

dp = DegradationParams(A_burnin=A_b, tau_burnin_h=tau_b, Ea_intr=Ea_i,
                       Ea_RH=Ea_rh, n_peck=n_peck, Ea_photo=Ea_ph)

t1, t2, t3, t4 = st.tabs(["ISOS protocols", "Arrhenius projection",
                          "Acceleration factors", "What can a test determine?"])

# ------------------------------------------------------------------ tab 1
with t1:
    st.subheader("Decay under ISOS protocols")
    picks = st.multiselect("Protocols", list(ISOS.keys()),
                           default=["ISOS-D-1", "ISOS-L-2", "ISOS-D-3"],
                           format_func=lambda k: f"{k} — {ISOS[k].label}")
    hmax = st.slider("Duration (hours)", 100, 20000, 2000, 100)
    t = np.linspace(0, hmax, 1500)
    fig = go.Figure()
    rows = []
    for k in picks:
        pr = ISOS[k]
        c = degradation_curve(pr, dp, t)
        fig.add_trace(go.Scatter(x=t, y=c["P"] * 100, name=f"{k}", mode="lines"))
        m = lifetime_metrics(pr, dp)
        rows.append(dict(protocol=k, condition=pr.label,
                         T_C=pr.T_C, RH_pct=pr.RH_pct, suns=pr.illumination_suns,
                         T80_h=round(m["T80_h"], 1) if np.isfinite(m["T80_h"]) else None,
                         T80_years=round(m["T80_years"], 3) if np.isfinite(m["T80_years"]) else None,
                         Ts80_h=round(m["Ts80_h"], 1) if np.isfinite(m["Ts80_h"]) else None))
    fig.add_hline(y=80, line_dash="dash", annotation_text="T80")
    fig.update_layout(xaxis_title="time (h)", yaxis_title="normalised PCE (%)",
                      height=420, margin=dict(t=25))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("T80 = time to 80% of initial. Ts80 = time to 80% of the stabilised "
               "value after burn-in — the ISOS consensus metric, because burn-in "
               "and long-term decay are different mechanisms.")

# ------------------------------------------------------------------ tab 2
with t2:
    st.subheader("Arrhenius lifetime projection")
    st.caption("Enter measured T80 at several stress temperatures.")
    default = pd.DataFrame({"T_C": [85.0, 75.0, 65.0, 55.0],
                            "T80_hours": [500.0, 1000.0, 2200.0, 4600.0]})
    ed = st.data_editor(default, num_rows="dynamic", width="stretch")
    Ttarget = st.slider("Project to operating temperature (C)", 10, 60, 35, 1)
    if len(ed) >= 2:
        try:
            fit = fit_arrhenius(ed["T_C"].tolist(), ed["T80_hours"].tolist())
            c1, c2, c3 = st.columns(3)
            c1.metric("Activation energy", f"{fit['Ea_eV']:.3f} eV",
                      delta=(f"± {fit['se_Ea_eV']:.3f}"
                             if np.isfinite(fit.get("se_Ea_eV", np.nan)) else None))
            c2.metric("R²", f"{fit['r2']:.4f}" if np.isfinite(fit["r2"]) else "n/a")
            c3.metric("Points", fit["n_points"])
            if fit["warning"]:
                st.warning(fit["warning"])
            ref_T = float(min(ed["T_C"]))
            ref_t = float(ed.loc[ed["T_C"].idxmin(), "T80_hours"])
            pj = project_lifetime(fit["Ea_eV"], ref_t, ref_T, Ttarget,
                                  fit.get("se_Ea_eV", 0.0) or 0.0)
            st.metric(f"Projected T80 at {Ttarget} C",
                      f"{pj['t80_years']:.2f} years",
                      delta=f"[{pj['lo_years']:.2f} – {pj['hi_years']:.2f}]")
            if pj["warning"]:
                st.warning(pj["warning"])
            xs = 1.0 / (8.617333262e-5 * (np.array(ed["T_C"]) + 273.15))
            f = go.Figure()
            f.add_trace(go.Scatter(x=xs, y=np.log(ed["T80_hours"]), mode="markers",
                                   name="measured", marker=dict(size=10)))
            xr = np.linspace(xs.min() * 0.98, xs.max() * 1.02, 50)
            f.add_trace(go.Scatter(x=xr, y=fit["Ea_eV"] * xr + fit["lnA"],
                                   mode="lines", name="Arrhenius fit"))
            f.update_layout(xaxis_title="1/kT (1/eV)", yaxis_title="ln T80 (h)",
                            height=360, margin=dict(t=20))
            st.plotly_chart(f, width="stretch")
        except Exception as e:
            st.error(str(e))

# ------------------------------------------------------------------ tab 3
with t3:
    st.subheader("Acceleration factor (Arrhenius × Peck)")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Stress condition**")
        Ts = st.slider("T stress (C)", 25, 110, 85, 1)
        RHs = st.slider("RH stress (%)", 0, 95, 85, 1)
    with c2:
        st.markdown("**Use condition**")
        Tu = st.slider("T use (C)", 5, 60, 35, 1)
        RHu = st.slider("RH use (%)", 0, 95, 60, 1)
    af = acceleration_factor(dp, (Ts, RHs), (Tu, RHu))
    m1, m2, m3 = st.columns(3)
    m1.metric("Thermal AF", f"{af['AF_thermal']:.1f}×")
    m2.metric("Humidity AF", f"{af['AF_humidity']:.1f}×")
    m3.metric("Total AF", f"{af['AF_total']:.0f}×")
    hrs = st.number_input("Hours survived at stress", 1.0, 1e5, 1000.0, 10.0)
    st.metric("Equivalent time at use condition",
              f"{hrs*af['AF_total']/8766:.1f} years")
    st.warning(af["note"])
    st.caption("Peck, D. S., IEEE IRPS (1986) 44, doi:10.1109/IRPS.1986.362110")

# ------------------------------------------------------------------ tab 4
with t4:
    st.subheader("Which degradation parameters does a test actually determine?")
    st.caption("The identifiability question, asked of the kinetics rather than "
               "the device. Fitting a decay curve does not automatically mean the "
               "fitted rate constants were measured.")
    pk = st.selectbox("Protocol", list(ISOS.keys()), index=4,
                      format_func=lambda k: f"{k} — {ISOS[k].label}")
    pts = st.text_input("Sampling times (h, comma separated)",
                        "100, 300, 600, 1000")
    try:
        times = [float(x) for x in pts.split(",") if x.strip()]
        rows = degradation_identifiability(dp, ISOS[pk], times)
        df = pd.DataFrame([{
            "parameter": r["parameter"],
            "sensitivity score": round(r["score"], 4),
            "predicted rel. error (%)": (round(r["rel_sigma_pct"], 1)
                                         if np.isfinite(r["rel_sigma_pct"]) else None),
            "determined?": "yes" if r["identifiable"] else "no",
        } for r in rows])
        st.dataframe(df, width="stretch", hide_index=True)
        n_ok = sum(1 for r in rows if r["identifiable"])
        if n_ok < 3:
            st.warning(
                f"Only {n_ok} of {len(rows)} kinetic parameters are determined by a "
                "single isothermal run. Activation energies in particular need a "
                "multi-temperature campaign: one curve cannot separate a rate "
                "constant from its temperature dependence.")
    except Exception as e:
        st.error(str(e))

render_footer()
