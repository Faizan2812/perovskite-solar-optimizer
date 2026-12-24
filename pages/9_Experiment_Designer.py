"""
Characterization Experiment Designer
====================================
Answers the question an experimentalist actually has: which measurement
should I run next, and what will it buy me?
"""
import numpy as np
import pandas as pd
import streamlit as st

from physics.observables import (MODALITIES, PARAM_LABELS, PARAM_NAMES,
                                 DeviceParams)
from physics.experiment_design import (elasticity_matrix, exhaustive_best_set,
                                       greedy_campaign, parameter_uncertainty,
                                       recommend_next)
from utils.reporting import from_experiment_design

st.set_page_config(page_title="Experiment Designer", layout="wide")

from ui.theme import apply_theme, page_header, render_footer, callout
apply_theme()
page_header("Characterisation Experiment Designer", "A single light current-voltage curve constrains only two of six material parameters. This page determines which measurement to perform next, and what each one adds.", "Measurement Design")
# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Device under study")
    Eg = st.slider("Band gap Eg (eV)", 1.0, 2.3, 1.60, 0.01)
    d = st.slider("Absorber thickness d (nm)", 100, 1500, 500, 10)
    mu = st.select_slider("Mobility (cm2/Vs)",
                          options=[0.01, 0.1, 1.0, 10.0, 50.0], value=1.0)
    Nt = st.select_slider("Trap density (cm-3)",
                          options=[1e13, 1e14, 1e15, 1e16, 1e17], value=1e15,
                          format_func=lambda v: f"{v:.0e}")
    eps_r = st.slider("Relative permittivity", 5.0, 60.0, 25.0, 0.5)
    NA = st.select_slider("Doping NA (cm-3)",
                          options=[1e14, 1e15, 1e16, 1e17, 1e18], value=1e16,
                          format_func=lambda v: f"{v:.0e}")
    S_surf = st.select_slider("Surface recombination (cm/s)",
                              options=[1.0, 10.0, 100.0, 1e3, 1e4], value=100.0,
                              format_func=lambda v: f"{v:.0e}")
    st.divider()
    noise = st.slider("Relative measurement noise", 0.001, 0.10, 0.01, 0.001,
                      help="Sets the Cramer-Rao bound. 1% is a good laboratory default.")
    st.divider()
    st.markdown("**Target parameters**")
    targets = st.multiselect("Parameters you want to recover",
                             PARAM_NAMES, default=PARAM_NAMES,
                             format_func=lambda p: PARAM_LABELS[p])

params = DeviceParams(Eg=Eg, d=float(d), mu=mu, Nt=Nt, eps_r=eps_r,
                      NA=NA, S_surf=S_surf)
targets = targets or PARAM_NAMES

tab1, tab2, tab3, tab4 = st.tabs(
    ["Measurement set", "What to run next", "Campaign planner", "Modality library"])

# ----------------------------------------------------------------- tab 1
with tab1:
    st.subheader("What does my current measurement set determine?")
    have = st.multiselect(
        "Measurements already performed",
        list(MODALITIES.keys()), default=["light_jv"],
        format_func=lambda k: MODALITIES[k].label)

    if not have:
        st.info("Select at least one measurement.")
    else:
        er = elasticity_matrix(params, have, targets)
        rows = parameter_uncertainty(params, have, targets, noise=noise)

        c1, c2, c3 = st.columns(3)
        n_ok = sum(1 for r in rows if r["recoverable"])
        c1.metric("Parameters determined", f"{n_ok} of {len(targets)}")
        c2.metric("Independent combinations", er.n_identifiable)
        cond = er.condition_number
        c3.metric("Condition number",
                  "inf (singular)" if not np.isfinite(cond) else f"{cond:.3g}")

        if n_ok < len(targets):
            missing = [r["label"] for r in rows if not r["recoverable"]]
            st.warning(
                "Not determined by this measurement set: " + ", ".join(missing)
                + ". Any value fitted for these is a bound, not a measurement. "
                  "See the next tab for what would fix it.")

        df = pd.DataFrame([{
            "parameter": r["label"],
            "identifiability score": round(r["score"], 4),
            "predicted rel. error (%)": (round(r["rel_sigma_pct"], 2)
                                         if np.isfinite(r["rel_sigma_pct"]) else None),
            "verdict": "recoverable" if r["recoverable"] else "not determined",
        } for r in rows])
        st.dataframe(df, width="stretch", hide_index=True)
        st.caption("Predicted error is the Cramer-Rao lower bound: the best any "
                   "unbiased estimator can achieve with this experiment.")

        with st.expander("Elasticity matrix (d ln observable / d ln parameter)"):
            S = pd.DataFrame(er.S, index=er.obs_names,
                             columns=[PARAM_LABELS[p] for p in er.par_names])
            st.dataframe(S.style.format("{:.4f}").background_gradient(
                cmap="RdBu_r", vmin=-3, vmax=3), width="stretch")

        with st.expander("Uncertainty-first report"):
            rep = from_experiment_design(params, have, targets, noise=noise)
            st.markdown(rep.summary())
            st.markdown(rep.to_markdown())

# ----------------------------------------------------------------- tab 2
with tab2:
    st.subheader("Which measurement should I run next?")
    have2 = st.multiselect(
        "Already performed", list(MODALITIES.keys()), default=["light_jv"],
        format_func=lambda k: MODALITIES[k].label, key="have2")
    recs = recommend_next(params, have2, par_names=targets, noise=noise)
    if not recs:
        st.success("Every available modality has been performed.")
    else:
        st.dataframe(pd.DataFrame([{
            "measurement": r.label,
            "information gain": round(r.gain, 2),
            "instrument time (h)": r.cost_hours,
            "gain per hour": round(r.gain_per_hour, 2),
            "newly determines": ", ".join(r.newly_identified) or "-",
        } for r in recs]), width="stretch", hide_index=True)

        best = recs[0]
        st.success(
            f"**Run {best.label} next.** Information gain {best.gain:.1f} "
            f"for {best.cost_hours:g} h of instrument time"
            + (f", which newly determines: {', '.join(best.newly_identified)}."
               if best.newly_identified else "."))
        st.caption(f"Source for this modality: {best.citation}")
        st.caption("Information gain is the increase in log det of the Fisher "
                   "information (D-optimality). Atkinson & Donev, Optimum "
                   "Experimental Designs, OUP (1992).")

# ----------------------------------------------------------------- tab 3
with tab3:
    st.subheader("Plan a campaign under a time budget")
    budget = st.slider("Instrument time available (hours)", 0.5, 12.0, 4.0, 0.5)
    start = st.multiselect("Starting point", list(MODALITIES.keys()),
                           default=["light_jv"],
                           format_func=lambda k: MODALITIES[k].label, key="start")
    if st.button("Build campaign", type="primary"):
        camp = greedy_campaign(params, targets, budget_hours=budget,
                               start=start or ["light_jv"], noise=noise)
        st.write(f"**Campaign:** " +
                 " -> ".join(MODALITIES[k].label for k in camp["campaign"])
                 + f"  ({camp['hours']:.1f} h)")
        if camp["trace"]:
            st.dataframe(pd.DataFrame([{
                "added": t["added"], "cost (h)": t["cost_h"],
                "cumulative (h)": round(t["cum_hours"], 2),
                "gain": round(t["gain"], 2),
                "newly determines": ", ".join(t["newly_identified"]) or "-",
            } for t in camp["trace"]]), width="stretch", hide_index=True)

        final_rows = parameter_uncertainty(params, camp["campaign"], targets, noise=noise)
        n_ok = sum(1 for r in final_rows if r["recoverable"])
        st.metric("Determined after campaign", f"{n_ok} of {len(targets)}")

        with st.expander("Check the greedy heuristic against exhaustive search"):
            ex = exhaustive_best_set(params, max_size=3, par_names=targets,
                                     budget_hours=budget, noise=noise)
            st.dataframe(pd.DataFrame([{
                "measurement set": ", ".join(MODALITIES[k].label for k in d["set"]),
                "hours": d["hours"], "log det F": round(d["logdetF"], 2),
            } for d in ex[:10]]), width="stretch", hide_index=True)
            st.caption("Greedy selection is a heuristic. For small menus the true "
                       "optimum is computable, and is shown here so the heuristic "
                       "can be audited rather than trusted.")

# ----------------------------------------------------------------- tab 4
with tab4:
    st.subheader("Modality library")
    st.caption("Every measurement model is reduced-order and analytic: built to "
               "expose parameter sensitivity structure, not to replace a full "
               "transient solver. Instrument times are editable defaults.")
    st.dataframe(pd.DataFrame([{
        "measurement": m.label, "key": m.key,
        "typical time (h)": m.cost_hours,
        "what it adds": m.notes, "source": m.citation,
    } for m in MODALITIES.values()]), width="stretch", hide_index=True)

render_footer()
