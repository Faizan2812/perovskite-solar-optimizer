"""
Characterization Experiment Designer
====================================
Answers the question an experimentalist actually has: which measurement
should I run next, and what will it buy me?
"""
import copy

import numpy as np
import pandas as pd
import streamlit as st

from physics.observables import (MODALITIES, PARAM_LABELS, PARAM_NAMES,
                                 DeviceParams)
from physics.experiment_design import (elasticity_matrix, exhaustive_best_set,
                                       greedy_campaign, parameter_uncertainty,
                                       recommend_next)
from physics.identifiability import (CUTOFF, OBSERVABLES, PARAMS, LABELS, REF_NOISE,
                                     identifiability_check)
from physics.materials import ETL_DB, HTL_DB, PEROVSKITE_DB
from utils.reporting import from_experiment_design

st.set_page_config(page_title="Experiment Designer", layout="wide")

from ui.theme import apply_theme, page_header, render_footer, callout
apply_theme()
page_header("Characterisation Experiment Designer", "A single light current-voltage curve constrains only two of six material parameters. This page checks this for your device with the full solver, and then helps to plan further measurements.", "Measurement Design")
# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Planning model")
    st.caption("These settings apply to the planning tabs, which use simplified "
               "models. The identifiability check has its own inputs.")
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

tab0, tab1, tab2, tab3, tab4 = st.tabs(
    ["Identifiability check (full solver)", "Measurement set", "What to run next", "Campaign planner", "Modality library"])

PLANNING_NOTE = ("**Planning estimate.** This tab uses simplified measurement models. They "
                 "overestimate the effect of mobility on the photocurrent. For the scores of "
                 "a light current-voltage curve, use the full-solver check in the first tab.")


@st.cache_data(show_spinner=False, max_entries=32)
def full_check(htl, absorber, etl, d_htl, d_abs, d_etl, Nt, Eg, mu, eps, doping, _progress=None):
    a = copy.deepcopy(PEROVSKITE_DB[absorber])
    a.Eg, a.eps, a.doping = Eg, eps, doping
    if mu != a.mu_e:
        a.mu_e = a.mu_h = mu
    return identifiability_check(HTL_DB[htl], a, ETL_DB[etl], d_htl, d_abs, d_etl, Nt,
                                 progress=_progress)


# ----------------------------------------------------------------- tab 0
with tab0:
    st.subheader("Which properties can a light current-voltage curve determine?")
    st.caption("Thirteen simulations with the strictly converged drift-diffusion solver. "
               "No measured curve is needed.")
    c1, c2, c3 = st.columns(3)
    absorbers = [k for k in PEROVSKITE_DB if k != "CdTe"]
    f_htl = c1.selectbox("Hole transport layer",
                         [k for k in HTL_DB if k != "CdTe-BSF"], index=0)
    f_abs = c2.selectbox("Absorber", absorbers, index=absorbers.index("MAPbI3"))
    f_etl = c3.selectbox("Electron transport layer", list(ETL_DB),
                         index=list(ETL_DB).index("SnO2"))
    f_dh = c1.number_input("HTL thickness (nm)", 5.0, 500.0, 150.0, 5.0)
    f_da = c2.number_input("Absorber thickness (nm)", 100.0, 2000.0, 500.0, 10.0)
    f_de = c3.number_input("ETL thickness (nm)", 5.0, 500.0, 50.0, 5.0)
    f_nt = 10 ** c1.slider("Trap density, log10 (cm-3)", 12.0, 17.0, 14.0, 0.1)
    f_noise = c2.number_input("Relative measurement noise (%)", 0.1, 10.0, 1.0, 0.1) / 100
    with st.expander("Change the absorber properties"):
        m = PEROVSKITE_DB[f_abs]
        e1, e2, e3, e4 = st.columns(4)
        f_eg = e1.number_input("Band gap (eV)", 1.0, 3.0, float(m.Eg), 0.01, key=f"eg_{f_abs}")
        f_mu = e2.number_input("Mobility (cm2/Vs)", 0.001, 1000.0, float(m.mu_e),
                               format="%.3f", key=f"mu_{f_abs}")
        f_eps = e3.number_input("Permittivity", 1.0, 100.0, float(m.eps), 0.5, key=f"ep_{f_abs}")
        f_na = 10 ** e4.number_input("Doping, log10 (cm-3)", 8.0, 19.0,
                                     float(np.log10(m.doping)), 0.5, key=f"na_{f_abs}")

    inputs = (f_htl, f_abs, f_etl, f_dh, f_da, f_de, f_nt, f_eg, f_mu, f_eps, f_na)
    if st.button("Run identifiability check", type="primary"):
        bar = st.progress(0.0, text="Running 13 simulations")
        try:
            st.session_state["full_check"] = (inputs, full_check(*inputs, _progress=bar.progress))
        except RuntimeError as err:
            st.session_state.pop("full_check", None)
            st.error(f"The solver did not converge for this device: {err}.")
        bar.empty()

    saved = st.session_state.get("full_check")
    if saved and saved[0] != inputs:
        st.info("The device has changed. Run the check again to update the result.")
    elif saved:
        res = saved[1]
        rows = res.table(noise=f_noise)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Jsc (mA/cm2)", f"{res.outputs[0]:.2f}")
        k2.metric("Voc (V)", f"{res.outputs[1]:.3f}")
        k3.metric("Fill factor (%)", f"{100 * res.outputs[2]:.1f}")
        k4.metric("Condition number", f"{res.condition_number:.0f}")
        st.dataframe(pd.DataFrame([{
            "property": r["label"],
            "identifiability score": f"{r['score']:.2g}" if r["score"] < 0.1 else f"{r['score']:.2f}",
            "expected error (decades)": (f"{r['error_decades']:.2g}"
                                         if r["error_decades"] < 1 else "above 1"),
            "verdict": r["verdict"],
        } for r in rows]), width="stretch", hide_index=True)
        st.caption(f"Cutoff score at this noise: {CUTOFF * f_noise / REF_NOISE:.3g}. The expected "
                   "error is for a property fitted alone, with all others known.")
        lost = [r["label"].lower() for r in rows if r["verdict"] == "not recoverable"]
        if lost:
            st.warning("This curve cannot determine: " + ", ".join(lost)
                       + ". A fitted value for these is not a measurement.")
        st.info("A low score is conclusive. A high score only means that recovery is possible, "
                "because another property can hide the effect. Trap density, for example, "
                "also needs a dark current-voltage curve when several properties are fitted together.")
        with st.expander("Elasticities and singular values"):
            st.dataframe(pd.DataFrame(res.S, index=OBSERVABLES,
                                      columns=[LABELS[p] for p in PARAMS]).style.format("{:.4f}"),
                         width="stretch")
            st.write("Singular values: " + ", ".join(f"{v:.3g}" for v in res.singular_values))

# ----------------------------------------------------------------- tab 1
with tab1:
    st.subheader("What does my current measurement set determine?")
    st.info(PLANNING_NOTE)
    have = st.multiselect(
        "Measurements already performed",
        list(MODALITIES.keys()), default=["light_jv", "dark_jv"],
        format_func=lambda k: MODALITIES[k].label)

    if not have:
        st.info("Select at least one measurement.")
    elif have == ["light_jv"]:
        st.warning("For a light current-voltage curve alone, use the identifiability check in "
                   "the first tab. Add a second measurement here to plan a combination.")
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
                "Not determined by this measurement set when all are fitted together: " + ", ".join(missing)
                + ". Any value fitted for these is a bound, not a measurement. "
                  "See the next tab for what would fix it.")

        df = pd.DataFrame([{
            "parameter": r["label"],
            "planning score (simplified model)": round(r["score"], 4),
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
    st.info(PLANNING_NOTE)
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
    st.info(PLANNING_NOTE)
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
