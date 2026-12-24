"""Published Data Check : reproduce published SCAPS-1D / wxAMPS results at their
own inputs, and test whether absorber thickness can be read back from Jsc, Voc, FF."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from physics import published_validation as pv

st.set_page_config(page_title="Published Data Check", page_icon="📄", layout="wide")

from ui.theme import apply_theme, page_header, render_footer, callout   # noqa: E402
apply_theme()
page_header(
    "Published Data Check",
    "Rebuilds published device simulations from the papers' own input tables, runs them on "
    "this tool's drift-diffusion solver with no parameter adjusted, and tests whether the "
    "absorber thickness can be recovered blind from the published Jsc, Voc and FF.",
    "Evidence")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "artifacts", "published_check_hossain2022.json")
DATA = pv.load_published()
REF = DATA["reference"]
art = json.load(open(ART)) if os.path.exists(ART) else None

st.markdown(f"**Source:** {REF['citation']} [doi:{REF['doi']}]({REF['url']}) "
            "Inputs from Tables 1-3, SCAPS-1D results from Table 4, wxAMPS results from Table 5.")
callout("These published values are simulation outputs from other codes, not measurements. "
        "Agreement shows that the model formulations agree, not that the model agrees with "
        "experiment. SCAPS-1D and wxAMPS differ from each other by up to 23% in Jsc for the "
        "same C60 cell.", "info")

tab = st.tabs(["Comparison with SCAPS-1D and wxAMPS", "Thickness identifiability",
               "Method and scope"])


@st.cache_data(show_spinner=False)
def _compare(dev, contacts, interfaces, etl_light):
    return pv.compare_device(dev, contacts=contacts, interfaces=interfaces, etl_light=etl_light)


@st.cache_data(show_spinner=False)
def _table(dev, n_points):
    spec = pv.published_stack(dev)
    t = pv.tabulate_thickness(spec, pv.thickness_grid(n_points))
    el = pv.thickness_elasticity(spec)
    return {"grid": t["grid"].tolist(), "table": t["table"].tolist(), "n_valid": t["n_valid"], **el}


# ─────────────────────────────────────────────────────────── tab 0
with tab[0]:
    crit = pv.CRITERIA
    st.subheader("The tool at the published inputs")
    st.caption(f"A device passes if Jsc is within {crit['Jsc_pct']:.0f}%, Voc within "
               f"{crit['Voc_mV']:.0f} mV and FF within {crit['FF_pts']:.0f} points of the "
               "published value (criteria chosen by this tool). Metal contacts Au 5.1 eV and "
               "ITO 4.0 eV, interface defects as recombination velocities S = σ·v_th·N, light "
               "through ITO and the ETL.")
    if art is None:
        st.warning("No precomputed result found. Run `python scripts/run_published_check.py`.")
    else:
        rows = art["compare"]
        n_s = sum(r["scaps"]["pass"] for r in rows if "scaps" in r)
        n_w = sum(r["wxamps"]["pass"] for r in rows if "wxamps" in r)
        n_pub = sum("scaps" in r for r in rows)
        voc = [abs(r["scaps"]["dVoc_mV"]) for r in rows if "scaps" in r]
        c = st.columns(4)
        c[0].metric("Pass vs SCAPS-1D", f"{n_s} of {n_pub}")
        c[1].metric("Pass vs wxAMPS", f"{n_w} of {n_pub}")
        c[2].metric("Largest |ΔVoc| vs SCAPS", f"{max(voc):.0f} mV")
        c[3].metric("Parameters tuned", str(len(art["tuned_parameters"])))
        tbl = []
        for r in rows:
            row = {"device": r["device"], "stack": f"ITO/{r['etl']}/CsPbI3/{r['htl']}/Au",
                   "Jsc (mA/cm²)": round(r["Jsc"], 2), "Voc (V)": round(r["Voc"], 3),
                   "FF (%)": round(r["FF"], 2), "PCE (%)": round(r["PCE"], 2)}
            for code, lab in (("scaps", "SCAPS"), ("wxamps", "wxAMPS")):
                if code in r:
                    row[f"ΔJsc {lab} (%)"] = round(r[code]["dJsc_pct"], 1)
                    row[f"ΔVoc {lab} (mV)"] = round(r[code]["dVoc_mV"], 1)
                    row[f"ΔFF {lab} (pts)"] = round(r[code]["dFF_pts"], 2)
                    row[f"{lab} pass"] = "yes" if r[code]["pass"] else "no"
            if "pce_text" in r:
                row["published PCE, text (%)"] = r["pce_text"]
            tbl.append(row)
        st.dataframe(pd.DataFrame(tbl), hide_index=True, width="stretch")
        st.caption("D8 and D9 have only a PCE in the paper's text; D10 has no published value. "
                   f"Contact-model check: metal contacts at the doped Fermi levels give back the "
                   f"ohmic result to {art['contact_check']['max_rel_diff']:.0e}. "
                   f"Generated {art['generated']}.")

        devs = [r["device"] for r in rows if "scaps" in r]
        fig = go.Figure()
        for code, lab, col in (("scaps", "vs SCAPS-1D", "#1f3b73"), ("wxamps", "vs wxAMPS", "#d9822b")):
            fig.add_bar(x=devs, y=[r[code]["dJsc_pct"] for r in rows if code in r], name=lab,
                        marker_color=col)
        fig.add_hrect(y0=-crit["Jsc_pct"], y1=crit["Jsc_pct"], fillcolor="green", opacity=0.12,
                      line_width=0, annotation_text="±2% criterion", annotation_position="top left")
        fig.update_layout(barmode="group", height=360, yaxis_title="Simulated Jsc minus published (%)",
                          xaxis_title="Device", margin=dict(t=30, b=40))
        st.plotly_chart(fig, width="stretch")
        st.caption("Jsc is where the codes differ most: the paper does not give the absorption of "
                   "the transport layers, and the C60 and WS2 layers absorb strongly in this "
                   "tool's Tauc model.")

    st.markdown("#### Run one device live (about 2 s)")
    cc = st.columns([1, 1, 1, 1, 1])
    dev = cc[0].selectbox("Device", pv.published_devices(DATA), index=1)
    use_c = cc[1].checkbox("Published metal contacts", True)
    use_i = cc[2].checkbox("Interface defects", True)
    use_l = cc[3].checkbox("Light through ITO and ETL", True)
    if cc[4].button("Simulate", type="primary"):
        with st.spinner("Drift-diffusion sweep..."):
            r = _compare(dev, use_c, use_i, use_l)
        m = st.columns(4)
        m[0].metric("Jsc (mA/cm²)", f"{r['Jsc']:.2f}",
                    f"{r['scaps']['dJsc_pct']:+.1f}% vs SCAPS" if "scaps" in r else None, delta_color="off")
        m[1].metric("Voc (V)", f"{r['Voc']:.3f}",
                    f"{r['scaps']['dVoc_mV']:+.0f} mV vs SCAPS" if "scaps" in r else None, delta_color="off")
        m[2].metric("FF (%)", f"{r['FF']:.2f}",
                    f"{r['scaps']['dFF_pts']:+.2f} pts vs SCAPS" if "scaps" in r else None, delta_color="off")
        m[3].metric("PCE (%)", f"{r['PCE']:.2f}",
                    f"{r['scaps']['dPCE_pts']:+.2f} pts vs SCAPS" if "scaps" in r else None, delta_color="off")
        if not (use_c and use_i and use_l):
            st.caption("One or more published settings are switched off, so this is not the published model.")
        if r["extraction"] != "refined":
            st.caption("Voc and FF from the coarse sweep: the refinement left its bracket.")

# ─────────────────────────────────────────────────────────── tab 1
with tab[1]:
    st.subheader("Can the absorber thickness be read back from Jsc, Voc and FF?")
    st.markdown(
        "The thickness elasticity S = d ln O / d ln d says how strongly each figure of merit "
        "responds to thickness. Its norm over Jsc, Voc and FF is the **thickness score**. "
        "Blind recovery tabulates the three values from 300 to 1300 nm, interpolates them, and "
        "finds the thickness that best matches the measured triple. All devices are simulated "
        "at 800 nm, so a recovery near 800 nm means the published numbers fix the thickness.")
    if art is not None and "recover" in art:
        rec = []
        for r in art["recover"]:
            row = {"device": r["device"], "thickness score": round(r["score_d"], 3),
                   "S(Jsc,d)": round(r["S_Jsc_d"], 3), "S(Voc,d)": round(r["S_Voc_d"], 4),
                   "S(FF,d)": round(r["S_FF_d"], 4)}
            for code, lab in (("scaps", "SCAPS"), ("wxamps", "wxAMPS")):
                x = r[code]
                row[f"recovered from {lab} (nm)"] = round(x["recovered_d_nm"])
                row[f"error {lab} (%)"] = ("window edge" if x["at_window_edge"]
                                            else f"{x['error_pct']:+.1f}")
            rec.append(row)
        st.dataframe(pd.DataFrame(rec), hide_index=True, width="stretch")
        st.caption("'window edge' means the best match lies at 300 or 1300 nm. Inside that "
                   "range the data do not fix the thickness, so no value is claimed.")

    st.markdown("#### Recover the thickness from your own numbers")
    st.caption("Choose a published stack and enter measured or published figures of merit. "
               "The table is computed live, at about 2 s per thickness, and is cached.")
    c = st.columns(5)
    dev2 = c[0].selectbox("Stack", ["D1", "D2", "D3", "D4", "D5", "D6", "D8", "D9", "D10"], index=1,
                          key="rec_dev")
    pub = pv.published_values(dev2, "scaps", DATA) or {"Jsc": 20.8, "Voc": 1.0, "FF": 84.7}
    J_m = c[1].number_input("Jsc (mA/cm²)", 1.0, 40.0, float(pub["Jsc"]), 0.01)
    V_m = c[2].number_input("Voc (V)", 0.1, 2.0, float(pub["Voc"]), 0.001, format="%.3f")
    F_m = c[3].number_input("FF (%)", 10.0, 95.0, float(pub["FF"]), 0.01)
    npts = c[4].select_slider("Table points", [11, 21, 31, 41], value=21)
    if st.button("Tabulate and recover", type="primary"):
        prog = st.progress(0.0, text="Tabulating thickness...")
        with st.spinner(f"{npts} drift-diffusion sweeps plus 2 for the elasticity..."):
            t = _table(dev2, npts)
        prog.progress(1.0, text="Done")
        table = {"grid": np.array(t["grid"]), "table": np.array(t["table"])}
        r = pv.recover_thickness(table, [J_m, V_m, F_m / 100])
        m = st.columns(4)
        m[0].metric("Thickness score", f"{t['score_d']:.3f}")
        m[1].metric("Recovered thickness", f"{r['recovered_d_nm']:.0f} nm")
        m[2].metric("Worst fit residual", f"{max(abs(x) for x in r['resid_pct']):.2f}%")
        m[3].metric("Converged table points", f"{t['n_valid']} of {npts}")
        if r["at_window_edge"]:
            st.warning("The best match is at the edge of the 300-1300 nm window: these numbers do "
                       "not fix the thickness inside it.")
        g = np.array(t["grid"])
        tab_ = np.array(t["table"])
        f2 = go.Figure()
        f2.add_scatter(x=r["loss_curve"]["d_nm"], y=r["loss_curve"]["loss"], mode="lines",
                       name="misfit", line=dict(color="#1f3b73", width=3))
        f2.add_vline(x=r["recovered_d_nm"], line_dash="dash", annotation_text="recovered")
        f2.add_vline(x=800, line_dash="dot", line_color="grey", annotation_text="simulated at 800 nm",
                     annotation_position="bottom right")
        f2.update_layout(height=330, xaxis_type="log", yaxis_type="log",
                         xaxis_title="Absorber thickness (nm)",
                         yaxis_title="Summed squared relative misfit", margin=dict(t=30, b=40))
        st.plotly_chart(f2, width="stretch")
        f3 = go.Figure()
        for j, (lab, meas, col) in enumerate((("Jsc / measured", J_m, "#1f3b73"),
                                              ("Voc / measured", V_m, "#d9822b"),
                                              ("FF / measured", F_m / 100, "#2a9d8f"))):
            f3.add_scatter(x=g, y=tab_[:, j] / meas, mode="lines+markers", name=lab,
                           line=dict(color=col))
        f3.add_hline(y=1.0, line_dash="dot", line_color="grey")
        f3.update_layout(height=330, xaxis_type="log", xaxis_title="Absorber thickness (nm)",
                         yaxis_title="Simulated / measured", margin=dict(t=30, b=40))
        st.plotly_chart(f3, width="stretch")
        st.caption("Where all three curves cross 1 together, the thickness is fixed by the data. "
                   "Jsc usually carries almost all of the thickness information. Voc and FF "
                   "barely change with thickness.")

# ─────────────────────────────────────────────────────────── tab 2
with tab[2]:
    st.subheader("What is computed, and what is not claimed")
    st.markdown(f"""
**Solver.** Every number comes from `physics.dd_solver`. It uses Scharfetter-Gummel fluxes with
the density-of-states term at heterojunctions and Gummel iteration, and the generation is
Beer-Lambert with Tauc absorption over AM1.5G.

**Published model** (`physics.published_validation.published_stack`):
- Layer parameters come from the paper's Tables 1 and 2, the bulk trap density is
  {DATA['bulk_trap_density_all_layers_cm3']:.0e} cm⁻³ in every layer, and the absorber is
  {DATA['absorber_thickness_nm']:.0f} nm thick.
- Interface defects (Table 3) enter as recombination velocities S = σ·v_th·N with
  v_th = {DATA['thermal_velocity_cm_s']:.0e} cm/s and N = {DATA['interface_defects']['density_cm2']:.0e} cm⁻².
- The contacts are metals with work functions of {DATA['contacts']['back_work_function_eV']} eV
  (Au, back) and {DATA['contacts']['front_work_function_eV']} eV (ITO, front).
- Light enters through 500 nm of ITO and then the ETL.
- Where the paper is silent, the tool's database value is kept.

**No tuning.** The list of tuned parameters in the precomputed result is empty. Devices that
miss the criteria are shown as misses.

**Not claimed.**
- These are comparisons with other simulators, not with measured cells.
- Jsc differences for absorbing ETLs (C60, WS2) reflect optical inputs the paper does not give.
- The blind recovery uses Jsc, Voc and FF only. A full J-V curve or EQE would add
  information that is not used here.

**Reproduce.** `python scripts/run_published_check.py` regenerates the precomputed result (about
10 min). `pytest tests/test_published_validation.py` checks the solver fix, the contact model and
that the stored result is not stale.
""")

render_footer()
