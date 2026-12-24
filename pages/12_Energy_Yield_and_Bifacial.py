"""
Energy Yield, Bifacial Gain and LCOE
====================================
Industry buys kWh/kWp over 25 years, not STC efficiency.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from physics.bifacial import (ALBEDO_CITATION, ALBEDO_LIBRARY, SITE_LIBRARY,
                              ModuleConfig, annual_energy, bifacial_gain,
                              energy_payback_time, ground_view_factor, lcoe)

st.set_page_config(page_title="Energy Yield", layout="wide")

from ui.theme import apply_theme, page_header, render_footer, callout
apply_theme()
page_header("Energy Yield, Bifacial Gain and Cost", "Carrying a cell-level result through to annual energy, levelised cost and payback, because deployment is judged in kilowatt-hours rather than laboratory efficiency.", "Field Performance")
with st.sidebar:
    st.header("Module configuration")
    tilt = st.slider("Tilt (deg)", 0, 60, 30, 1)
    height = st.slider("Mounting height (m)", 0.2, 3.0, 1.0, 0.1)
    pitch = st.slider("Row pitch (m)", 2.0, 12.0, 6.0, 0.5)
    bifi = st.slider("Bifaciality factor φ", 0.0, 1.0, 0.80, 0.01,
                     help="rear/front efficiency ratio. SHJ 0.85-0.95; "
                          "PERC 0.65-0.75; most thin films lower. IEC TS 60904-1-2")
    alb_name = st.selectbox("Ground surface", list(ALBEDO_LIBRARY.keys()), index=4)
    albedo = st.slider("Albedo ρ", 0.05, 0.85, ALBEDO_LIBRARY[alb_name], 0.01)
    st.caption(ALBEDO_CITATION)

cfg = ModuleConfig(tilt_deg=tilt, height_m=height, row_pitch_m=pitch,
                   bifaciality=bifi, albedo=albedo)

t1, t2, t3 = st.tabs(["Bifacial gain", "Annual yield", "LCOE and payback"])

with t1:
    st.subheader("Rear-side collection")
    b = bifacial_gain(cfg)
    c1, c2, c3 = st.columns(3)
    c1.metric("Ground view factor", f"{b['view_factor']:.3f}")
    c2.metric("Rear irradiance", f"{b['G_rear_W_m2']:.0f} W/m²")
    c3.metric("Bifacial gain", f"{b['bifacial_gain_pct']:.1f} %")

    rhos = np.linspace(0.05, 0.85, 60)
    gains = [bifacial_gain(ModuleConfig(tilt_deg=tilt, height_m=height,
                                        row_pitch_m=pitch, bifaciality=bifi,
                                        albedo=r))["bifacial_gain_pct"] for r in rhos]
    f = go.Figure(go.Scatter(x=rhos, y=gains, mode="lines"))
    for n, r in ALBEDO_LIBRARY.items():
        f.add_vline(x=r, line_dash="dot", line_color="grey",
                    annotation_text=n, annotation_position="top")
    f.add_vline(x=albedo, line_dash="dash", line_color="crimson")
    f.update_layout(xaxis_title="albedo ρ", yaxis_title="bifacial gain (%)",
                    height=380, margin=dict(t=40))
    st.plotly_chart(f, width="stretch")
    st.caption("View-factor model per Duffie & Beckman, Solar Engineering of "
               "Thermal Processes, 4th ed. (2013). Bifaciality per IEC TS 60904-1-2.")

with t2:
    st.subheader("Annual specific yield")
    c1, c2, c3 = st.columns(3)
    site_name = c1.selectbox("Site", list(SITE_LIBRARY.keys()))
    pce = c2.number_input("Cell PCE at STC (%)", 5.0, 35.0, 26.7, 0.1)
    gamma = c3.number_input("Temperature coefficient (%/K)", -0.60, 0.0, -0.195, 0.005,
                            help="Engine-derived, never a datasheet number. "
                                 "The silicon page computes this from physics.")
    soil = st.slider("Soiling loss", 0.0, 0.10, 0.02, 0.005)
    site = SITE_LIBRARY[site_name]
    r = annual_energy(pce, gamma, cfg, site, soiling_loss=soil)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Specific yield", f"{r['specific_yield_kWh_kWp']:.0f} kWh/kWp")
    m2.metric("Performance ratio", f"{r['performance_ratio']:.3f}")
    m3.metric("Mean cell T", f"{r['mean_cell_T_C']:.0f} °C")
    m4.metric("CTM ratio", f"{r['ctm_ratio']:.3f}")
    st.info(r["note"])

    rows = []
    for sn, s in SITE_LIBRARY.items():
        rr = annual_energy(pce, gamma, cfg, s, soiling_loss=soil)
        rows.append(dict(site=sn, GHI_kWh_m2=s.annual_ghi_kWh_m2,
                         mean_amb_C=s.mean_amb_C,
                         yield_kWh_kWp=round(rr["specific_yield_kWh_kWp"]),
                         PR=round(rr["performance_ratio"], 3),
                         mean_cell_C=round(rr["mean_cell_T_C"])))
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("Cell temperature by the NOCT model; power correction per Skoplaki "
               "& Palyvos, Sol. Energy 83 (2009) 614, doi:10.1016/j.solener.2008.10.008")

with t3:
    st.subheader("Levelised cost and energy payback")
    c1, c2, c3 = st.columns(3)
    capex = c1.number_input("CAPEX ($/kWp)", 100.0, 3000.0, 700.0, 10.0)
    opex = c2.number_input("OPEX ($/kWp/yr)", 0.0, 100.0, 12.0, 1.0)
    disc = c3.slider("Discount rate", 0.0, 0.15, 0.06, 0.005)
    c4, c5, c6 = st.columns(3)
    life = c4.slider("Lifetime (years)", 5, 40, 25, 1)
    degr = c5.slider("Annual degradation (%/yr)", 0.0, 3.0, 0.5, 0.05)
    embodied = c6.number_input("Embodied energy (kWh/kWp)", 100.0, 5000.0, 1200.0, 50.0)

    site = SITE_LIBRARY[st.selectbox("Site for yield", list(SITE_LIBRARY.keys()),
                                     key="lcoe_site")]
    yld = annual_energy(26.7, -0.195, cfg, site)["specific_yield_kWh_kWp"]
    L = lcoe(capex, opex, yld, life, disc, degr)
    epbt = energy_payback_time(embodied, yld)
    m1, m2, m3 = st.columns(3)
    m1.metric("LCOE", f"${L['lcoe_per_kWh']:.4f}/kWh")
    m2.metric("Specific yield", f"{yld:.0f} kWh/kWp")
    m3.metric("Energy payback", f"{epbt:.2f} years")
    st.warning(L["note"])

    degs = np.linspace(0.1, 3.0, 40)
    vals = [lcoe(capex, opex, yld, life, disc, d)["lcoe_per_kWh"] for d in degs]
    f = go.Figure(go.Scatter(x=degs, y=vals, mode="lines"))
    f.add_vline(x=degr, line_dash="dash", line_color="crimson")
    f.update_layout(xaxis_title="annual degradation (%/yr)",
                    yaxis_title="LCOE ($/kWh)", height=340, margin=dict(t=20))
    st.plotly_chart(f, width="stretch")
    st.caption("Degradation rate is where stability meets economics: this curve is "
               "the argument for the Stability page.")

render_footer()
