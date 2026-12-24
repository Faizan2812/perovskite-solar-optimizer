"""
Multipurpose PV: beyond AM1.5G
==============================
Indoor / IoT, space, concentrator, BIPV and agrivoltaics all use the same
device physics against a different illumination and a different objective.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from physics.spectra_library import (from_measured, get_spectrum, list_spectra,
                                     optimal_bandgap, spectral_mismatch_factor)

def _suggest(eg: float) -> str:
    lib = [("c-Si", 1.12), ("CIGS", 1.15), ("CdTe", 1.45), ("MAPbI3", 1.55),
           ("FAPbI3", 1.48), ("CsPbI3", 1.73), ("Sb2S3", 1.75),
           ("wide-gap PVK (Br-rich)", 1.90), ("a-Si:H", 1.80),
           ("CsPbBr3", 2.30), ("GaAs", 1.42)]
    near = sorted(lib, key=lambda kv: abs(kv[1] - eg))[:3]
    return ", ".join(f"{k} ({v:.2f})" for k, v in near)

st.set_page_config(page_title="Multipurpose PV", layout="wide")

from ui.theme import apply_theme, page_header, render_footer, callout
apply_theme()
page_header("Multipurpose Photovoltaics", "Indoor, space, concentrator and building-integrated applications share the device physics but not the illumination, and the optimal design moves with the spectrum.", "Applications")
tab1, tab2, tab3, tab4 = st.tabs(
    ["Spectrum explorer", "Indoor / IoT", "Application finder", "Upload a spectrum"])

# ------------------------------------------------------------------ tab 1
with tab1:
    st.subheader("Illumination library")
    names = st.multiselect("Spectra to compare", list_spectra(),
                           default=["AM1.5G", "White LED 4000K", "Fluorescent"])
    norm = st.checkbox("Normalise each to its peak (compare shape)", value=True)
    fig = go.Figure()
    rows = []
    for n in names:
        sp = get_spectrum(n)
        y = sp.irradiance / sp.irradiance.max() if norm else sp.irradiance
        fig.add_trace(go.Scatter(x=sp.wavelengths, y=y, name=n, mode="lines"))
        eg, pce = optimal_bandgap(sp)
        rows.append(dict(spectrum=n,
                         provenance=sp.provenance,
                         irradiance_mW_cm2=round(sp.total_irradiance_mW_cm2(), 4),
                         illuminance_lux=round(sp.illuminance_lux()),
                         optimal_Eg_eV=round(eg, 3),
                         limiting_PCE_pct=round(pce, 1),
                         citation=sp.citation))
    fig.update_layout(xaxis_title="wavelength (nm)",
                      yaxis_title="normalised irradiance" if norm else "W/(m2 nm)",
                      height=420, margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.info("**Provenance matters.** TABULATED = shipped standard reference data. "
            "PARAMETRIC = physically-structured model of a published spectral "
            "shape, for design exploration only. Upload a measured spectrum "
            "(last tab) for any number you intend to publish.")

    st.markdown("#### Detailed-balance limit vs bandgap")
    sel = st.selectbox("Spectrum", names or ["AM1.5G"])
    sp = get_spectrum(sel)
    Egs = np.linspace(0.6, 2.6, 120)
    pces = [sp.sq_limit(e)["PCE"] for e in Egs]
    f2 = go.Figure(go.Scatter(x=Egs, y=pces, mode="lines"))
    eg, pk = optimal_bandgap(sp)
    f2.add_vline(x=eg, line_dash="dash",
                 annotation_text=f"optimum {eg:.2f} eV ({pk:.0f}%)")
    for mat, e in [("c-Si", 1.12), ("CdTe", 1.45), ("MAPbI3", 1.55),
                   ("wide-gap PVK", 1.90)]:
        f2.add_vline(x=e, line_dash="dot", line_color="grey",
                     annotation_text=mat, annotation_position="bottom")
    f2.update_layout(xaxis_title="band gap (eV)", yaxis_title="limiting PCE (%)",
                     height=380, margin=dict(t=20))
    st.plotly_chart(f2, width="stretch")

# ------------------------------------------------------------------ tab 2
with tab2:
    st.subheader("Indoor / IoT harvesting")
    c1, c2, c3 = st.columns(3)
    src = c1.selectbox("Light source",
                       ["White LED 2700K", "White LED 4000K",
                        "White LED 6500K", "Fluorescent"], index=1)
    lux = c2.slider("Illuminance (lux)", 50, 2000, 500, 50,
                    help="Household 200-500 lx; office 500-1500 lx")
    area = c3.number_input("Cell area (cm2)", 0.1, 100.0, 4.0, 0.1)

    sp = get_spectrum(src, lux=lux)
    eg_opt, pce_opt = optimal_bandgap(sp)
    m1, m2, m3 = st.columns(3)
    m1.metric("Incident power", f"{sp.total_irradiance_mW_cm2()*1000:.0f} uW/cm2")
    m2.metric("Optimal band gap", f"{eg_opt:.2f} eV")
    m3.metric("Limiting PCE", f"{pce_opt:.0f} %")

    st.markdown("#### What could this power?")
    eg_dev = st.slider("Your absorber band gap (eV)", 1.0, 2.4, 1.85, 0.01)
    eff_frac = st.slider("Fraction of the detailed-balance limit achieved",
                         0.10, 0.80, 0.40, 0.01,
                         help="Real indoor devices reach 30-50% of the limit.")
    lim = sp.sq_limit(eg_dev)
    p_out_uW = lim["PCE"] / 100.0 * eff_frac * sp.total_irradiance_mW_cm2() * 1000 * area
    st.metric("Estimated output power", f"{p_out_uW:.0f} uW",
              help="area x irradiance x achieved efficiency")
    loads = pd.DataFrame([
        dict(device="BLE sensor beacon (duty-cycled)", need_uW=10),
        dict(device="E-paper shelf label", need_uW=25),
        dict(device="Wireless temp/humidity node", need_uW=50),
        dict(device="LoRa node (periodic uplink)", need_uW=200),
        dict(device="Always-on Wi-Fi sensor", need_uW=2000),
    ])
    loads["powered?"] = np.where(loads["need_uW"] <= p_out_uW, "yes", "no")
    st.dataframe(loads, width="stretch", hide_index=True)
    st.caption("Silicon is a poor indoor choice: its 1.12 eV gap sits far from the "
               "1.8-2.0 eV indoor optimum, and its dark current is high at low "
               "irradiance. Xue et al., J. Mater. Chem. A 8 (2020) 1574, "
               "doi:10.1039/C9TA11894B.")

# ------------------------------------------------------------------ tab 3
with tab3:
    st.subheader("Application finder — which spectrum needs which band gap?")
    apps = []
    for n in list_spectra():
        sp = get_spectrum(n)
        eg, pce = optimal_bandgap(sp)
        apps.append(dict(application=n, optimal_Eg_eV=round(eg, 2),
                         limiting_PCE_pct=round(pce, 1),
                         irradiance_mW_cm2=round(sp.total_irradiance_mW_cm2(), 3),
                         suggested_absorbers=_suggest(eg)))
    st.dataframe(pd.DataFrame(apps), width="stretch", hide_index=True)
    st.markdown("""
**Reading this table.** The optimal band gap moves from ~1.35 eV under AM1.5G
to ~1.9-2.0 eV indoors, because artificial sources emit only in the visible.
That single fact is why indoor PV is a different materials problem, not a
smaller version of the same one.
""")

# ------------------------------------------------------------------ tab 4
with tab4:
    st.subheader("Upload a measured spectrum")
    st.caption("Two columns: wavelength (nm), spectral irradiance (W/m2/nm). "
               "Validated on ingest and tagged MEASURED.")
    up = st.file_uploader("CSV", type=["csv", "txt"])
    if up is not None:
        try:
            df = pd.read_csv(up)
            sp = from_measured(df.iloc[:, 0].values, df.iloc[:, 1].values,
                               name=up.name, source="user upload")
            eg, pce = optimal_bandgap(sp)
            c1, c2, c3 = st.columns(3)
            c1.metric("Irradiance", f"{sp.total_irradiance_mW_cm2():.4g} mW/cm2")
            c2.metric("Illuminance", f"{sp.illuminance_lux():.0f} lx")
            c3.metric("Optimal Eg", f"{eg:.2f} eV ({pce:.0f}%)")
            st.plotly_chart(go.Figure(go.Scatter(
                x=sp.wavelengths, y=sp.irradiance, mode="lines")).update_layout(
                xaxis_title="wavelength (nm)", yaxis_title="W/(m2 nm)", height=360),
                width="stretch")
            st.success("Tagged MEASURED. Results derived from it may be published "
                       "without the PARAMETRIC caveat.")
        except Exception as e:
            st.error(f"Could not read spectrum: {e}")

render_footer()
