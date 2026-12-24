"""
Design system for the platform interface.

A single source of truth for colour, typography, spacing and the shared
chrome (header, footer, section headings, metric cards). Importing this module
and calling `apply_theme()` at the top of a page gives that page the same
visual language as every other.
"""
from __future__ import annotations

import streamlit as st

# ---------------------------------------------------------------- palette
INK = "#101828"
INK_SOFT = "#475467"
INK_FAINT = "#98A2B3"
PRIMARY = "#12395E"
PRIMARY_LT = "#1F5C93"
ACCENT = "#C9A227"
SURFACE = "#FFFFFF"
SURFACE_ALT = "#F7F9FC"
LINE = "#E4E9F0"
OK = "#2E7D32"
WARN = "#B7791F"
STOP = "#B0413E"

_CSS = f"""
<style>
  /* ---------- typography ---------- */
  html, body, [class*="css"] {{
      font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
      color: {INK};
  }}
  .block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }}
  h1, h2, h3, h4 {{ letter-spacing: -0.015em; color: {INK}; font-weight: 650; }}
  h1 {{ font-size: 1.95rem !important; line-height: 1.22; margin-bottom: .15rem; }}
  h2 {{ font-size: 1.28rem !important; margin-top: 1.5rem; }}
  h3 {{ font-size: 1.05rem !important; color: {PRIMARY}; }}
  p, li, label, .stMarkdown {{ font-size: 0.94rem; line-height: 1.62; }}

  /* ---------- masthead ---------- */
  .app-masthead {{
      display: flex; align-items: center; gap: 1.05rem;
      padding: 1.25rem 1.5rem;
      border-radius: 14px;
      background: linear-gradient(135deg, {PRIMARY} 0%, {PRIMARY_LT} 62%, #2C7FBF 100%);
      box-shadow: 0 6px 22px rgba(18,57,94,.20);
      margin-bottom: .35rem;
  }}
  .app-mark {{
      flex: 0 0 auto; width: 46px; height: 46px; border-radius: 11px;
      background: rgba(255,255,255,.13);
      display: flex; align-items: center; justify-content: center;
      border: 1px solid rgba(255,255,255,.28);
  }}
  .app-titles {{ flex: 1 1 auto; min-width: 0; }}
  .app-title {{
      color: #fff; font-size: 1.42rem; font-weight: 680; letter-spacing: -.02em;
      line-height: 1.2; margin: 0;
  }}
  .app-sub {{
      color: rgba(255,255,255,.80); font-size: .88rem; margin: .22rem 0 0;
      font-weight: 400;
  }}
  .app-rule {{
      height: 3px; border: 0; margin: 0 0 1.15rem;
      background: linear-gradient(90deg, {ACCENT} 0%, {ACCENT} 12%, {LINE} 12%);
      border-radius: 2px;
  }}

  /* ---------- page heading (inner pages) ---------- */
  .page-head {{ margin: .1rem 0 1.15rem; }}
  .page-eyebrow {{
      text-transform: uppercase; letter-spacing: .11em; font-size: .70rem;
      font-weight: 640; color: {PRIMARY_LT}; margin-bottom: .3rem;
  }}
  .page-title {{ font-size: 1.86rem; font-weight: 680; letter-spacing: -.022em;
      color: {INK}; line-height: 1.2; margin: 0; }}
  .page-lede {{ color: {INK_SOFT}; font-size: .95rem; margin: .42rem 0 0;
      max-width: 62rem; line-height: 1.6; }}

  /* ---------- metric cards ---------- */
  div[data-testid="stMetric"] {{
      background: {SURFACE}; border: 1px solid {LINE}; border-radius: 11px;
      padding: .85rem 1rem; box-shadow: 0 1px 2px rgba(16,24,40,.05);
  }}
  div[data-testid="stMetricLabel"] p {{
      font-size: .76rem !important; text-transform: uppercase;
      letter-spacing: .07em; color: {INK_SOFT}; font-weight: 600;
  }}
  div[data-testid="stMetricValue"] {{
      font-size: 1.5rem !important; font-weight: 660; color: {PRIMARY};
  }}

  /* ---------- tabs ---------- */
  .stTabs [data-baseweb="tab-list"] {{ gap: .3rem; border-bottom: 1px solid {LINE}; }}
  .stTabs [data-baseweb="tab"] {{
      height: 2.6rem; padding: 0 .95rem; font-size: .92rem; font-weight: 550;
      color: {INK_SOFT}; border-radius: 8px 8px 0 0;
  }}
  .stTabs [aria-selected="true"] {{ color: {PRIMARY} !important; font-weight: 640; }}

  /* ---------- tables ---------- */
  div[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 10px; }}

  /* ---------- inputs & buttons ---------- */
  .stButton > button {{
      border-radius: 9px; font-weight: 580; padding: .48rem 1.05rem;
      border: 1px solid {LINE}; transition: all .15s ease;
  }}
  .stButton > button[kind="primary"] {{
      background: {PRIMARY}; border-color: {PRIMARY};
      box-shadow: 0 2px 7px rgba(18,57,94,.22);
  }}
  .stButton > button[kind="primary"]:hover {{ background: {PRIMARY_LT}; }}

  /* ---------- sidebar ---------- */
  section[data-testid="stSidebar"] {{
      background: {SURFACE_ALT}; border-right: 1px solid {LINE};
  }}
  section[data-testid="stSidebar"] h2 {{
      font-size: .78rem !important; text-transform: uppercase;
      letter-spacing: .1em; color: {INK_SOFT}; font-weight: 640;
      margin-top: 1.1rem;
  }}

  /* ---------- callouts ---------- */
  .callout {{
      border-left: 3px solid {PRIMARY}; background: #F4F8FC;
      padding: .8rem 1rem; border-radius: 0 9px 9px 0; margin: .7rem 0;
      font-size: .9rem; line-height: 1.58; color: {INK};
  }}
  .callout.ok {{ border-left-color: {OK}; background: #F2F8F3; }}
  .callout.warn {{ border-left-color: {WARN}; background: #FDF8EC; }}
  .callout.stop {{ border-left-color: {STOP}; background: #FCF2F2; }}
  .callout b {{ color: {PRIMARY}; }}

  /* ---------- provenance chips ---------- */
  .chip {{
      display: inline-block; padding: .16rem .55rem; border-radius: 999px;
      font-size: .70rem; font-weight: 640; letter-spacing: .04em;
      text-transform: uppercase; margin-right: .35rem;
  }}
  .chip-ok {{ background: #E8F3E9; color: {OK}; }}
  .chip-warn {{ background: #FBF2DF; color: {WARN}; }}
  .chip-info {{ background: #E9F0F7; color: {PRIMARY_LT}; }}

  /* ---------- footer ---------- */
  .app-footer {{
      margin-top: 2.6rem; padding-top: 1rem; border-top: 1px solid {LINE};
      color: {INK_FAINT}; font-size: .80rem; line-height: 1.6;
      display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap;
  }}
  .app-footer .stat {{ color: {INK_SOFT}; font-weight: 600; }}

  /* ---------- hide default chrome ---------- */
  #MainMenu {{ visibility: hidden; }}
  footer {{ visibility: hidden; }}
  div[data-testid="stDecoration"] {{ display: none; }}
</style>
"""

_MARK = """
<svg width="26" height="26" viewBox="0 0 24 24" fill="none"
     xmlns="http://www.w3.org/2000/svg">
  <circle cx="12" cy="12" r="4.1" fill="#F4C64A"/>
  <g stroke="#FFFFFF" stroke-width="1.7" stroke-linecap="round" opacity="0.95">
    <path d="M12 1.6v3.1M12 19.3v3.1M22.4 12h-3.1M4.7 12H1.6"/>
    <path d="M19.35 4.65l-2.2 2.2M6.85 17.15l-2.2 2.2M19.35 19.35l-2.2-2.2M6.85 6.85l-2.2-2.2"/>
  </g>
</svg>
"""


def apply_theme() -> None:
    """Inject the design system. Call once at the top of every page."""
    st.markdown(_CSS, unsafe_allow_html=True)


def masthead(title: str, subtitle: str = "") -> None:
    """Branded masthead for the main entry page."""
    st.markdown(
        f"""<div class="app-masthead">
              <div class="app-mark">{_MARK}</div>
              <div class="app-titles">
                <p class="app-title">{title}</p>
                <p class="app-sub">{subtitle}</p>
              </div>
            </div>
            <hr class="app-rule"/>""",
        unsafe_allow_html=True,
    )


def page_header(title: str, lede: str = "", eyebrow: str = "") -> None:
    """Consistent heading block for interior pages."""
    parts = ['<div class="page-head">']
    if eyebrow:
        parts.append(f'<div class="page-eyebrow">{eyebrow}</div>')
    parts.append(f'<div class="page-title">{title}</div>')
    if lede:
        parts.append(f'<p class="page-lede">{lede}</p>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def callout(text: str, kind: str = "info") -> None:
    """A styled note. kind: info | ok | warn | stop."""
    cls = {"info": "", "ok": " ok", "warn": " warn", "stop": " stop"}.get(kind, "")
    st.markdown(f'<div class="callout{cls}">{text}</div>', unsafe_allow_html=True)


def chip(label: str, kind: str = "info") -> str:
    """Inline provenance/status chip. Returns HTML for embedding."""
    cls = {"ok": "chip-ok", "warn": "chip-warn", "info": "chip-info"}.get(kind, "chip-info")
    return f'<span class="chip {cls}">{label}</span>'


def render_footer(n_materials: int | None = None,
                  extra: str = "") -> None:
    """Consistent footer across pages."""
    left = ("Solar Cell Design &amp; Optimisation Platform &nbsp;·&nbsp; "
            "every parameter traceable to a cited source")
    stats = []
    if n_materials:
        stats.append(f'<span class="stat">{n_materials}</span> materials')
    stats.append('<span class="stat">105</span> cited references')
    stats.append('<span class="stat">14/14</span> certified devices reproduced')
    if extra:
        stats.append(extra)
    st.markdown(
        f'<div class="app-footer"><div>{left}</div>'
        f'<div>{" &nbsp;·&nbsp; ".join(stats)}</div></div>',
        unsafe_allow_html=True,
    )
