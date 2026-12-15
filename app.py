"""
GallStat Lab: Dashboard Seleksi Variabel Regresi Logistik Biner
dengan Genetic Algorithm, Simulated Annealing, dan Hybrid GA-SA.

Jalankan:  streamlit run app.py
"""
import itertools
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import json

import core

HERE = Path(__file__).parent
st.set_page_config(page_title="GallStat Lab", page_icon=str(HERE / "assets" / "icon.svg"),
                   layout="wide", initial_sidebar_state="expanded")

# =====================================================================
# TEMA
# =====================================================================
NAVY, BLUE, BLUE_D, TEAL = "#0F2A4A", "#1E6FE8", "#1556BD", "#14B8A6"
ROSE, AMBER, VIOLET, SLATE = "#F43F5E", "#F59E0B", "#8B5CF6", "#94A3B8"
MUTED, LINE, BG = "#64748B", "#E3EAF4", "#F4F7FC"
FONT = "Plus Jakarta Sans, Segoe UI, sans-serif"
METHOD_COLOR = {"GA": BLUE, "SA": AMBER, "Hybrid GA-SA": VIOLET, "LR": SLATE}
METHOD_ICON = {"GA": "genetics", "SA": "local_fire_department", "Hybrid GA-SA": "hub", "LR": "functions"}
FIT_COLOR = {"F1: AUC": BLUE, "F2: ACC": AMBER, "F3: AIC": TEAL, "—": SLATE}
CLASS_COLOR = [TEAL, ROSE]
DEFAULT_NAME = "dataset-uci.xlsx (bawaan)"
DEFAULT_GS_OPTS = dict(drop_implausible=True, identity_tol=2.0, drop_derived=True,
                       drop_separation=True, recode_comorbidity=True)


def tint(hex_color, a=0.12):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"


ILLUSTRATION = f"""
<svg viewBox="0 0 280 170" xmlns="http://www.w3.org/2000/svg" class="hero-ill">
  <circle cx="200" cy="70" r="62" fill="rgba(255,255,255,.10)"/>
  <circle cx="232" cy="38" r="22" fill="rgba(255,255,255,.08)"/>
  <path d="M176 30 C176 16 188 8 204 8" fill="none" stroke="rgba(255,255,255,.85)" stroke-width="6" stroke-linecap="round"/>
  <path d="M176 30 C205 30 222 58 217 88 C212 120 188 134 168 130 C142 125 133 101 139 77 C145 53 152 30 176 30 Z"
        fill="rgba(255,255,255,.95)"/>
  <path d="M176 38 C199 40 211 62 207 86 C203 110 186 121 170 119 C150 116 145 98 149 80 C153 60 159 40 176 38 Z"
        fill="#D9F7F1"/>
  <circle cx="168" cy="100" r="10" fill="#FBBF24" stroke="#F59E0B" stroke-width="2"/>
  <circle cx="188" cy="106" r="7.5" fill="#FCD34D" stroke="#F59E0B" stroke-width="2"/>
  <circle cx="176" cy="82" r="6" fill="#FDE68A" stroke="#F59E0B" stroke-width="2"/>
  <polyline points="0,152 70,152 84,132 98,166 112,140 124,152 280,152" fill="none"
            stroke="rgba(255,255,255,.75)" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>
  <g fill="rgba(255,255,255,.9)"><rect x="244" y="104" width="6" height="20" rx="2"/><rect x="237" y="111" width="20" height="6" rx="2"/></g>
</svg>"""

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

h1, h2, h3, h4, h5, .stMarkdown p, .stMarkdown li, .stCaption, [data-testid="stWidgetLabel"] p,
.stTabs [data-baseweb="tab"] p, .stButton button p, [data-testid="stSidebarNavItems"] span:not([data-testid="stIconMaterial"]),
.kpi, .hero, .chip, .meth, .gs-meter, .empty {{ font-family: {FONT}; }}
.msr {{ font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal; line-height: 1;
        letter-spacing: normal; text-transform: none; white-space: nowrap; direction: ltr;
        font-feature-settings: 'liga'; -webkit-font-smoothing: antialiased;
        font-variation-settings: 'FILL' 1, 'wght' 500, 'GRAD' 0, 'opsz' 24; }}

.block-container {{ padding-top: .9rem; padding-bottom: 2rem; padding-left: 2rem; padding-right: 2rem; max-width: 100%; }}
[data-testid="stHeader"] {{ background: transparent; height: 2.75rem; }}
[data-testid="stHeaderActionElements"] {{ display: none !important; }}
[data-testid="stMainBlockContainer"] {{ max-width: 100%; }}
h1, h2, h3, h4 {{ color: {NAVY}; }}
[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid {LINE}; }}

/* ---------- Banner ---------- */
.hero {{ position: relative; overflow: hidden; border-radius: 20px; color: #fff; margin-bottom: 1.3rem;
         background: linear-gradient(115deg, {BLUE} 0%, #2B8BE6 45%, {TEAL} 100%);
         box-shadow: 0 12px 30px {tint(BLUE, .25)}; display: flex; align-items: center; }}
.hero .txt {{ padding: 1.7rem 2rem; flex: 1; position: relative; z-index: 2; }}
.hero h1 {{ color: #fff; font-size: 2.1rem; font-weight: 800; margin: .2rem 0 .4rem 0; padding: 0; line-height: 1.15; }}
.hero p {{ color: rgba(255,255,255,.92); margin: 0; font-size: 1.02rem; max-width: 62ch; line-height: 1.55; }}
.hero .badge {{ display: inline-flex; align-items: center; gap: .35rem; background: rgba(255,255,255,.18);
                border: 1px solid rgba(255,255,255,.3); padding: .25rem .7rem; border-radius: 999px;
                font-size: .82rem; font-weight: 600; }}
.hero .badge .msr {{ font-size: 18px; }}
.hero .hero-ill {{ width: 300px; height: 182px; flex-shrink: 0; margin-right: 1rem; }}
.hero.small .txt {{ padding: 1.2rem 1.7rem; }}
.hero.small h1 {{ font-size: 1.65rem; }}
.hero.small .hero-ill {{ width: 210px; height: 128px; }}
@media (max-width: 900px) {{ .hero .hero-ill {{ display: none; }} }}

/* ---------- Kartu (container dengan key "card...") ---------- */
[class*="st-key-card"] {{ background: #FFFFFF; border-radius: 16px; padding: 1.1rem 1.2rem 1.2rem 1.2rem;
                         border: 1px solid {LINE}; box-shadow: 0 4px 18px rgba(15,42,74,.06); }}
.card-title {{ display: flex; align-items: center; gap: .55rem; font-weight: 700; color: {NAVY};
               font-size: 1.05rem; margin-bottom: .2rem; font-family: {FONT}; }}
.card-title .ic {{ width: 34px; height: 34px; border-radius: 10px; display: inline-flex; align-items: center;
                   justify-content: center; }}
.card-title .ic .msr {{ font-size: 20px; }}
.card-sub {{ color: {MUTED}; font-size: .88rem; margin: 0 0 .6rem 0; font-family: {FONT}; }}

/* ---------- Latar sidebar ---------- */
[data-testid="stSidebar"] > div:first-child {{
  background:
    url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='300' height='90' viewBox='0 0 300 90'><path d='M0 55 H70 L82 55 L90 30 L100 78 L110 18 L120 62 L128 55 H185 L193 47 L201 55 H300' fill='none' stroke='%2314B8A6' stroke-opacity='.35' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'/><circle cx='110' cy='18' r='3' fill='%231E6FE8' fill-opacity='.35'/></svg>") no-repeat center bottom 18px / 100% auto,
    url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160' viewBox='0 0 160 160'><g stroke='%230F2A4A' stroke-opacity='.07' stroke-width='1.6' fill='none' stroke-linecap='round' stroke-linejoin='round' transform='translate(14 12)'><path d='M4 2 v12 a10 10 0 0 0 20 0 V2'/><path d='M14 24 v10 a9 9 0 0 0 18 0 v-6'/><circle cx='32' cy='24' r='4'/><path d='M1 2 h6 M21 2 h6'/></g><g stroke='%230F2A4A' stroke-opacity='.07' stroke-width='1.6' fill='none' stroke-linecap='round' stroke-linejoin='round' transform='translate(98 10)'><path d='M22 4 c-4 0 -6 4 -6 8 v2 c-9 4 -14 14 -12 24 c2 9 10 14 18 12 c9 -2 13 -11 11 -20 c-1 -6 -5 -11 -10 -14 v-4 c0 -3 2 -5 5 -5'/><circle cx='17' cy='35' r='3'/><circle cx='25' cy='38' r='2.2'/></g><g stroke='%230F2A4A' stroke-opacity='.07' stroke-width='1.6' fill='none' stroke-linecap='round' stroke-linejoin='round' transform='translate(20 98)'><circle cx='6' cy='20' r='5'/><circle cx='30' cy='8' r='5'/><circle cx='34' cy='34' r='5'/><circle cx='52' cy='22' r='4'/><path d='M11 18 L25 10 M33 13 L34 29 M39 32 L48 24 M35 9 L48 19'/></g><g stroke='%230F2A4A' stroke-opacity='.07' stroke-width='1.6' fill='none' stroke-linecap='round' stroke-linejoin='round' transform='translate(110 104)'><path d='M12 0 v24 M0 12 h24'/></g><g stroke='%230F2A4A' stroke-opacity='.07' stroke-width='1.6' fill='none' stroke-linecap='round' stroke-linejoin='round' transform='translate(64 62)'><path d='M0 18 h10 l4 -10 l5 20 l4 -14 l3 4 h10'/></g><circle cx='80' cy='140' r='2' fill='%2314B8A6' fill-opacity='.18'/><circle cx='148' cy='70' r='2' fill='%231E6FE8' fill-opacity='.16'/></svg>") repeat 0 0 / 160px 160px,
    radial-gradient(120% 60% at 0% 0%, rgba(30,111,232,.10) 0%, rgba(30,111,232,0) 60%),
    radial-gradient(120% 55% at 100% 100%, rgba(20,184,166,.13) 0%, rgba(20,184,166,0) 65%),
    linear-gradient(180deg, #F7FAFF 0%, #EEF6FB 55%, #E9F7F5 100%) !important;
}}
[data-testid="stSidebar"] {{ border-right: 1px solid #E1EAF5; }}
/* ---------- Kartu langkah analisis ---------- */
.steps {{ background:#fff; border:1px solid {LINE}; border-radius:14px; padding:.8rem .85rem .6rem; margin-top:.8rem; }}
.steps .ttl {{ font-size:.72rem; font-weight:700; color:{MUTED}; letter-spacing:.02em; margin-bottom:.45rem; }}
.steps .st {{ display:flex; gap:.6rem; align-items:flex-start; position:relative; padding-bottom:.55rem; }}
.steps .st:not(:last-child)::after {{ content:""; position:absolute; left:11px; top:24px; bottom:2px; width:2px; background:{LINE}; }}
.steps .st.done:not(:last-child)::after {{ background:{tint(TEAL, .55)}; }}
.steps .no {{ flex:0 0 24px; height:24px; border-radius:50%; display:flex; align-items:center; justify-content:center;
  font-size:.72rem; font-weight:700; background:{BG}; color:{MUTED}; border:1.5px solid {LINE}; z-index:1; }}
.steps .st.done .no {{ background:{tint(TEAL, .15)}; color:{TEAL}; border-color:{tint(TEAL, .5)}; }}
.steps .st.now .no {{ background:{BLUE}; color:#fff; border-color:{BLUE}; box-shadow:0 0 0 4px {tint(BLUE, .15)}; }}
.steps .nm {{ font-size:.82rem; color:{NAVY}; line-height:1.2; padding-top:3px; }}
.steps .st.now .nm {{ font-weight:700; color:{BLUE}; }}
.steps .ds {{ font-size:.7rem; color:{MUTED}; line-height:1.25; margin-top:1px; }}
/* ---------- Logo sidebar ---------- */
[data-testid="stSidebarLogo"], [data-testid="stLogo"] {{ height: 3rem !important; max-width: 16rem !important;
  width: auto !important; }}
[data-testid="stSidebarHeader"] {{ padding-top: 1.1rem; padding-bottom: .6rem; }}

/* ---------- KPI ---------- */
.kpi {{ background: #fff; border-radius: 16px; padding: 1rem 1.1rem; display: flex; gap: .9rem; align-items: center;
        border: 1px solid {LINE}; box-shadow: 0 4px 18px rgba(15,42,74,.06); min-height: 96px; box-sizing: border-box; }}
.kpi .ic {{ width: 52px; height: 52px; border-radius: 14px; display: flex; align-items: center; justify-content: center;
            flex-shrink: 0; }}
.kpi .ic .msr {{ font-size: 28px; }}
.kpi .lbl {{ color: {MUTED}; font-size: .84rem; font-weight: 600; }}
.kpi .val {{ color: {NAVY}; font-size: 1.65rem; font-weight: 800; line-height: 1.15; font-variant-numeric: tabular-nums; }}
.kpi .sub {{ color: {MUTED}; font-size: .78rem; }}
.kpi .sub b {{ color: var(--c); }}
.kpi > div:last-child {{ min-width: 0; }}
.kpi .lbl {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
[data-testid="stColumn"] .kpi {{ height: 100%; }}
@media (max-width: 1700px) {{
  .kpi {{ padding: .85rem .9rem; gap: .65rem; }}
  .kpi .ic {{ width: 40px; height: 40px; border-radius: 12px; }}
  .kpi .ic .msr {{ font-size: 22px; }}
  .kpi .val {{ font-size: 1.4rem; }}
  .kpi .lbl {{ font-size: .78rem; }}
  .kpi .sub {{ font-size: .72rem; }}
}}
@media (max-width: 1250px) {{
  .kpi .ic {{ display: none; }}
}}

/* ---------- Chip variabel ---------- */
.chips {{ display: flex; flex-wrap: wrap; gap: .4rem; }}
.chip {{ display: inline-flex; align-items: center; gap: .3rem; padding: .32rem .7rem; border-radius: 999px;
         font-size: .84rem; font-weight: 600; border: 1px solid {LINE}; background: #F8FAFD; color: #94A3B8; }}
.chip .msr {{ font-size: 16px; }}
.chip.on {{ background: {BLUE}; border-color: {BLUE}; color: #fff; box-shadow: 0 3px 8px {tint(BLUE, .3)}; }}
.chip.new {{ outline: 3px solid {tint(AMBER, .55)}; outline-offset: 1px; }}
.chip-legend {{ color: {MUTED}; font-size: .82rem; margin-top: .55rem; font-family: {FONT}; }}

/* ---------- Kartu metode ---------- */
.meth {{ background: #fff; border-radius: 16px; padding: 1.2rem; border: 1px solid {LINE}; min-height: 230px;
         box-shadow: 0 4px 18px rgba(15,42,74,.06); }}
.meth .ic {{ width: 48px; height: 48px; border-radius: 14px; display: flex; align-items: center; justify-content: center;
             margin-bottom: .7rem; }}
.meth .ic .msr {{ font-size: 26px; }}
.meth h4 {{ margin: 0 0 .35rem 0; font-size: 1.08rem; }}
.meth p {{ margin: 0; color: #475569; font-size: .92rem; line-height: 1.55; }}
.meth .tag {{ display: inline-block; margin-top: .7rem; font-size: .78rem; font-weight: 700; padding: .2rem .6rem;
              border-radius: 999px; }}

/* ---------- Tab berbentuk pill ---------- */
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; background: #E9F0FA; padding: 5px; border-radius: 14px; }}
.stTabs [data-baseweb="tab"] {{ border-radius: 10px; padding: 8px 16px; height: auto; background: transparent; }}
.stTabs [aria-selected="true"] {{ background: #fff; box-shadow: 0 2px 8px rgba(15,42,74,.10); }}
.stTabs [aria-selected="true"] p {{ color: {BLUE}; font-weight: 700; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* ---------- Tombol ---------- */
div.stButton > button[kind="primary"], div.stDownloadButton > button {{ border-radius: 12px; font-weight: 700; }}
div.stButton > button[kind="primary"] {{ background: linear-gradient(90deg, {BLUE}, #3B82F6); border: none;
                                         box-shadow: 0 6px 16px {tint(BLUE, .35)}; padding: .6rem 1rem; }}
[data-testid="stPageLink"] a {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px; padding: .55rem .8rem;
                                box-shadow: 0 2px 8px rgba(15,42,74,.05); }}
[data-testid="stPageLink"] a:hover {{ border-color: {BLUE}; }}

/* ---------- Meteran risiko ---------- */
.gs-meter {{ margin: .5rem 0 .4rem 0; }}
.gs-meter .bar {{ position: relative; height: 16px; }}
.gs-meter .zones {{ display: flex; height: 100%; border-radius: 8px; overflow: hidden; }}
.gs-meter .zones div {{ height: 100%; }}
.gs-meter .pin {{ position: absolute; top: -9px; width: 8px; height: 34px; background: {NAVY}; border-radius: 4px;
                  transform: translateX(-4px); box-shadow: 0 0 0 3px #fff; }}
.gs-meter .thr {{ position: absolute; top: -4px; height: 24px; border-left: 2px dashed {NAVY}; opacity: .45; }}
.gs-meter .scale {{ position: relative; height: 1.2rem; color: {MUTED}; font-size: .8rem; margin-top: .5rem; }}
.gs-meter .scale span {{ position: absolute; transform: translateX(-50%); white-space: nowrap; font-weight: 600; }}
.prob {{ font-size: 3.8rem; font-weight: 800; line-height: 1; font-family: {FONT}; font-variant-numeric: tabular-nums; }}
.verdict {{ display: inline-flex; align-items: center; gap: .4rem; padding: .4rem .9rem; border-radius: 999px;
            font-weight: 700; font-family: {FONT}; margin-top: .4rem; }}

.empty {{ border: 2px dashed #C9D7EA; border-radius: 16px; padding: 2rem 1.5rem; text-align: center; color: {MUTED};
          background: #fff; }}
.empty .msr {{ font-size: 44px; color: {BLUE}; }}
.empty b {{ color: {NAVY}; display: block; font-size: 1.1rem; margin: .4rem 0 .2rem 0; }}
.note {{ display: flex; gap: .6rem; align-items: flex-start; background: #FFF7E6; border: 1px solid #FDE3A7;
         padding: .75rem 1rem; border-radius: 12px; color: #7A5300; font-size: .9rem; font-family: {FONT}; }}
.note .msr {{ font-size: 20px; color: {AMBER}; }}
</style>
""", unsafe_allow_html=True)


# =====================================================================
# KOMPONEN
# =====================================================================
_card_ids = itertools.count()


def icon(name, size=None):
    st_ = f' style="font-size:{size}px"' if size else ""
    return f'<span class="msr"{st_}>{name}</span>'


def short(name, n=16):
    m = re.search(r"\(([^)]+)\)", str(name))
    if m and len(m.group(1)) <= 8 and not m.group(1).endswith("%"):
        return m.group(1)
    s = str(name)
    return s if len(s) <= n else s[:n - 1] + "…"


def hero(title, lead, badge, badge_icon, small=True):
    st.markdown(f'<div class="hero{" small" if small else ""}"><div class="txt">'
                f'<span class="badge">{icon(badge_icon)}{badge}</span><h1>{title}</h1><p>{lead}</p></div>'
                f'{ILLUSTRATION}</div>', unsafe_allow_html=True)


def card(title=None, sub=None, ic=None, color=BLUE):
    """Kartu putih; dipakai sebagai context manager."""
    c = st.container(key=f"card{next(_card_ids)}")
    if title:
        ic_html = f'<span class="ic" style="background:{tint(color)};color:{color}">{icon(ic)}</span>' if ic else ""
        c.markdown(f'<div class="card-title">{ic_html}{title}</div>' +
                   (f'<div class="card-sub">{sub}</div>' if sub else ""), unsafe_allow_html=True)
    return c


def kpi_html(ic, label, value, sub="", color=BLUE):
    return (f'<div class="kpi" style="--c:{color}"><div class="ic" style="background:{tint(color)};color:{color}">'
            f'{icon(ic)}</div><div><div class="lbl">{label}</div><div class="val">{value}</div>'
            f'<div class="sub">{sub}</div></div></div>')


def kpis(items):
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        c.markdown(kpi_html(*it), unsafe_allow_html=True)


def chips_html(mask, features, prev=None, legend=None):
    out = []
    for i, (b, f) in enumerate(zip(mask, features)):
        cls = "chip" + (" on" if b else "") + (" new" if prev is not None and prev[i] != b else "")
        out.append(f'<span class="{cls}" title="{f}">{icon("check_circle") if b else ""}{short(f, 22)}</span>')
    leg = f'<div class="chip-legend">{legend}</div>' if legend else ""
    return f'<div class="chips">{"".join(out)}</div>{leg}'


def chips(mask, features, legend=None):
    st.markdown(chips_html(mask, features, legend=legend), unsafe_allow_html=True)


def empty_state(ic, title, body):
    st.markdown(f'<div class="empty">{icon(ic)}<b>{title}</b>{body}</div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{icon("info")}<div>{text}</div></div>', unsafe_allow_html=True)


def style_fig(fig, height=360, legend=True, title=None):
    fig.update_layout(height=height, margin=dict(l=6, r=6, t=(72 if (title and legend) else 46 if (title or legend) else 12), b=6),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
                      font=dict(family=FONT, color=NAVY, size=12),
                      title=dict(text=title, x=0, xanchor="left", y=1, yref="container", yanchor="top",
                                 pad=dict(t=8), font=dict(size=15, color=NAVY)) if title else None,
                      showlegend=legend, hoverlabel=dict(font_family=FONT, bgcolor="#fff"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(size=11)))
    fig.update_xaxes(showgrid=True, gridcolor="#EEF3FA", zeroline=False, linecolor=LINE)
    fig.update_yaxes(showgrid=True, gridcolor="#EEF3FA", zeroline=False, linecolor=LINE)
    return fig


def wide(fn, *a, **k):
    """Widget selebar kolom; aman untuk versi Streamlit lama maupun baru."""
    for extra in ({"width": "stretch"}, {"use_container_width": True}, {}):
        try:
            return fn(*a, **k, **extra)
        except TypeError:
            continue


def show(fig, key=None):
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False, "displayModeBar": False})


# =====================================================================
# STATE & DATA
# =====================================================================
ss = st.session_state
for k, v in {"runs": {}, "data_sig": None, "split_sig": None, "src_mode": 0,
             "gs_opts": dict(DEFAULT_GS_OPTS), "reset_n": 0}.items():
    ss.setdefault(k, v)


@st.cache_data(show_spinner=False)
def load_default():
    return core.read_xlsx_any(str(HERE / "data" / "dataset-uci.xlsx"))


@st.cache_data(show_spinner=False)
def load_upload(name, raw):
    return core.load_table(name, raw)


def ensure_data():
    if "data" not in ss:
        df = load_default()
        d, rep = core.preprocess_gallstone(df, **DEFAULT_GS_OPTS)
        ss.update(raw=df, raw_name=DEFAULT_NAME, is_gs=True, data=d, rep=rep,
                  target=core.GALLSTONE_TARGET, pos_label=1,
                  data_sig=(DEFAULT_NAME, df.shape, tuple(DEFAULT_GS_OPTS.items())))


def class_labels():
    if ss.get("is_gs", True):
        return "Sehat", "Batu empedu"
    return f"Bukan {ss.get('pos_label')}", str(ss.get("pos_label"))


def get_evaluator():
    sig = (ss.data_sig, ss.get("test_size", core.TEST_SIZE_DEFAULT), ss.get("seed_split", 42))
    if ss.get("ev") is None or ss.split_sig != sig:
        ss.ev = core.Evaluator(ss.data, ss.target, test_size=ss.get("test_size", core.TEST_SIZE_DEFAULT),
                               seed=ss.get("seed_split", 42))
        ss.runs = {}
        ss.split_sig = sig
    return ss.ev


def run_result(key):
    r = ss.runs[key]
    if "eval" not in r:
        r["eval"] = core.evaluate(get_evaluator(), r["mask"])
    return r["eval"]


def all_results():
    ev = get_evaluator()
    if "LR" not in ss.runs:
        ss.runs["LR"] = {"method": "LR", "fitness": "—", "lam": None,
                              "mask": np.ones(ev.P, dtype=int), "time": 0.0, "hist": []}
    rows = [{"Model": k, "Metode": r["method"], "Fitness": r["fitness"], **run_result(k)["metrics"],
             "Waktu (s)": r["time"]} for k, r in ss.runs.items()]
    out = pd.DataFrame(rows)
    out["_f"] = out["Fitness"].replace("—", "")
    out["_m"] = out["Metode"].map({"LR": 0, "GA": 1, "SA": 2, "Hybrid GA-SA": 3})
    return out.sort_values(["_f", "_m"]).drop(columns=["_f", "_m"]).set_index("Model")


def pick_final(res, tol=0.01):
    cand = res[res["CV-AUC"] >= res["CV-AUC"].max() - tol]
    return cand.sort_values(["Jumlah Variabel", "CV-AUC"], ascending=[True, False]).index[0]


def model_runs():
    return {k: v for k, v in ss.runs.items() if k != "LR"}


@st.cache_data(show_spinner=False)
def quick_preview(sig, _data, target, default):
    """Pratinjau beranda. Data bawaan: model akhir notebook (LR+GA, 6 variabel).
    Data unggahan: GA cepat dengan fitness AIC."""
    ev = core.Evaluator(_data, target)
    if default:
        feats = notebook_results()["selected"][notebook_results()["final_model"]]
        mask = np.array([int(f in feats) for f in ev.features])
    else:
        mask, _ = core.run_ga(ev.make_fitness("F3: AIC"), ev.P, seed=42, pop_size=20, n_gen=20)
    r = core.evaluate(ev, mask)
    return mask, ev.features, r["metrics"]


ensure_data()


@st.cache_data(show_spinner=False)
def notebook_results():
    """Hasil notebook final (seed 42): tabel perbandingan, uji stabilitas, analisis sensitivitas."""
    return json.loads((HERE / "data" / "notebook_results.json").read_text())


def is_default_data():
    return ss.get("is_gs") and ss.get("raw_name") == DEFAULT_NAME and \
        ss.data_sig == (DEFAULT_NAME, ss.raw.shape, tuple(DEFAULT_GS_OPTS.items()))


def model_label(method, fit, lam):
    """Nama model seperti di notebook: LR+GA, LR+SA, LR+GA+SA (fitness F1, λ = 0,1)."""
    base = {"GA": "LR+GA", "SA": "LR+SA", "Hybrid GA-SA": "LR+GA+SA"}[method]
    if fit == "F1: AUC" and lam is not None and abs(lam - core.LAMBDA_DEFAULT) < 1e-12:
        return base
    return f"{base} ({fit}" + (f", λ={lam:g})" if lam is not None else ")")


# =====================================================================
# GRAFIK ALGORITMA
# =====================================================================
def conv_fig_pop(hist, method, total, height=310):
    it = [h["iter"] for h in hist]
    c = METHOD_COLOR[method]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=it, y=[h["mean"] for h in hist], name="Rata-rata populasi", mode="lines",
                    line=dict(color=tint(c, .55), width=2), fill="tozeroy", fillcolor=tint(c, .08))
    fig.add_scatter(x=it, y=[h["best"] for h in hist], name="Fitness terbaik", mode="lines+markers",
                    line=dict(color=c, width=3.5), marker=dict(size=5))
    fig.add_scatter(x=it, y=[h["k"] for h in hist], name="Jumlah variabel", mode="lines",
                    line=dict(color=ROSE, width=2, shape="hv", dash="dot"), secondary_y=True)
    lo = min(h["mean"] for h in hist)
    fig.update_xaxes(title_text="Generasi", range=[0, total + 1])
    fig.update_yaxes(title_text="Fitness", secondary_y=False, range=[lo - .01, max(h["best"] for h in hist) + .01])
    fig.update_yaxes(title_text="Variabel", secondary_y=True, showgrid=False, rangemode="tozero")
    return style_fig(fig, height, title="Kurva konvergensi")


def conv_fig_sa(hist, total, height=310):
    it = [h["iter"] for h in hist]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=it, y=[h["current"] for h in hist], name="Solusi saat ini", mode="lines",
                    line=dict(color=tint(AMBER, .6), width=2))
    fig.add_scatter(x=it, y=[h["best"] for h in hist], name="Terbaik", mode="lines",
                    line=dict(color=AMBER, width=3.5))
    fig.add_scatter(x=it, y=[h["T"] for h in hist], name="Suhu", mode="lines",
                    line=dict(color=ROSE, width=2, dash="dot"), secondary_y=True)
    fig.update_xaxes(title_text="Tahap suhu", range=[0, total + 1])
    fig.update_yaxes(title_text="Fitness", secondary_y=False)
    fig.update_yaxes(title_text="Suhu (log)", type="log", secondary_y=True, showgrid=False)
    return style_fig(fig, height, title="Kurva konvergensi dan suhu")


def side_fig_pop(pop, features, height=310):
    pop = pop[np.argsort(pop.sum(axis=1))]
    fig = go.Figure(go.Heatmap(z=pop, x=[short(f, 10) for f in features], zmin=0, zmax=1,
                               colorscale=[[0, "#EEF3FA"], [1, BLUE]], showscale=False,
                               xgap=2, ygap=2, hovertemplate="%{x}<extra></extra>"))
    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_yaxes(title_text="Individu", showgrid=False, showticklabels=False)
    return style_fig(fig, height, legend=False, title="Populasi (biru = variabel dipilih)")


def side_fig_sa(hist, total, height=310):
    it = [h["iter"] for h in hist]
    fig = go.Figure()
    fig.add_scatter(x=it, y=[h["accept"] for h in hist], name="Semua perpindahan", mode="lines",
                    line=dict(color=TEAL, width=2.5), fill="tozeroy", fillcolor=tint(TEAL, .15))
    fig.add_scatter(x=it, y=[h["accept_worse"] for h in hist], name="Ke solusi lebih buruk", mode="lines",
                    line=dict(color=ROSE, width=2.5), fill="tozeroy", fillcolor=tint(ROSE, .12))
    fig.update_xaxes(title_text="Tahap suhu", range=[0, total + 1])
    fig.update_yaxes(title_text="Laju penerimaan", range=[0, 1.02], tickformat=".0%")
    return style_fig(fig, height, title="Laju penerimaan solusi")


# =====================================================================
# HALAMAN: BERANDA
# =====================================================================
def page_home():
    d, rep = ss.data, ss.rep
    ev = get_evaluator()
    hero("Seleksi variabel regresi logistik untuk prediksi batu empedu" if ss.get("is_gs")
         else "Seleksi variabel regresi logistik biner",
         "Bandingkan Genetic Algorithm, Simulated Annealing, dan Hybrid GA-SA untuk menemukan kombinasi "
         "variabel paling ringkas yang tetap akurat.", "GallStat Lab", "monitor_heart", small=False)

    n_pos = int(d[ss.target].sum())
    kpis([
        ("groups", "Pasien", f"{len(d)}", f"<b>{len(d) - len(ss.raw)}</b> baris dibersihkan", BLUE),
        ("biotech", "Kandidat prediktor", f"{d.shape[1] - 1}", f"dari {ss.raw.shape[1] - 1} variabel awal", TEAL),
        ("vital_signs", class_labels()[1], f"{n_pos / len(d):.0%}", f"<b>{n_pos}</b> pasien", ROSE),
        ("speed", "VIF tertinggi", f"{rep['vif_after'].max():.1f}", f"turun dari {rep['vif_before'].max():.1f}", AMBER),
    ])
    st.write("")

    runs = model_runs()
    if runs:
        res = all_results()
        final = pick_final(res, ss.get("final_tol", 0.01))
        mask, met = ss.runs[final]["mask"], res.loc[final]
        title, sub = f"Model terbaik saat ini: {final}", "Dipilih dari CV-AUC data latih di halaman Perbandingan model."
    else:
        with st.spinner("Menyiapkan pratinjau model…"):
            mask, _, met = quick_preview(ss.data_sig, d, ss.target, bool(is_default_data()))
        title, sub = (("Model akhir notebook: LR+GA", "Hasil notebook final (seed 42). Jalankan sendiri di halaman "
                       "Seleksi variabel untuk membandingkan metode.") if is_default_data() else
                      ("Pratinjau model", "Hasil cepat GA dengan fitness AIC. Jalankan sendiri untuk "
                       "membandingkan metode."))

    c1, c2 = st.columns([2, 1], gap="medium")
    with c1:
        with card(title, sub, "workspace_premium", BLUE):
            chips(mask, ev.features, f"<b>{int(np.sum(mask))} dari {ev.P}</b> variabel terpilih (biru).")
    with c2:
        with card("Performa pada data uji", None, "analytics", TEAL):
            a, b = st.columns(2)
            a.metric("AUC", f"{met['AUC (uji)']:.3f}")
            b.metric("Accuracy", f"{met['Accuracy']:.3f}")
            a.metric("Sensitivity", f"{met['Recall']:.3f}")
            b.metric("Specificity", f"{met['Specificity']:.3f}")

    st.markdown("#### Tiga algoritma yang dibandingkan")
    c = st.columns(3, gap="medium")
    cards = [
        ("GA", "Genetic Algorithm", "Populasi solusi berevolusi lewat seleksi turnamen, uniform crossover, mutasi "
         "bit-flip, dan elitisme; berhenti bila 15 generasi tanpa perbaikan. Kuat dalam pencarian global.", "Berbasis populasi"),
        ("SA", "Simulated Annealing", "Satu solusi diubah sedikit demi sedikit. Solusi lebih buruk masih bisa diterima "
         "dengan peluang e<sup>Δf/T</sup> agar tidak terjebak.", "Berbasis satu solusi"),
        ("Hybrid GA-SA", "Hybrid GA-SA", "Hybrid sekuensial: GA ringan (populasi 30, maks. 40 generasi) menjelajah "
         "lebih dulu, lalu SA bersuhu rendah (T<sub>0</sub> = 0,01; α = 0,93) memoles solusi terbaik GA.",
         "Gabungan keduanya"),
    ]
    for col, (k, t, body, tag) in zip(c, cards):
        colr = METHOD_COLOR[k]
        col.markdown(f'<div class="meth"><div class="ic" style="background:{tint(colr)};color:{colr}">'
                     f'{icon(METHOD_ICON[k])}</div><h4>{t}</h4><p>{body}</p>'
                     f'<span class="tag" style="background:{tint(colr)};color:{colr}">{tag}</span></div>',
                     unsafe_allow_html=True)

    st.markdown("#### Tiga ukuran fitness")
    c = st.columns(3, gap="medium")
    fits = [("F1: AUC", "CV-AUC − λ·k/p", "Kemampuan membedakan pasien sakit dan sehat", "query_stats"),
            ("F2: ACC", "CV-Accuracy − λ·k/p", "Ketepatan klasifikasi pada ambang 0,5", "task_alt"),
            ("F3: AIC", "−AIC / n", "Kecocokan model dengan penalti 2 per parameter; paling cepat", "balance")]
    for col, (k, f, desc, ic) in zip(c, fits):
        colr = FIT_COLOR[k]
        col.markdown(kpi_html(ic, k, f'<span style="font-size:1.15rem">{f}</span>', desc, colr),
                     unsafe_allow_html=True)

    st.markdown("#### Mulai")
    c = st.columns(4)
    c[0].page_link(PAGES["data"], label="Periksa dan bersihkan data", icon=":material/cleaning_services:")
    c[1].page_link(PAGES["eda"], label="Jelajahi pola data", icon=":material/insights:")
    c[2].page_link(PAGES["select"], label="Jalankan seleksi variabel", icon=":material/genetics:")
    c[3].page_link(PAGES["predict"], label="Hitung risiko pasien", icon=":material/stethoscope:")
    st.write("")
    note("Dashboard ini adalah alat bantu belajar statistika, bukan alat diagnosis medis.")


# =====================================================================
# HALAMAN: DATA & PREPROCESSING
# =====================================================================
def page_data():
    hero("Data dan preprocessing", "Pilih sumber data, atur aturan pembersihan, lalu lihat apa saja yang dibuang "
         "dan mengapa.", "Langkah 1", "cleaning_services")
    left, right = st.columns([1, 2.4], gap="medium")

    with left:
        with card("Sumber data", None, "database", BLUE):
            src = st.radio("Sumber data", ["Dataset bawaan", "Unggah file"], index=ss.src_mode,
                           horizontal=True, label_visibility="collapsed")
            ss.src_mode = 0 if src == "Dataset bawaan" else 1
            raw = name = None
            if ss.src_mode == 1:
                up = st.file_uploader("File CSV atau XLSX", type=["csv", "xlsx", "xls"],
                                      help="Baris = observasi, kolom = variabel. Respon harus biner.")
                if up is not None:
                    raw, name = load_upload(up.name, up.getvalue()), up.name
                else:
                    st.caption(f"Belum ada file baru. Data aktif: {ss.raw_name}")
            else:
                raw, name = load_default(), DEFAULT_NAME
                st.caption("UCI Gallstone: 319 pasien, 38 prediktor demografi, bioimpedansi, dan laboratorium.")

        if raw is not None:
            gs = core.is_gallstone(raw)
            with card("Aturan pembersihan", None, "tune", TEAL):
                if gs:
                    g = ss.gs_opts
                    target, pos = core.GALLSTONE_TARGET, 1
                    o_imp = st.toggle("Buang nilai yang mustahil", g["drop_implausible"],
                                      help="Obesity > 200%, Muscle Mass < 10 kg, trigliserida < 10, HDL > 150")
                    o_idt = st.toggle("Buang baris yang melanggar rumus", g["identity_tol"] is not None,
                                      help="Misalnya TBW harus sama dengan ECW + ICW")
                    tol = st.slider("Toleransi selisih rumus", 0.5, 10.0, float(g["identity_tol"] or 2.0), 0.5,
                                    disabled=not o_idt)
                    o_der = st.toggle("Buang variabel turunan", g["drop_derived"],
                                      help="Variabel yang nilainya dihitung dari variabel lain")
                    o_sep = st.toggle("Buang variabel dengan separasi", g["drop_separation"],
                                      help="Hyperlipidemia: semua pasien bernilai 1 mengidap batu empedu")
                    o_com = st.toggle("Jadikan Comorbidity biner", g["recode_comorbidity"],
                                      help="Kategori 2 dan 3 hanya berisi 1 dan 2 pasien")
                    opts = dict(drop_implausible=o_imp, identity_tol=tol if o_idt else None,
                                drop_derived=o_der, drop_separation=o_sep, recode_comorbidity=o_com)
                    ss.gs_opts = dict(opts)
                    sig = (name, raw.shape, tuple(opts.items()))
                else:
                    target = st.selectbox("Variabel respon (Y)", raw.columns, index=len(raw.columns) - 1)
                    levels = sorted(raw[target].dropna().unique(), key=str)
                    if len(levels) != 2:
                        st.error(f"Variabel respon harus punya tepat 2 kategori; '{target}' punya {len(levels)}. "
                                 "Pilih kolom lain.")
                        return
                    pos = st.selectbox("Kategori yang dimodelkan (Y = 1)", levels, index=1)
                    o_sep = st.toggle("Buang variabel dengan separasi", True)
                    onehot = st.number_input("Kolom teks dengan kategori sebanyak ini atau kurang dijadikan dummy",
                                             2, 30, 10)
                    opts = dict(positive=pos, drop_separation=o_sep, onehot_max=int(onehot))
                    sig = (name, raw.shape, target, str(pos), o_sep, int(onehot))

            if sig != ss.data_sig:
                try:
                    d, rep = (core.preprocess_gallstone(raw, **opts) if gs
                              else core.preprocess_generic(raw, target, **opts))
                except Exception as e:
                    st.error(f"Preprocessing gagal: {e}")
                    return
                if d.shape[1] < 3 or d[target].nunique() < 2:
                    st.error("Setelah dibersihkan, data tinggal kurang dari 2 prediktor atau 1 kelas. "
                             "Longgarkan aturan pembersihan.")
                    return
                ss.update(raw=raw, raw_name=name, is_gs=gs, data=d, rep=rep, target=target,
                          pos_label=pos, data_sig=sig)
                ss.runs, ss.ev = {}, None
                st.toast("Preprocessing diterapkan. Hasil model sebelumnya dihapus.")

    with right:
        prep_result()


def prep_result():
    raw, d, rep = ss.raw, ss.data, ss.rep
    kpis([
        ("table_rows", "Baris", f"{d.shape[0]}", f"dari {raw.shape[0]} · <b>{d.shape[0] - raw.shape[0]}</b>", BLUE),
        ("view_column", "Prediktor", f"{d.shape[1] - 1}", f"dari {raw.shape[1] - 1} · <b>{d.shape[1] - raw.shape[1]}</b>",
         TEAL),
        ("speed", "VIF tertinggi", f"{rep['vif_after'].max():.1f}", f"sebelumnya <b>{rep['vif_before'].max():.1f}</b>",
         AMBER),
        ("call_split", "Separasi", f"{len(rep['separation_after'])}",
         f"sebelumnya <b>{len(rep['separation_before'])}</b> variabel", ROSE),
    ])
    st.write("")
    with card():
        t = st.tabs(["Data bersih", "Baris dibuang", "Variabel dibuang", "Multikolinearitas", "Data mentah"])
        with t[0]:
            st.dataframe(d, width="stretch", height=430)
            st.download_button("Unduh data bersih (CSV)", d.to_csv(index=False).encode(), "data_bersih.csv",
                               "text/csv", icon=":material/download:")
        with t[1]:
            if not rep["rows"]:
                empty_state("check_circle", "Tidak ada baris yang dibuang", "Semua observasi lolos aturan pembersihan.")
            else:
                rr = pd.DataFrame(rep["rows"], columns=["Indeks", "Alasan"])
                cnt = rr["Alasan"].value_counts()
                c1, c2 = st.columns([1, 1.6])
                with c1:
                    fig = go.Figure(go.Pie(labels=cnt.index, values=cnt.values, hole=.62,
                                           marker=dict(colors=[ROSE, AMBER, BLUE][:len(cnt)]),
                                           textinfo="value", textfont_size=15))
                    fig.update_layout(annotations=[dict(text=f"<b>{len(rr)}</b><br>baris", showarrow=False,
                                                        font=dict(size=18, color=NAVY))])
                    fig = style_fig(fig, 320, title="Alasan baris dibuang")
                    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=.5),
                                      margin=dict(t=40, b=40))
                    show(fig)
                with c2:
                    if len(rep.get("identity", [])):
                        st.markdown("**Selisih rumus pada baris yang dibuang**")
                        idt = rep["identity"]
                        diff_cols = [c for c in idt.columns if c != "Baris Excel"]
                        st.dataframe(idt.style.format(precision=2, subset=diff_cols)
                                     .background_gradient(cmap="Reds", vmin=0, vmax=10, subset=diff_cols),
                                     width="stretch", height=250, hide_index=True)
                    if len(rep.get("implausible", [])):
                        st.markdown("**Nilai yang mustahil**")
                        st.dataframe(rep["implausible"], width="stretch", hide_index=True)
                    if not len(rep.get("identity", [])) and not len(rep.get("implausible", [])):
                        rr.insert(1, "Baris Excel", rr["Indeks"] + 2)
                        st.dataframe(rr, width="stretch", hide_index=True)
        with t[2]:
            if rep["cols"]:
                st.dataframe(pd.DataFrame(rep["cols"], columns=["Variabel", "Alasan"]), width="stretch",
                             hide_index=True)
            else:
                empty_state("check_circle", "Tidak ada variabel yang dibuang",
                            "Semua kolom dipakai sebagai kandidat prediktor.")
            if "comorbidity_before" in rep:
                st.caption(f"Comorbidity sebelum diubah: {rep['comorbidity_before']}. Sesudahnya 0 = tidak ada, 1 = ada.")
        with t[3]:
            v = pd.DataFrame({"Sebelum": rep["vif_before"], "Sesudah": rep["vif_after"]}) \
                .sort_values("Sebelum", ascending=False).head(16)
            fig = go.Figure()
            fig.add_bar(y=[short(i) for i in v.index], x=v["Sebelum"], name="Sebelum", orientation="h",
                        marker_color="#CBD7E8")
            fig.add_bar(y=[short(i) for i in v.index], x=v["Sesudah"], name="Sesudah", orientation="h",
                        marker_color=BLUE)
            fig.add_vline(x=10, line_dash="dash", line_color=ROSE, annotation_text="batas 10",
                          annotation_font_color=ROSE)
            fig.update_layout(barmode="group", yaxis=dict(autorange="reversed"), xaxis_type="log", bargap=.25)
            show(style_fig(fig, 540, title="VIF tertinggi, sebelum dan sesudah dibersihkan"))
            st.caption("Variabel yang sudah dibuang tidak punya batang 'sesudah'. VIF > 10 berarti multikolinearitas kuat.")
        with t[4]:
            st.dataframe(raw, width="stretch", height=430)


# =====================================================================
# HALAMAN: EKSPLORASI
# =====================================================================
def page_eda():
    hero("Eksplorasi data", "Kenali sebaran tiap variabel, perbedaan antara pasien sehat dan sakit, serta "
         "hubungan antarvariabel.", "Langkah 2", "insights")
    d, target = ss.data, ss.target
    lab0, lab1 = class_labels()
    dl = d.copy()
    dl["Kelas"] = np.where(dl[target] == 1, lab1, lab0)
    X = d.drop(columns=target)
    binv = [c for c in X if X[c].nunique() <= 2]
    numv = [c for c in X if c not in binv] or list(X.columns)
    uni = core.univariate_table(d, target)
    cnt = dl["Kelas"].value_counts().reindex([lab0, lab1])

    kpis([
        ("favorite", lab0, f"{cnt[lab0]}", f"<b>{cnt[lab0] / len(d):.0%}</b> dari pasien", TEAL),
        ("vital_signs", lab1, f"{cnt[lab1]}", f"<b>{cnt[lab1] / len(d):.0%}</b> dari pasien", ROSE),
        ("stacked_bar_chart", "Numerik / biner", f"{len(numv)} / {len(binv)}", "jenis prediktor", BLUE),
        ("science", "Berbeda nyata", f"{(uni['Signifikan'] == 'Ya').sum()} / {len(uni)}", "uji univariat α = 5%", AMBER),
    ])
    st.write("")

    with card():
        t = st.tabs(["Sebaran per variabel", "Perbedaan antarkelas", "Korelasi", "Dua variabel", "Statistik deskriptif"])
        with t[0]:
            c1, c2 = st.columns([1, 3], gap="large")
            with c1:
                var = st.selectbox("Variabel", X.columns, index=X.columns.get_loc(numv[0]))
                is_bin = X[var].nunique() <= 2
                if is_bin:
                    kind = st.radio("Bentuk grafik", ["Proporsi (%)", "Jumlah pasien"], horizontal=True,
                                    key="eda_kind_bin")
                    st.caption("Variabel biner (0/1): box dan violin tidak bermakna, jadi yang ditampilkan "
                               "proporsi atau jumlah pasien per kategori.")
                else:
                    kind = st.radio("Bentuk grafik", ["Histogram", "Box", "Violin"], horizontal=True,
                                    key="eda_kind_num")
                r = uni.loc[var]
                if is_bin:
                    v0, v1, lb = f"{r['Rata-rata (0)']:.0%}", f"{r['Rata-rata (1)']:.0%}", f"{var} = 1 pada"
                else:
                    v0, v1, lb = f"{r['Rata-rata (0)']:.3g}", f"{r['Rata-rata (1)']:.3g}", "Rata-rata"
                st.markdown(kpi_html("favorite", f"{lb} {lab0}", v0, "", TEAL), unsafe_allow_html=True)
                st.write("")
                st.markdown(kpi_html("vital_signs", f"{lb} {lab1}", v1, "", ROSE), unsafe_allow_html=True)
                st.write("")
                ok = r["p-value"] < .05
                st.markdown(f'<span class="verdict" style="background:{tint(ROSE if ok else SLATE)};'
                            f'color:{ROSE if ok else MUTED}">{icon("science")}p = {r["p-value"]:.4f} · '
                            f'{"berbeda nyata" if ok else "tidak berbeda nyata"}</span>', unsafe_allow_html=True)
            with c2:
                order = {"Kelas": [lab0, lab1]}
                if is_bin:
                    pct = kind == "Proporsi (%)"
                    ct = pd.crosstab(dl[var], dl["Kelas"], normalize="index" if pct else False) \
                        .reindex(columns=[lab0, lab1])
                    xs = [f"{var} = {int(i) if float(i).is_integer() else i}" for i in ct.index]
                    fig = go.Figure([go.Bar(x=xs, y=ct[c], name=c, marker_color=col,
                                            text=[f"{v:.0%}" if pct else f"{v:.0f}" for v in ct[c]],
                                            textposition="inside")
                                     for c, col in zip(ct.columns, CLASS_COLOR)])
                    fig.update_layout(barmode="stack" if pct else "group",
                                      yaxis_tickformat=".0%" if pct else None)
                    fig.update_yaxes(title_text="Proporsi" if pct else "Jumlah pasien")
                    ttl = f"{'Proporsi' if pct else 'Jumlah'} kelas menurut {var}"
                elif kind == "Histogram":
                    fig = px.histogram(dl, x=var, color="Kelas", barmode="overlay", opacity=.72, nbins=30,
                                       color_discrete_sequence=CLASS_COLOR, category_orders=order)
                    ttl = f"Sebaran {var}"
                elif kind == "Box":
                    fig = px.box(dl, x="Kelas", y=var, color="Kelas", points="all",
                                 color_discrete_sequence=CLASS_COLOR, category_orders=order)
                    ttl = f"{var} per kelas"
                else:
                    fig = px.violin(dl, x="Kelas", y=var, color="Kelas", box=True,
                                    color_discrete_sequence=CLASS_COLOR, category_orders=order)
                    ttl = f"{var} per kelas"
                show(style_fig(fig, 450, title=ttl))

        with t[1]:
            u = uni.copy()
            u["-log10 p"] = -np.log10(u["p-value"].clip(lower=1e-300))
            u = u.sort_values("-log10 p")
            c1, c2 = st.columns([1.1, 1], gap="large")
            with c1:
                fig = go.Figure(go.Bar(x=u["-log10 p"], y=[short(i) for i in u.index], orientation="h",
                                       marker=dict(color=np.where(u["p-value"] < .05, ROSE, "#CBD7E8")),
                                       customdata=u[["p-value"]].values,
                                       hovertemplate="%{y}: p = %{customdata[0]:.4g}<extra></extra>"))
                fig.add_vline(x=-np.log10(.05), line_dash="dash", line_color=NAVY, annotation_text="p = 0,05")
                show(style_fig(fig, 640, legend=False, title="Kekuatan pembeda tiap variabel (−log10 p)"))
            with c2:
                st.dataframe(uni.sort_values("p-value").style.format(precision=4)
                             .map(lambda v: f"color:{ROSE};font-weight:700" if v == "Ya" else "", subset=["Signifikan"]),
                             width="stretch", height=640)
            st.caption("Uji satu per satu ini hanya untuk eksplorasi. Seleksi variabel dilakukan GA/SA secara multivariat.")

        with t[2]:
            corr = X.corr()
            c1, c2 = st.columns([2, 1], gap="large")
            with c1:
                fig = px.imshow(corr, color_continuous_scale=[[0, BLUE], [.5, "#FFFFFF"], [1, ROSE]], zmin=-1, zmax=1,
                                aspect="auto", x=[short(c) for c in corr.columns], y=[short(c) for c in corr.index])
                show(style_fig(fig, 620, legend=False, title="Korelasi Pearson antarprediktor"))
            with c2:
                up = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
                top = up.reindex(up.abs().sort_values(ascending=False).index).head(12)
                st.markdown("**Pasangan paling berkorelasi**")
                st.dataframe(pd.DataFrame({"Variabel 1": [short(a) for a, b in top.index],
                                           "Variabel 2": [short(b) for a, b in top.index], "r": top.values}).style
                             .format({"r": "{:.3f}"}).background_gradient(cmap="RdBu_r", subset=["r"], vmin=-1, vmax=1),
                             width="stretch", hide_index=True, height=470)

        with t[3]:
            c1, c2, c3 = st.columns([1, 1, 1])
            xv = c1.selectbox("Sumbu X", X.columns, index=X.columns.get_loc(numv[0]))
            yv = c2.selectbox("Sumbu Y", X.columns, index=X.columns.get_loc(numv[min(1, len(numv) - 1)]))
            c3.markdown(kpi_html("link", "Korelasi", f"{d[xv].corr(d[yv]):.3f}", "Pearson", VIOLET),
                        unsafe_allow_html=True)
            fig = px.scatter(dl, x=xv, y=yv, color="Kelas", color_discrete_sequence=CLASS_COLOR,
                             category_orders={"Kelas": [lab0, lab1]}, opacity=.85)
            fig.update_traces(marker=dict(size=10, line=dict(width=1, color="white")))
            show(style_fig(fig, 480))

        with t[4]:
            mode = st.segmented_control("Tampilkan", ["Keseluruhan", "Per kelas"], default="Keseluruhan") \
                or "Keseluruhan"
            if mode == "Keseluruhan":
                desc = X.describe().T
                desc["skewness"] = X.skew()
                st.dataframe(desc.style.format(precision=3), width="stretch", height=520)
            else:
                g = dl.groupby("Kelas")[list(X.columns)].agg(["mean", "std", "median"]).T.unstack()
                g.columns = [f"{a}: {b}" for a, b in g.columns]
                st.dataframe(g.style.format(precision=3), width="stretch", height=520)
            st.download_button("Unduh statistik deskriptif (CSV)", X.describe().T.to_csv().encode(),
                               "statistik_deskriptif.csv", icon=":material/download:")


# =====================================================================
# HALAMAN: SELEKSI VARIABEL
# =====================================================================
FIT_HELP = {
    "F1: AUC": "CV-AUC − λ·k/p. Fitness utama di notebook dan laporan (λ = 0,1).",
    "F2: ACC": "CV-Accuracy − λ·k/p. Mengutamakan ketepatan klasifikasi.",
    "F3: AIC": "−AIC/n. Penalti jumlah variabel bawaan; paling cepat.",
}


def page_select():
    hero("Seleksi variabel", "Atur fitness dan algoritma di panel kiri, lalu lihat pencariannya berjalan secara "
         "langsung di sebelah kanan.", "Langkah 3", "genetics")
    ev = get_evaluator()
    left, right = st.columns([1, 2.5], gap="medium")

    with left:
        with card("Pengaturan", None, "tune", BLUE):
            fit = st.segmented_control("Fitness", list(core.FITNESS_INFO), default="F1: AUC") or "F1: AUC"
            st.caption(FIT_HELP[fit])
            lam = st.slider("Penalti per variabel (λ)", 0.0, 0.5, 0.1, 0.01, disabled=fit == "F3: AIC",
                            help="Makin besar, makin sedikit variabel yang dipilih.")
            methods = st.pills("Algoritma", ["GA", "SA", "Hybrid GA-SA"], selection_mode="multi",
                               default=["GA", "SA", "Hybrid GA-SA"])
            c1, c2 = st.columns(2)
            seed = c1.number_input("Seed", 0, 9999, 42, help="Seed sama menghasilkan hasil yang sama.")
            upd = c2.number_input("Animasi tiap", 1, 10, 2, help="Perbarui tampilan setiap … iterasi.")

            with wide(st.popover, "Pembagian data", icon=":material/call_split:"):
                ts = st.slider("Proporsi data uji", 0.1, 0.4, ss.get("test_size", core.TEST_SIZE_DEFAULT), 0.05)
                sd = st.number_input("Seed pembagian", 0, 9999, ss.get("seed_split", 42))
                if (ts, int(sd)) != (ss.get("test_size", core.TEST_SIZE_DEFAULT), ss.get("seed_split", 42)):
                    ss.test_size, ss.seed_split = ts, int(sd)
                    ev = get_evaluator()
                st.caption(f"{len(ev.y_train)} data latih, {len(ev.y_test)} data uji. "
                           "Mengubah pembagian menghapus hasil sebelumnya.")

            with wide(st.popover, "Parameter algoritma", icon=":material/settings:"):
                tg, tsa, th = st.tabs(["GA", "SA", "Hybrid"])
                with tg:
                    G = core.GA_DEFAULT
                    use_1p = st.toggle("Peluang mutasi = 1/p", True, key="ga_1p",
                                       help=f"Nilai baku notebook: 1/p = {1 / ev.P:.4f}.")
                    ga = dict(pop_size=st.slider("Ukuran populasi", 10, 100, G["pop_size"], 2, key="ga_pop"),
                              n_gen=st.slider("Generasi maksimum", 10, 150, G["n_gen"], 5, key="ga_gen"),
                              pc=st.slider("Peluang crossover (uniform)", 0.0, 1.0, G["pc"], 0.05, key="ga_pc"),
                              pm=None if use_1p else st.slider("Peluang mutasi per gen", 0.0, 0.3, 0.03, 0.005,
                                                               format="%.3f", key="ga_pm"),
                              tour_k=st.slider("Ukuran turnamen", 2, 7, G["tour_k"], key="ga_k"),
                              stagnation=st.slider("Batas stagnasi (generasi)", 5, 50, G["stagnation"], key="ga_st"),
                              init_prob=st.slider("Peluang gen aktif awal", 0.1, 0.9, G["init_prob"], 0.05, key="ga_ip"))
                    st.caption("Elitisme 1 kromosom terbaik, seperti di notebook.")
                with tsa:
                    S = core.SA_DEFAULT
                    sa = dict(T0=st.select_slider("Suhu awal T₀", [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 1.0],
                                                  S["T0"]),
                              alpha=st.slider("Laju pendinginan α", 0.80, 0.99, S["alpha"], 0.01),
                              T_min=st.select_slider("Suhu minimum", [1e-5, 1e-4, 1e-3], S["T_min"]),
                              iter_per_T=st.slider("Langkah per suhu", 5, 50, S["iter_per_T"]),
                              n_flips=st.slider("Bit dibalik per langkah (maks.)", 1, 3, S["n_flips"]),
                              init_prob=st.slider("Peluang gen aktif awal", 0.1, 0.9, S["init_prob"], 0.05,
                                                  key="sa_ip"))
                    st.caption(f"{core.sa_stages(sa['T0'], sa['alpha'], sa['T_min'])} tingkat suhu.")
                with th:
                    HG, HS = core.HY_GA_DEFAULT, core.HY_SA_DEFAULT
                    st.markdown("**Fase GA**")
                    hy_ga = dict(pop_size=st.slider("Ukuran populasi", 10, 100, HG["pop_size"], 2, key="hy_pop"),
                                 n_gen=st.slider("Generasi maksimum", 10, 150, HG["n_gen"], 5, key="hy_gen"),
                                 stagnation=st.slider("Batas stagnasi", 5, 50, HG["stagnation"], key="hy_st"))
                    st.markdown("**Fase SA** (mulai dari solusi terbaik GA, seed + 1)")
                    hy_sa = dict(T0=st.select_slider("Suhu awal T₀", [0.001, 0.005, 0.01, 0.02, 0.05], HS["T0"],
                                                     key="hy_t0"),
                                 alpha=st.slider("Laju pendinginan α", 0.80, 0.99, HS["alpha"], 0.01, key="hy_a"))
                    st.caption("Peluang crossover, mutasi, dan ukuran turnamen fase GA mengikuti tab GA.")
                hy_ga.update(pc=ga["pc"], pm=ga["pm"], tour_k=ga["tour_k"], init_prob=ga["init_prob"])
                hy = {"ga": hy_ga, "sa": hy_sa}

            go_btn = wide(st.button, "Jalankan seleksi", type="primary", icon=":material/play_arrow:",
                          disabled=not methods)
            if not methods:
                st.caption("Pilih minimal satu algoritma.")

        runs = model_runs()
        if runs and not go_btn:
            if wide(st.button, "Hapus semua hasil", icon=":material/delete:"):
                ss.runs = {}
                st.rerun()

    with right:
        if go_btn:
            live_run(ev, fit, lam, methods, int(seed), int(upd), ga, sa, hy)
        elif runs:
            saved_runs(ev, runs)
        else:
            with card():
                empty_state("genetics", "Belum ada hasil seleksi",
                            f"Ada <b style='display:inline'>{ev.P}</b> kandidat variabel, atau {2 ** ev.P:,.0f} "
                            "kemungkinan kombinasi.<br>Pilih fitness dan algoritma, lalu tekan "
                            "<b style='display:inline'>Jalankan seleksi</b>. Pengaturan bawaan sama dengan notebook "
                            "(F1, λ = 0,1, seed 42), sehingga hasilnya sama dengan laporan: LR+GA 6 variabel, "
                            "LR+SA 9 variabel, LR+GA+SA 7 variabel. Tiap algoritma butuh sekitar 30 sampai 45 detik.")
                st.write("")
                chips(np.zeros(ev.P, dtype=int), ev.features, "Kandidat variabel. Yang terpilih akan berubah menjadi biru.")


def live_run(ev, fit, lam, methods, seed, upd, ga, sa, hy):
    fit_fn = ev.make_fitness(fit, lam)
    for m in methods:
        colr = METHOD_COLOR[m]
        with card(f"{m} · {fit}", "Sedang berjalan…", METHOD_ICON[m], colr):
            prog = st.progress(0.0, text="Memulai…")
            ph_k = st.empty()
            ph_chips = st.empty()
            c1, c2 = st.columns([1.35, 1])
            ph_conv, ph_side = c1.empty(), c2.empty()
        hist, t0, prev = [], time.time(), [None]

        def cb(info, m=m, colr=colr):
            hist.append(info)
            i, total = info["iter"], info["total"]
            if i % upd and i != total:
                return
            unit = "Tahap suhu" if m == "SA" else ("Iterasi (generasi GA lalu tahap suhu SA)" if m == "Hybrid GA-SA" else "Generasi")
            prog.progress(min(i / total, 1.0), text=f"{unit} {i} dari {total} · {time.time() - t0:.0f} detik")
            if m == "SA":
                extra = [("device_thermostat", "Suhu", f"{info['T']:.4f}", "makin lama makin dingin", ROSE),
                         ("swap_horiz", "Penerimaan", f"{info['accept']:.0%}", "langkah diterima", TEAL)]
                cur = info["cur_mask"]
            else:
                extra = [("groups", "Rata-rata populasi" if info.get("phase") == "GA" else "Solusi saat ini",
                          f"{info['mean']:.4f}", "fitness", TEAL),
                         ("device_thermostat", "Suhu fase SA", f"{info['T']:.4f}", "", ROSE)
                         if info.get("phase") == "SA" else
                         ("timeline", "Generasi" if m == "GA" else "Generasi fase GA", f"{i}",
                          f"maks. {ga['n_gen'] if m == 'GA' else hy['ga']['n_gen']}", VIOLET)]
                cur = info["mask"]
            items = [("trophy", "Fitness terbaik", f"{info['best']:.4f}", fit, colr),
                     ("checklist", "Variabel dipilih", f"{info['k']}", f"dari {ev.P}", BLUE)] + extra
            ph_k.markdown('<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:.7rem;margin:.4rem 0 .9rem 0">'
                          + "".join(kpi_html(*it) for it in items) + "</div>", unsafe_allow_html=True)
            ph_chips.markdown(chips_html(cur, ev.features, prev[0],
                                         ("Solusi yang sedang dicoba" if m == "SA" else "Kromosom terbaik")
                                         + ". Bingkai kuning = baru berubah."), unsafe_allow_html=True)
            prev[0] = cur
            if m == "SA":
                ph_conv.plotly_chart(conv_fig_sa(hist, total), width="stretch", key=f"cv{m}{i}",
                                     config={"displayModeBar": False})
                ph_side.plotly_chart(side_fig_sa(hist, total), width="stretch", key=f"sd{m}{i}",
                                     config={"displayModeBar": False})
            else:
                ph_conv.plotly_chart(conv_fig_pop(hist, m, total), width="stretch", key=f"cv{m}{i}",
                                     config={"displayModeBar": False})
                ph_side.plotly_chart(side_fig_pop(info["pop"], ev.features), width="stretch", key=f"sd{m}{i}",
                                     config={"displayModeBar": False})

        params = {"GA": ga, "SA": sa, "Hybrid GA-SA": hy}[m]
        if m == "GA":
            mask, _ = core.run_ga(fit_fn, ev.P, seed=seed, callback=cb, **ga)
        elif m == "SA":
            mask, _ = core.run_sa(fit_fn, ev.P, seed=seed, callback=cb, **sa)
        else:
            mask, _ = core.run_hybrid(fit_fn, ev.P, ga=hy["ga"], sa=hy["sa"], seed=seed, callback=cb)
        el = time.time() - t0
        prog.progress(1.0, text=f"Selesai dalam {el:.1f} detik")
        ph_chips.markdown(chips_html(mask, ev.features, legend=f"Solusi akhir: <b>{int(mask.sum())} variabel</b>, "
                                                               f"fitness {fit_fn(mask):.4f}."), unsafe_allow_html=True)
        lam_used = lam if fit != "F3: AIC" else None
        ss.runs[model_label(m, fit, lam_used)] = {"method": m, "fitness": fit, "lam": lam_used, "seed": seed,
                                   "mask": mask, "time": el, "hist": hist, "params": params}
        st.write("")
    st.success("Seleksi selesai. Bandingkan hasilnya di halaman Perbandingan model.", icon=":material/check_circle:")
    st.page_link(PAGES["compare"], label="Buka perbandingan model", icon=":material/compare_arrows:")


def saved_runs(ev, runs):
    with card(f"{len(runs)} hasil tersimpan", "Pilih tab untuk melihat proses dan hasil tiap run.", "history", BLUE):
        keys = list(runs)
        tabs = st.tabs(keys)
        for tab, k in zip(tabs, keys):
            r = runs[k]
            colr = METHOD_COLOR[r["method"]]
            with tab:
                st.markdown('<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:.7rem;margin:.3rem 0 .9rem 0">'
                            + "".join(kpi_html(*it) for it in [
                                ("checklist", "Variabel dipilih", f"{int(r['mask'].sum())}", f"dari {ev.P}", BLUE),
                                ("trophy", "Fitness terbaik", f"{r['hist'][-1]['best']:.4f}" if r["hist"] else "–",
                                 r["fitness"], colr),
                                ("timer", "Waktu", f"{r['time']:.1f} s", "durasi run", TEAL),
                                ("tune", "λ", f"{r['lam']}" if r["lam"] is not None else "–", "penalti", AMBER)])
                            + "</div>", unsafe_allow_html=True)
                chips(r["mask"], ev.features, "Biru = variabel masuk model.")
                h = r["hist"]
                c1, c2 = st.columns([1.35, 1])
                with c1:
                    show(conv_fig_sa(h, len(h)) if r["method"] == "SA" else conv_fig_pop(h, r["method"], len(h)),
                         key=f"svc{k}")
                with c2:
                    show(side_fig_sa(h, len(h)) if r["method"] == "SA" else side_fig_pop(h[-1]["pop"], ev.features),
                         key=f"svs{k}")


# =====================================================================
# HALAMAN: PERBANDINGAN
# =====================================================================
def page_compare():
    hero("Perbandingan model", "Model dengan semua variabel dibandingkan dengan hasil setiap algoritma dan "
         "fitness.", "Langkah 4", "compare_arrows")
    ev = get_evaluator()
    if not model_runs():
        with card():
            empty_state("compare_arrows", "Belum ada hasil seleksi variabel",
                        "Untuk sementara hanya model dengan semua variabel yang ditampilkan.")
            st.page_link(PAGES["select"], label="Jalankan seleksi variabel", icon=":material/genetics:")
        st.write("")
    with st.spinner("Menghitung metrik…"):
        res = all_results()

    final = pick_final(res, ss.get("final_tol", 0.01))
    fr = res.loc[final]
    c1, c2 = st.columns([2.2, 1], gap="medium")
    with c1:
        with card(f"Rekomendasi: {final}", f"CV-AUC {fr['CV-AUC']:.4f} pada data latih. "
                  "Variabel paling sedikit di antara model dengan CV-AUC hampir tertinggi.", "workspace_premium", BLUE):
            chips(ss.runs[final]["mask"], ev.features)
    with c2:
        with card("Aturan pemilihan", None, "rule", VIOLET):
            tol = st.slider("Toleransi CV-AUC", 0.0, 0.05, ss.get("final_tol", 0.01), 0.005,
                            help="Model dengan CV-AUC ≥ tertinggi − toleransi menjadi kandidat; dipilih yang "
                                 "variabelnya paling sedikit.")
            if tol != ss.get("final_tol", 0.01):
                ss.final_tol = tol
                st.rerun()
            st.caption("Memakai data latih, bukan data uji, agar tidak bias.")
    st.write("")
    kpis([
        ("checklist", "Variabel", f"{int(fr['Jumlah Variabel'])}", f"dari {ev.P}", BLUE),
        ("query_stats", "AUC data uji", f"{fr['AUC (uji)']:.3f}", f"LR {res.loc['LR', 'AUC (uji)']:.3f}", TEAL),
        ("task_alt", "Accuracy", f"{fr['Accuracy']:.3f}", f"LR {res.loc['LR', 'Accuracy']:.3f}", AMBER),
        ("verified", "Koefisien signifikan", f"{int(fr['Var. Signifikan'])} / {int(fr['Jumlah Variabel'])}",
         "uji Wald α = 5%", VIOLET),
    ])
    st.write("")

    with card():
        t = st.tabs(["Tabel", "Grafik", "ROC dan confusion matrix", "Variabel terpilih", "Uji Wald dan odds ratio"])
        with t[0]:
            cols = ["Metode", "Fitness", "Jumlah Variabel", "CV-AUC", "Accuracy", "Precision", "Recall", "Specificity",
                    "F1-Score", "AUC (uji)", "AIC", "BIC", "Var. Signifikan", "Waktu (s)"]
            sty = res[cols].style.format(precision=3) \
                .format("{:.0f}", subset=["Jumlah Variabel", "Var. Signifikan"]) \
                .format("{:.1f}", subset=["AIC", "BIC", "Waktu (s)"]) \
                .background_gradient(cmap="Blues", subset=["AUC (uji)", "Accuracy", "F1-Score", "CV-AUC"]) \
                .apply(lambda r: ["background-color:#FFF4D6;font-weight:700" if r.name == final else "" for _ in r],
                       axis=1)
            st.dataframe(sty, width="stretch")
            st.caption("Baris kuning = model rekomendasi. Biru lebih pekat = nilai lebih tinggi.")
            st.download_button("Unduh tabel (CSV)", res.to_csv().encode(), "perbandingan_model.csv",
                               icon=":material/download:")

        with t[1]:
            pr = res.reset_index()
            c1, c2 = st.columns(2, gap="large")
            with c1:
                metric = st.selectbox("Metrik", ["AUC (uji)", "Accuracy", "F1-Score", "Recall", "Specificity",
                                                 "CV-AUC", "BIC", "Jumlah Variabel", "Waktu (s)"])
                fig = px.bar(pr, x="Model", y=metric, color="Metode", color_discrete_map=METHOD_COLOR,
                             text_auto=".3f")
                fig.update_traces(marker_line_width=0, textposition="outside")
                fig.update_layout(xaxis_tickangle=-25, xaxis_title=None, bargap=.35)
                show(style_fig(fig, 440, title=metric))
            with c2:
                fig = px.scatter(pr, x="Jumlah Variabel", y="AUC (uji)", color="Fitness", symbol="Metode",
                                 hover_name="Model", color_discrete_map=FIT_COLOR)
                fig.update_traces(marker=dict(size=18, line=dict(width=2, color="white")))
                show(style_fig(fig, 510, title="Jumlah variabel vs AUC data uji"))
            radar_m = ["Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "AUC (uji)"]
            fig = go.Figure()
            for k in res.index:
                vals = res.loc[k, radar_m].astype(float).tolist()
                fig.add_scatterpolar(r=vals + vals[:1], theta=radar_m + radar_m[:1], name=k, fill="toself",
                                     opacity=.5, line=dict(color=METHOD_COLOR.get(ss.runs[k]["method"])))
            fig.update_layout(polar=dict(radialaxis=dict(range=[0.5, 1], gridcolor=LINE), bgcolor="#FBFCFE"))
            show(style_fig(fig, 470, title="Profil performa pada data uji"))

        with t[2]:
            pick = st.multiselect("Model yang ditampilkan", list(res.index),
                                  default=list(dict.fromkeys(["LR", final])))
            c1, c2 = st.columns([1.2, 1], gap="large")
            with c1:
                fig = go.Figure()
                for k in pick:
                    fpr, tpr = run_result(k)["roc"]
                    fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{k} ({res.loc[k, 'AUC (uji)']:.3f})",
                                    line=dict(width=3.5, color=METHOD_COLOR.get(ss.runs[k]["method"])))
                fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=SLATE),
                                showlegend=False)
                fig.update_layout(xaxis_title="1 − specificity", yaxis_title="Sensitivity",
                                  legend=dict(orientation="v", y=0.02, x=0.98, xanchor="right", yanchor="bottom"))
                show(style_fig(fig, 480, title="Kurva ROC data uji"))
            with c2:
                lab0, lab1 = class_labels()
                for k in pick[:4]:
                    cm = run_result(k)["cm"]
                    fig = px.imshow(cm, text_auto=True, color_continuous_scale=[[0, "#EEF4FF"], [1, BLUE]],
                                    x=[f"Prediksi {lab0}", f"Prediksi {lab1}"], y=[lab0, lab1])
                    fig.update_layout(coloraxis_showscale=False)
                    fig.update_traces(textfont_size=18)
                    show(style_fig(fig, 240, legend=False, title=k), key=f"cm_{k}")

        with t[3]:
            sel = pd.DataFrame({k: ss.runs[k]["mask"] for k in res.index}, index=ev.features)
            sel = sel.loc[sel.drop(columns="LR").sum(axis=1).sort_values(ascending=False).index]
            fig = go.Figure(go.Heatmap(z=sel.values, x=list(sel.columns), y=[short(i, 22) for i in sel.index],
                                       colorscale=[[0, "#EEF3FA"], [1, BLUE]], showscale=False, xgap=3, ygap=3,
                                       hovertemplate="%{y} · %{x}<extra></extra>"))
            fig.update_xaxes(tickangle=-25, side="top")
            show(style_fig(fig, max(460, 24 * len(sel)), legend=False, title="Variabel terpilih per model (biru = dipilih)"))
            n_sel = sel.shape[1] - 1
            if n_sel:
                always = sel.index[sel.drop(columns="LR").sum(axis=1) == n_sel]
                st.markdown(f"**Dipilih oleh semua {n_sel} model seleksi:**")
                chips(np.ones(len(always), dtype=int), list(always)) if len(always) else st.caption("Tidak ada.")

        with t[4]:
            k = st.selectbox("Model", list(res.index), index=list(res.index).index(final))
            r = run_result(k)
            info = r["wald_info"]
            kpis([
                ("functions", "Uji G serentak", f"{info['G (LR)']:.1f}", f"p = {info['p-value (G)']:.1e}", BLUE),
                ("percent", "McFadden R²", f"{info['McFadden R²']:.3f}", "pseudo R²", TEAL),
                ("compress", "AIC", f"{info['AIC']:.1f}", "makin kecil makin baik", AMBER),
                ("compress", "BIC", f"{info['BIC']:.1f}", "makin kecil makin baik", VIOLET),
            ])
            st.write("")
            tab = r["wald"]
            c1, c2 = st.columns([1.3, 1], gap="large")
            with c1:
                st.dataframe(tab.style.format(precision=4, na_rep="–")
                             .map(lambda v: f"color:{TEAL};font-weight:700" if v == "Ya"
                                  else (f"color:{SLATE}" if v == "Tidak" else ""), subset=["Signifikan"]),
                             width="stretch", height=min(70 + 36 * len(tab), 720))
                st.caption("Estimasi MLE pada data latih skala asli. Odds ratio = perubahan odds per kenaikan 1 satuan.")
            with c2:
                tt = tab.drop("Intercept").dropna(subset=["OR 2.5%"]).sort_values("Odds Ratio")
                fig = go.Figure(go.Scatter(
                    x=tt["Odds Ratio"], y=[short(i) for i in tt.index], mode="markers",
                    marker=dict(size=14, color=np.where(tt["Odds Ratio"] > 1, ROSE, TEAL),
                                line=dict(width=2, color="white")),
                    error_x=dict(type="data", symmetric=False, array=tt["OR 97.5%"] - tt["Odds Ratio"],
                                 arrayminus=tt["Odds Ratio"] - tt["OR 2.5%"], color=SLATE, thickness=2)))
                fig.add_vline(x=1, line_dash="dash", line_color=NAVY)
                fig.update_layout(xaxis_type="log", xaxis_title="Odds ratio (skala log)")
                show(style_fig(fig, max(320, 42 * len(tt) + 120), legend=False, title="Odds ratio dan CI 95%"))
                st.caption("Merah = menaikkan odds, hijau = menurunkan odds.")


# =====================================================================
# HALAMAN: KALKULATOR
# =====================================================================
def page_predict():
    hero("Kalkulator risiko", "Masukkan data seorang pasien untuk melihat peluangnya menurut model yang dipilih.",
         "Langkah 6", "stethoscope")
    res = all_results()
    med = get_evaluator().X_train.median()      # nilai awal = median data latih, seperti notebook
    keys = list(res.index)
    final = pick_final(res, ss.get("final_tol", 0.01))
    d = ss.data
    lab0, lab1 = class_labels()

    left, right = st.columns([1.25, 1], gap="medium")
    with left:
        with card("Model dan ambang", None, "model_training", VIOLET):
            c1, c2 = st.columns([2, 1])
            k = c1.selectbox("Model", keys, index=keys.index(final),
                             format_func=lambda x: f"{x}  ({int(res.loc[x, 'Jumlah Variabel'])} variabel)"
                                                   + ("  · rekomendasi" if x == final else ""))
            thr = c2.slider("Ambang klasifikasi", 0.1, 0.9, 0.5, 0.05)
            if not model_runs():
                st.caption("Belum ada hasil seleksi, jadi hanya model dengan semua variabel yang tersedia.")
        r = run_result(k)
        tab, cols = r["wald"], r["cols"]
        b0, beta = tab.loc["Intercept", "Koefisien"], tab.loc[cols, "Koefisien"]
        vals = {}
        with card("Data pasien", f"{len(cols)} variabel sesuai model terpilih", "person", BLUE):
            if wide(st.button, "Isi dengan nilai median", icon=":material/restart_alt:"):
                ss.reset_n += 1
                st.rerun()
            g = st.columns(2)
            for i, c in enumerate(cols):
                s = d[c]
                if s.nunique() <= 2:
                    opts = sorted(s.unique())
                    lbl = {0: "Tidak", 1: "Ya"} if set(opts) <= {0, 1} else {o: str(o) for o in opts}
                    if c == "Gender" and ss.get("is_gs"):
                        lbl = {0: "Laki-laki", 1: "Perempuan"}
                    d0 = med[c] if med[c] in opts else opts[0]
                    v = g[i % 2].segmented_control(c, opts, default=d0, key=f"in_{k}_{c}_{ss.reset_n}",
                                                   format_func=lambda v, l=lbl: l.get(v, str(v)))
                    vals[c] = d0 if v is None else v
                else:
                    step = 1.0 if (s % 1 == 0).all() else 0.1
                    vals[c] = g[i % 2].number_input(c, float(s.min()), float(s.max()), float(med[c]), step,
                                                    key=f"in_{k}_{c}_{ss.reset_n}",
                                                    help=f"Rentang data {s.min():g} sampai {s.max():g}, median data latih {med[c]:g}")

    x = pd.Series(vals, dtype=float)
    logit = b0 + float((beta * x).sum())
    p = 1 / (1 + np.exp(-logit))
    contrib = (beta * (x - med[cols])).sort_values()
    level = "Tinggi" if p >= .6 else ("Sedang" if p >= .3 else "Rendah")
    col = ROSE if p >= .6 else (AMBER if p >= .3 else TEAL)
    pos_cls = p >= thr

    with right:
        with card(f"Peluang {lab1.lower()}", None, "monitor_heart", col):
            st.markdown(f'<div class="prob" style="color:{col}">{p:.0%}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="gs-meter"><div class="bar"><div class="zones">'
                f'<div style="width:30%;background:{tint(TEAL, .25)}"></div>'
                f'<div style="width:30%;background:{tint(AMBER, .28)}"></div>'
                f'<div style="width:40%;background:{tint(ROSE, .25)}"></div></div>'
                f'<div class="thr" style="left:{thr * 100:.1f}%"></div><div class="pin" style="left:{p * 100:.1f}%"></div>'
                f'</div><div class="scale"><span style="left:15%">Rendah</span><span style="left:45%">Sedang</span>'
                f'<span style="left:80%">Tinggi</span></div></div>', unsafe_allow_html=True)
            vc = ROSE if pos_cls else TEAL
            st.markdown(f'<span class="verdict" style="background:{tint(vc)};color:{vc}">'
                        f'{icon("emergency" if pos_cls else "verified_user")}Klasifikasi: {lab1 if pos_cls else lab0}</span>'
                        f'&nbsp;<span class="verdict" style="background:{tint(col)};color:{col}">'
                        f'{icon("speed")}Risiko {level.lower()}</span>', unsafe_allow_html=True)
            st.caption(f"Garis putus-putus = ambang {thr:.0%}. Zona: rendah < 30%, sedang 30–60%, tinggi ≥ 60%. "
                       f"Logit = {logit:.2f}.")
        with card("Faktor pendorong", "Dibanding pasien dengan nilai median data latih", "bar_chart", BLUE):
            fig = go.Figure(go.Bar(x=contrib.values, y=[short(i) for i in contrib.index], orientation="h",
                                   marker=dict(color=np.where(contrib.values > 0, ROSE, TEAL)),
                                   hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            fig.add_vline(x=0, line_color=NAVY, line_width=1)
            fig.update_layout(xaxis_title="Pengaruh pada log-odds", bargap=.35)
            show(style_fig(fig, max(240, 40 * len(contrib) + 80), legend=False))
            st.caption("Merah menaikkan risiko, hijau menurunkannya.")

    with st.expander("Rumus model", icon=":material/function:"):
        def tx(n):
            return r"\text{" + short(n).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&") + "}"
        terms = " ".join(f"{'+' if b >= 0 else '-'} {abs(b):.4f}\\cdot {tx(c)}" for c, b in beta.items())
        st.latex(r"\text{logit}(\hat\pi) = " + f"{b0:.4f} " + terms)
        st.latex(r"\hat\pi = \frac{1}{1 + e^{-\text{logit}(\hat\pi)}}")
    note("Angka ini berasal dari model statistik untuk keperluan belajar, bukan diagnosis. "
         "Keputusan medis tetap harus melalui tenaga kesehatan.")


# =====================================================================
# HALAMAN: ANALISIS PARAMETER (hasil notebook + percobaan langsung)
# =====================================================================
EXPERIMENTS = {
    "Dengan vs tanpa GA/SA": ("ALL", None, None),
    "Efek mutasi (GA)": ("GA", "pm", [0.0, 0.01, None, 0.10, 0.30]),
    "Efek crossover (GA)": ("GA", "pc", [0.1, 0.5, 0.8, 1.0]),
    "Efek ukuran populasi (GA)": ("GA", "pop_size", [10, 20, 40, 80]),
    "Efek suhu awal (SA)": ("SA", "T0", [0.001, 0.01, 0.05, 1.0]),
    "Efek laju pendinginan (SA)": ("SA", "alpha", [0.80, 0.90, 0.95]),
}


def mean_curve(curves):
    """Sama dengan mean_curve() di notebook: kurva yang berhenti lebih awal dianggap datar."""
    L = max(len(c) for c in curves)
    return np.array([list(c) + [c[-1]] * (L - len(c)) for c in curves]).mean(axis=0)


def curves_fig(curves, xlabel, height=360, title="Rata-rata fitness terbaik"):
    fig = go.Figure()
    pal = px.colors.sample_colorscale("Viridis", np.linspace(0, .9, max(len(curves), 2)))
    for (name, c), colr in zip(curves.items(), pal):
        fig.add_scatter(x=list(range(1, len(c) + 1)), y=c, name=name, mode="lines", line=dict(width=2.6, color=colr))
    fig.update_xaxes(title_text=xlabel)
    fig.update_yaxes(title_text="Fitness")
    return style_fig(fig, height, title=title)


def run_one(data, target, algo, params, seed, lam):
    """Satu pengaturan dengan cache fitness baru (seperti run_setting di notebook)."""
    ev = core.Evaluator(data, target)
    f = ev.make_fitness("F1: AUC", lam)
    t0 = time.time()
    if algo == "GA":
        mask, h = core.run_ga(f, ev.P, seed=seed, **{**core.GA_DEFAULT, **params})
    elif algo == "SA":
        mask, h = core.run_sa(f, ev.P, seed=seed, **{**core.SA_DEFAULT, **params})
    else:
        mask, h = core.run_hybrid(f, ev.P, seed=seed)
    el = time.time() - t0
    n_eval = len(ev._cv)
    r = core.evaluate(ev, mask)["metrics"]
    return {"Fitness": f(mask), "Jumlah variabel": int(mask.sum()), "CV-AUC": r["CV-AUC"],
            "AUC uji": r["AUC (uji)"], "Accuracy": r["Accuracy"], "Iterasi": len(h),
            "Evaluasi unik": n_eval, "Waktu (s)": el}, [x["best"] for x in h]


def page_param():
    hero("Analisis parameter", "Hasil uji stabilitas dan analisis sensitivitas dari notebook, serta enam percobaan "
         "yang bisa dijalankan ulang secara langsung.", "Langkah 5", "tune")
    nb = notebook_results()
    t_nb, t_lab = st.tabs(["Hasil notebook", "Percobaan langsung"])

    with t_nb:
        with card("Uji stabilitas (10 seed: 100 sampai 109)", "Rata-rata ± simpangan baku per metode.", "repeat", BLUE):
            rows = {m: {k: f"{v[0]:.4f} ± {v[1]:.4f}" if k != "N_Features" else f"{v[0]:.1f} ± {v[1]:.2f}"
                        for k, v in d.items()} for m, d in nb["stability_mean_std"].items()}
            st.dataframe(pd.DataFrame(rows).T.rename(columns={"N_Features": "Jumlah variabel"}), width="stretch")
            fr = nb["friedman"]
            st.caption(f"Uji Friedman: AUC χ² = {fr['AUC'][0]:.3f} (p = {fr['AUC'][1]:.4f}); jumlah variabel "
                       f"χ² = {fr['N_Features'][0]:.3f} (p = {fr['N_Features'][1]:.4f}). Tidak ada metode yang "
                       "lebih baik secara bermakna.")
            c1, c2 = st.columns(2)
            with c1:
                fig = go.Figure()
                for m, d in nb["stability_runs"].items():
                    fig.add_box(y=d["AUC"], name=m, boxpoints="all", jitter=.3)
                fig.update_yaxes(title_text="AUC data uji")
                show(style_fig(fig, 320, legend=False, title="Sebaran AUC data uji"), key="stab_auc")
            with c2:
                fq = pd.DataFrame(nb["frequency"], index=["LR+GA", "LR+SA", "LR+GA+SA"]).T
                fig = go.Figure(go.Heatmap(z=fq.values, x=fq.columns, y=[short(i, 22) for i in fq.index],
                                           zmin=0, zmax=100, colorscale="Blues", text=fq.values,
                                           texttemplate="%{text}%"))
                show(style_fig(fig, 320, legend=False, title="Variabel paling sering terpilih (% run)"), key="stab_freq")
        st.write("")
        with card("Analisis sensitivitas (rata-rata 3 seed: 42, 43, 44)",
                  "Satu parameter diubah, parameter lain tetap pada nilai baku.", "tune", VIOLET):
            sens = pd.DataFrame(nb["sensitivity_summary"], columns=nb["sensitivity_columns"])
            exp = st.segmented_control("Percobaan", list(nb["sensitivity_curves"]), default="GA-1 Mutasi",
                                       key="nb_exp") or "GA-1 Mutasi"
            curves = {f"{sens.loc[sens['Eksperimen'] == exp, 'Parameter'].iloc[0]} = {float(k):g}": v
                      for k, v in nb["sensitivity_curves"][exp].items()}
            show(curves_fig(curves, "Generasi" if exp.startswith("GA") else "Tahap suhu"), key="nb_curves")
            st.dataframe(sens[sens["Eksperimen"] == exp].drop(columns="Eksperimen").set_index("Nilai")
                         .style.format(precision=4).format("{:.1f}", subset=["Jumlah variabel", "Iterasi",
                                                                             "Evaluasi unik", "Waktu (s)"]),
                         width="stretch")

    with t_lab:
        with card("Percobaan siap pakai", "Fitness F1 (λ = 0,1). Seed 42, 43, dan 44 seperti analisis sensitivitas "
                  "di notebook.", "science", TEAL):
            c1, c2 = st.columns([2, 1])
            exp = c1.selectbox("Percobaan", list(EXPERIMENTS))
            n_seed = c2.segmented_control("Jumlah seed", [1, 2, 3], default=1, key="lab_nseed") or 1
            algo, param, values = EXPERIMENTS[exp]
            n_job = (3 if algo == "ALL" else len(values)) * n_seed
            st.caption(f"{n_job} run; setiap run butuh sekitar 5 sampai 90 detik tergantung parameternya.")
            go_exp = st.button("Jalankan percobaan", type="primary", icon=":material/play_arrow:")
        if go_exp:
            seeds = [42, 43, 44][:n_seed]
            if algo == "ALL":
                settings = [("LR+GA", "GA", {}), ("LR+SA", "SA", {}), ("LR+GA+SA", "HY", {})]
            else:
                settings = []
                for v in values:
                    lab = f"{param} = 1/p" if v is None else f"{param} = {v:g}"
                    settings.append((lab, algo, {param: v}))
            prog = st.progress(0.0, text="Memulai…")
            rows, curves, done = [], {}, 0
            for lab, a, prm in settings:
                res, hs = [], []
                for sd in seeds:
                    r, h = run_one(ss.data, ss.target, a, prm, sd, core.LAMBDA_DEFAULT)
                    res.append(r); hs.append(h)
                    done += 1
                    prog.progress(done / n_job, text=f"{lab}, seed {sd} selesai ({done}/{n_job})")
                rows.append({"Pengaturan": lab, **pd.DataFrame(res).mean().to_dict()})
                curves[lab] = mean_curve(hs)
            if algo == "ALL":
                ev = get_evaluator()
                full = core.evaluate(ev, np.ones(ev.P, dtype=int))["metrics"]
                pen = core.LAMBDA_DEFAULT
                rows.insert(0, {"Pengaturan": "LR tanpa seleksi", "Fitness": full["CV-AUC"] - pen,
                                "Jumlah variabel": ev.P, "CV-AUC": full["CV-AUC"], "AUC uji": full["AUC (uji)"],
                                "Accuracy": full["Accuracy"], "Iterasi": 0, "Evaluasi unik": 1, "Waktu (s)": 0.0})
            ss.lab_result = {"exp": exp, "seeds": seeds, "rows": rows, "curves": curves, "algo": algo}
        lr = ss.get("lab_result")
        if lr:
            st.write("")
            with card(f"{lr['exp']} · rata-rata {len(lr['seeds'])} seed", None, "insights", BLUE):
                show(curves_fig(lr["curves"], "Iterasi" if lr["algo"] == "ALL" else
                                ("Generasi" if lr["algo"] == "GA" else "Tahap suhu")), key="lab_curves")
                tab = pd.DataFrame(lr["rows"]).set_index("Pengaturan")
                st.dataframe(tab.style.format(precision=4).format(
                    "{:.1f}", subset=["Jumlah variabel", "Iterasi", "Evaluasi unik", "Waktu (s)"]), width="stretch")
                best, worst = tab["Fitness"].idxmax(), tab["Fitness"].idxmin()
                st.caption(f"Fitness rata-rata tertinggi pada {best} ({tab.loc[best, 'Fitness']:.4f}) dan terendah "
                           f"pada {worst} ({tab.loc[worst, 'Fitness']:.4f}). Dengan seed yang sama, angkanya sama "
                           "dengan notebook.")


# =====================================================================
# NAVIGASI
# =====================================================================
PAGES = {
    "home": st.Page(page_home, title="Beranda", icon=":material/home:", default=True),
    "data": st.Page(page_data, title="Data dan preprocessing", icon=":material/cleaning_services:", url_path="data"),
    "eda": st.Page(page_eda, title="Eksplorasi data", icon=":material/insights:", url_path="eksplorasi"),
    "select": st.Page(page_select, title="Seleksi variabel", icon=":material/genetics:", url_path="seleksi"),
    "compare": st.Page(page_compare, title="Perbandingan model", icon=":material/compare_arrows:",
                       url_path="perbandingan"),
    "param": st.Page(page_param, title="Analisis parameter", icon=":material/tune:", url_path="parameter"),
    "predict": st.Page(page_predict, title="Kalkulator risiko", icon=":material/stethoscope:", url_path="kalkulator"),
}
nav = st.navigation({
    "Data": [PAGES["home"], PAGES["data"], PAGES["eda"]],
    "Pemodelan": [PAGES["select"], PAGES["compare"], PAGES["param"]],
    "Klinik": [PAGES["predict"]],
})
st.logo(str(HERE / "assets" / "logo.svg"), icon_image=str(HERE / "assets" / "icon.svg"), size="large")

with st.sidebar:
    d0 = ss.data
    n_pos = int(d0[ss.target].sum())
    st.markdown(
        f'<div class="kpi" style="min-height:auto;padding:.8rem;margin-top:.5rem">'
        f'<div class="ic" style="width:40px;height:40px;background:{tint(BLUE)};color:{BLUE}">{icon("database")}</div>'
        f'<div><div class="lbl">Data aktif</div><div style="font-weight:700;color:{NAVY};font-size:.9rem">'
        f'{ss.raw_name}</div><div class="sub">{len(d0)} pasien · {d0.shape[1] - 1} prediktor · '
        f'{n_pos / len(d0):.0%} {class_labels()[1].lower()}</div><div class="sub">{len(model_runs())} hasil seleksi '
        f'tersimpan</div></div></div>', unsafe_allow_html=True)

    _STEPS = [
        ("data", "Data", "Cek data dan bagi latih/uji"),
        ("eda", "Eksplorasi", "Sebaran dan korelasi"),
        ("select", "Seleksi", "Jalankan GA, SA, GA-SA"),
        ("compare", "Perbandingan", "Pilih model terbaik"),
        ("param", "Parameter", "Stabilitas dan sensitivitas"),
        ("predict", "Kalkulator", "Prediksi pasien baru"),
    ]
    _cur = next((k for k, pg in PAGES.items() if pg.url_path == nav.url_path), "home")
    _ci = next((i for i, (k, *_) in enumerate(_STEPS) if k == _cur), -1)
    _rows = []
    for i, (k, nm, ds) in enumerate(_STEPS):
        cls = "now" if i == _ci else ("done" if i < _ci else "")
        _rows.append(f'<div class="st {cls}"><div class="no">{i + 1}</div>'
                     f'<div><div class="nm">{nm}</div>'
                     + (f'<div class="ds">{ds}</div>' if i == _ci or _ci < 0 else '') + '</div></div>')
    _ttl = "Langkah analisis" if _ci >= 0 else "Langkah analisis · mulai dari 1"
    st.markdown(f'<div class="steps"><div class="ttl">{_ttl}</div>{"".join(_rows)}</div>',
                unsafe_allow_html=True)

nav.run()
