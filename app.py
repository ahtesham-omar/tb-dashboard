"""
TB NEURAL LENS — Global Tuberculosis Intelligence Dashboard
WHO TB Notifications Dataset (1980-2024)
Course: Exploratory Data Analysis | Instructor: Ali Hassan Sherazi | Due: 05-June-2026
"""

import streamlit as st
import pandas as pd
import numpy as np
from filters import load_data, apply_filters, REGION_MAP
import charts

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TB Neural Lens",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── MASTER CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html,body,[class*="css"],* { font-family:'Space Grotesk',sans-serif !important; }
.stApp,[data-testid="stAppViewContainer"],[data-testid="stHeader"] {
    background:#050D1A !important; color:#E2F4FF !important;
}

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background:#070F1E !important;
    border-right:1px solid #0A2040 !important;
    min-width:280px !important;
}
[data-testid="stSidebar"] > div:first-child { padding-top:0 !important; }

/* logo area */
.logo-box {
    display:flex; align-items:center; gap:12px;
    padding:20px 16px 14px 16px;
    border-bottom:1px solid #0A2040;
    margin-bottom:12px;
}
.logo-icon {
    width:44px; height:44px; border-radius:10px;
    background:linear-gradient(135deg,#00F5FF,#006BFF);
    display:flex; align-items:center; justify-content:center;
    font-size:20px; flex-shrink:0;
    box-shadow:0 0 16px rgba(0,245,255,0.4);
}
.logo-title { font-size:1.05rem; font-weight:700; color:#E2F4FF; line-height:1.2; }
.logo-sub   { font-size:0.7rem;  color:#3A7A9C; }

/* nav items */
.nav-item {
    display:flex; align-items:center; gap:10px;
    padding:9px 16px; cursor:pointer;
    border-radius:8px; margin:2px 8px;
    font-size:0.83rem; font-weight:500; color:#4A8FAA;
    transition:all 0.2s;
}
.nav-item:hover { background:#0A1E35; color:#00F5FF; }
.nav-item.active {
    background:linear-gradient(90deg,#051A30,#071E38);
    color:#00F5FF !important;
    border-left:2px solid #00F5FF;
}
.nav-dot { width:8px; height:8px; border-radius:50%; background:#1A3A5A; flex-shrink:0; }
.nav-dot.active { background:#00F5FF; box-shadow:0 0 8px #00F5FF; }

/* CONTROL MATRIX label */
.ctrl-label {
    font-family:'JetBrains Mono',monospace !important;
    font-size:0.65rem; font-weight:600; color:#00F5FF;
    letter-spacing:0.15em; text-transform:uppercase;
    padding:16px 16px 6px 16px;
}

/* Sidebar widgets */
[data-testid="stSidebar"] label {
    color:#3A7A9C !important; font-size:0.75rem !important;
    text-transform:uppercase; letter-spacing:0.07em;
}
[data-testid="stSidebar"] .stSlider > div > div > div {
    background:#00F5FF !important;
}
[data-testid="stSidebar"] .stMultiSelect [data-baseweb="tag"] {
    background:#00F5FF22 !important; border:1px solid #00F5FF55 !important;
    color:#00F5FF !important;
}

/* ── HERO BANNER ── */
.hero-banner {
    background:linear-gradient(135deg,#071428 0%,#0A1E38 50%,#071428 100%);
    border:1px solid #0D3050; border-radius:16px;
    padding:36px 40px; margin-bottom:24px;
    position:relative; overflow:hidden;
}
.hero-banner::before {
    content:''; position:absolute; top:-50%; right:-10%;
    width:400px; height:400px; border-radius:50%;
    background:radial-gradient(circle,rgba(0,245,255,0.06) 0%,transparent 70%);
    pointer-events:none;
}
.hero-tag {
    display:inline-block; font-family:'JetBrains Mono',monospace !important;
    font-size:0.65rem; font-weight:600; letter-spacing:0.15em;
    color:#00F5FF; border:1px solid #00F5FF44;
    border-radius:20px; padding:4px 14px; margin-bottom:14px;
    background:#00F5FF0A;
}
.hero-title {
    font-size:2.6rem; font-weight:700; line-height:1.1;
    color:#E2F4FF; margin:0 0 12px 0;
}
.hero-title span { color:#00F5FF; }
.hero-desc { color:#4A8FAA; font-size:0.92rem; max-width:700px; line-height:1.6; }

/* ── KPI CARDS ── */
.kpi-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:20px 0; }
.kpi-card {
    background:linear-gradient(145deg,#081525,#0A1E35);
    border:1px solid #0D3050; border-radius:12px;
    padding:20px 18px; position:relative; overflow:hidden;
}
.kpi-card::after {
    content:''; position:absolute; top:0; left:0; right:0; height:2px;
    background:linear-gradient(90deg,#00F5FF,transparent);
}
.kpi-icon  { font-size:1.3rem; margin-bottom:8px; }
.kpi-badge { font-size:0.62rem; color:#00F5FF; text-transform:uppercase;
             letter-spacing:0.1em; margin-bottom:4px; }
.kpi-val   { font-family:'JetBrains Mono',monospace !important;
             font-size:2rem; font-weight:700; color:#00F5FF;
             line-height:1; text-shadow:0 0 20px rgba(0,245,255,0.4); }
.kpi-lbl   { font-size:0.72rem; color:#3A7A9C; text-transform:uppercase;
             letter-spacing:0.09em; margin-top:6px; }
.kpi-card.pink  .kpi-val { color:#FF2D78; text-shadow:0 0 20px rgba(255,45,120,0.4); }
.kpi-card.pink::after  { background:linear-gradient(90deg,#FF2D78,transparent); }
.kpi-card.green .kpi-val { color:#00FF88; text-shadow:0 0 20px rgba(0,255,136,0.4); }
.kpi-card.green::after { background:linear-gradient(90deg,#00FF88,transparent); }
.kpi-card.purple .kpi-val { color:#B44FFF; text-shadow:0 0 20px rgba(180,79,255,0.4); }
.kpi-card.purple::after{ background:linear-gradient(90deg,#B44FFF,transparent); }

/* ── SECTION HEADER ── */
.sec-hdr {
    display:flex; align-items:center; gap:12px;
    font-family:'JetBrains Mono',monospace !important;
    font-size:0.68rem; font-weight:600; color:#00F5FF;
    text-transform:uppercase; letter-spacing:0.14em;
    padding:6px 0 6px 14px; border-left:3px solid #00F5FF;
    margin:28px 0 14px 0;
    text-shadow:0 0 12px rgba(0,245,255,0.5);
}

/* ── CHART CARD ── */
.chart-card {
    background:#081525; border:1px solid #0D3050;
    border-radius:12px; padding:6px;
    box-shadow:0 4px 24px rgba(0,0,0,0.5);
    margin-bottom:4px;
}

/* ── DATA TABLE ── */
.result-badge {
    display:inline-block; background:#00F5FF11;
    border:1px solid #00F5FF44; color:#00F5FF;
    font-size:0.75rem; font-weight:600; border-radius:20px;
    padding:4px 14px; margin-bottom:10px;
    font-family:'JetBrains Mono',monospace !important;
}

/* ── INSIGHT CARDS ── */
.insight-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin:16px 0; }
.insight-card {
    background:#081525; border:1px solid #0D3050;
    border-radius:12px; padding:18px;
}
.insight-num  { font-family:'JetBrains Mono',monospace !important;
                font-size:1.6rem; font-weight:700; color:#00F5FF; }
.insight-text { font-size:0.8rem; color:#4A8FAA; margin-top:4px; line-height:1.5; }

/* ── DIVIDER ── */
.hdiv { border:none; border-top:1px solid #0A2040; margin:22px 0; }

/* Expander */
[data-testid="stExpander"] {
    background:#081525 !important; border:1px solid #0D3050 !important;
    border-radius:12px !important;
}
</style>
""", unsafe_allow_html=True)


# ── Load Data ─────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="🔬 Loading TB Intelligence Database…")
def get_data():
    return load_data()

df_all = get_data()
all_regions  = sorted(df_all["g_whoregion"].unique())
all_rlabels  = [REGION_MAP.get(r,r) for r in all_regions]
yr_min = int(df_all["year"].min())
yr_max = int(df_all["year"].max())
max_cases = int(df_all["c_newinc"].max(skipna=True))


# ── PAGE STATE ────────────────────────────────────────────────────────────────
PAGES = [
    ("01", "Executive Overview"),
    ("02", "Global TB Analytics"),
    ("03", "Temporal Trends"),
    ("04", "Country Intelligence"),
    ("05", "Disease Type Analysis"),
    ("06", "Drug-Resistant TB"),
    ("07", "TB-HIV Co-infection"),
    ("08", "Demographics"),
    ("09", "Statistical Deep Dive"),
    ("10", "Search & Records"),
]

if "page" not in st.session_state:
    st.session_state.page = "01"


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    # Logo
    st.markdown("""
    <div class="logo-box">
        <div class="logo-icon">🫁</div>
        <div>
            <div class="logo-title">TB NEURAL LENS</div>
            <div class="logo-sub">Global TB Intelligence</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Navigation
    for code, name in PAGES:
        is_active = st.session_state.page == code
        cls = "nav-item active" if is_active else "nav-item"
        dot = "nav-dot active" if is_active else "nav-dot"
        if st.button(f"{code}  {name}", key=f"nav_{code}",
                     use_container_width=True,
                     type="primary" if is_active else "secondary"):
            st.session_state.page = code
            st.rerun()

    st.markdown('<hr class="hdiv">', unsafe_allow_html=True)

    # CONTROL MATRIX
    st.markdown('<div class="ctrl-label">Control Matrix</div>', unsafe_allow_html=True)

    year_range = st.slider("Year Range", yr_min, yr_max, (2000, yr_max), step=1)

    sel_rlabels = st.multiselect("Regions", options=all_rlabels, default=all_rlabels)
    sel_regions = [r for r,lbl in zip(all_regions,all_rlabels) if lbl in sel_rlabels]

    avail_countries = sorted(df_all[df_all["g_whoregion"].isin(sel_regions)]["country"].unique())
    sel_countries = st.multiselect("Countries", options=avail_countries, default=[],
                                    placeholder="All countries…")

    search_text = st.text_input("Search Country / Record", placeholder="e.g. Pakistan…")

    newinc_range = st.slider("New Cases Range", 0, max_cases, (0, max_cases),
                              step=max(1, max_cases//500), format="%d")

    if st.button("⟳  Reset All Filters", use_container_width=True):
        st.rerun()

    st.markdown('<hr class="hdiv">', unsafe_allow_html=True)
    st.markdown("""
    <div style='padding:14px 16px;background:#00F5FF0A;border:1px solid #00F5FF22;
                border-radius:10px;margin:0 4px;'>
        <div style='display:flex;align-items:center;gap:8px;'>
            <div style='width:8px;height:8px;border-radius:50%;background:#00FF88;
                        box-shadow:0 0 8px #00FF88;'></div>
            <span style='font-size:0.72rem;color:#3A7A9C;font-family:JetBrains Mono,monospace;'>
                Streamlit Cloud Safe
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── Apply Filters ─────────────────────────────────────────────────────────────
df = apply_filters(df_all,
                   year_range=year_range,
                   regions=sel_regions,
                   countries=sel_countries,
                   search_text=search_text,
                   newinc_range=newinc_range)

# ── Helper: fmt numbers ───────────────────────────────────────────────────────
def fmt(n):
    if pd.isna(n): return "N/A"
    n = float(n)
    if n>=1e9: return f"{n/1e9:.2f}B"
    if n>=1e6: return f"{n/1e6:.2f}M"
    if n>=1e3: return f"{n/1e3:.1f}K"
    return f"{int(n):,}"

page = st.session_state.page


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 01 — EXECUTIVE OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "01":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-tag">EXECUTIVE OVERVIEW</div>
        <div class="hero-title">Global <span>TB Intelligence</span><br>Command Center</div>
        <div class="hero-desc">
            Comprehensive tuberculosis surveillance analytics covering 217 countries,
            44 years of WHO data, and 216 epidemiological features — all in one dashboard.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # KPI Row 1
    total_cases  = df["c_newinc"].sum(skipna=True)
    countries_n  = df["country"].nunique()
    dr_tb        = df["conf_rrmdr"].sum(skipna=True)
    hiv_co       = df["newrel_hivpos"].sum(skipna=True)
    avg_cases    = df["c_newinc"].mean(skipna=True)
    xdr          = df["all_conf_xdr"].sum(skipna=True)
    art          = df["newrel_art"].sum(skipna=True)
    records      = len(df)

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-icon">🌍</div>
            <div class="kpi-badge">Total New Cases</div>
            <div class="kpi-val">{fmt(total_cases)}</div>
            <div class="kpi-lbl">c_newinc cumulative</div>
        </div>
        <div class="kpi-card pink">
            <div class="kpi-icon">🦠</div>
            <div class="kpi-badge">Drug-Resistant TB</div>
            <div class="kpi-val">{fmt(dr_tb)}</div>
            <div class="kpi-lbl">conf_rrmdr sum</div>
        </div>
        <div class="kpi-card green">
            <div class="kpi-icon">🧬</div>
            <div class="kpi-badge">TB-HIV Co-infections</div>
            <div class="kpi-val">{fmt(hiv_co)}</div>
            <div class="kpi-lbl">newrel_hivpos sum</div>
        </div>
        <div class="kpi-card purple">
            <div class="kpi-icon">💊</div>
            <div class="kpi-badge">Patients on ART</div>
            <div class="kpi-val">{fmt(art)}</div>
            <div class="kpi-lbl">newrel_art sum</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-badge">Countries Reporting</div>
            <div class="kpi-val">{fmt(countries_n)}</div>
            <div class="kpi-lbl">unique countries</div>
        </div>
        <div class="kpi-card pink">
            <div class="kpi-badge">XDR-TB Cases</div>
            <div class="kpi-val">{fmt(xdr)}</div>
            <div class="kpi-lbl">all_conf_xdr</div>
        </div>
        <div class="kpi-card green">
            <div class="kpi-badge">Avg Cases / Record</div>
            <div class="kpi-val">{fmt(avg_cases)}</div>
            <div class="kpi-lbl">mean c_newinc</div>
        </div>
        <div class="kpi-card purple">
            <div class="kpi-badge">Total Records</div>
            <div class="kpi-val">{fmt(records)}</div>
            <div class="kpi-lbl">filtered dataset rows</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<hr class="hdiv">', unsafe_allow_html=True)

    # Overview charts side by side
    st.markdown('<div class="sec-hdr">📊 Overview Snapshot</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.pyplot(charts.pie_chart(df), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.caption("Pie Chart — TB case share by WHO Region")
    with c2:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.pyplot(charts.count_plot(df), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.caption("Count Plot — Reporting records per WHO Region")

    # Key Insights
    st.markdown('<div class="sec-hdr">💡 Key Insights</div>', unsafe_allow_html=True)
    top_country = df.groupby("country")["c_newinc"].sum().idxmax() if df["c_newinc"].notna().any() else "N/A"
    top_region  = df.groupby("region_label")["c_newinc"].sum().idxmax() if df["c_newinc"].notna().any() else "N/A"
    peak_year   = df.groupby("year")["c_newinc"].sum().idxmax() if df["c_newinc"].notna().any() else "N/A"
    st.markdown(f"""
    <div class="insight-grid">
        <div class="insight-card">
            <div class="insight-num">#{top_country}</div>
            <div class="insight-text">Highest TB burden country in selected filters</div>
        </div>
        <div class="insight-card">
            <div class="insight-num">{top_region}</div>
            <div class="insight-text">WHO Region with most cumulative TB cases</div>
        </div>
        <div class="insight-card">
            <div class="insight-num">{peak_year}</div>
            <div class="insight-text">Peak year of global TB notifications</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 02 — GLOBAL TB ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "02":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-tag">GLOBAL TB ANALYTICS</div>
        <div class="hero-title">Worldwide <span>Tuberculosis</span><br>Distribution Analysis</div>
        <div class="hero-desc">Explore how TB is distributed across WHO regions and countries with interactive pie, bar, and bubble charts.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sec-hdr">🥧 Regional Distribution</div>', unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    with c1:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.pyplot(charts.pie_chart(df), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.caption("Pie Chart — Proportional share of TB cases by WHO Region")
    with c2:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.pyplot(charts.count_plot(df), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.caption("Count Plot — Number of reporting records per region")

    st.markdown('<div class="sec-hdr">🌍 Country Rankings</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(charts.bar_chart(df), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Bar Chart — Top 15 countries by cumulative TB notifications")

    st.markdown('<div class="sec-hdr">🫧 Bubble Intelligence — Cases vs DR-TB vs HIV</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(charts.bubble_chart(df), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Bubble Chart — Total new cases vs Drug-Resistant TB (bubble size = burden, color = HIV+)")

    # Regional summary table
    st.markdown('<div class="sec-hdr">📋 Regional Summary Table</div>', unsafe_allow_html=True)
    reg_summ = df.groupby("region_label").agg(
        Countries=("country","nunique"),
        Records=("year","count"),
        Total_Cases=("c_newinc","sum"),
        Avg_Cases=("c_newinc","mean"),
        DR_TB=("conf_rrmdr","sum"),
        HIV_Pos=("newrel_hivpos","sum"),
    ).reset_index().rename(columns={"region_label":"Region"})
    for col in ["Total_Cases","Avg_Cases","DR_TB","HIV_Pos"]:
        reg_summ[col] = reg_summ[col].apply(fmt)
    st.dataframe(reg_summ, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 03 — TEMPORAL TRENDS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "03":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-tag">TEMPORAL TRENDS</div>
        <div class="hero-title"><span>Time-Series</span><br>TB Surveillance Analytics</div>
        <div class="hero-desc">Track how global and regional TB notifications have evolved from 1980 to 2024 across all WHO regions.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sec-hdr">📈 Global Notification Trend</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(charts.line_chart(df), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Line Chart — Global TB notifications trend (1980–2024)")

    st.markdown('<div class="sec-hdr">📊 Stacked Regional Burden Over Time</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(charts.area_chart(df), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Area Chart — Cumulative stacked TB burden by WHO region")

    st.markdown('<div class="sec-hdr">🗺️ Per-Region Trend Lines</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(charts.line_by_region(df), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Multi-Line Chart — Individual WHO region trends over time")

    # Year-by-year table
    st.markdown('<div class="sec-hdr">📋 Year-by-Year Summary</div>', unsafe_allow_html=True)
    yr_summ = df.groupby("year").agg(
        Total_Cases=("c_newinc","sum"),
        Countries=("country","nunique"),
        DR_TB=("conf_rrmdr","sum"),
        HIV_Pos=("newrel_hivpos","sum"),
    ).reset_index().sort_values("year",ascending=False)
    for col in ["Total_Cases","DR_TB","HIV_Pos"]:
        yr_summ[col] = yr_summ[col].apply(fmt)
    st.dataframe(yr_summ.head(30), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 04 — COUNTRY INTELLIGENCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "04":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-tag">COUNTRY INTELLIGENCE</div>
        <div class="hero-title">Country-Level <span>TB</span><br>Deep Analysis</div>
        <div class="hero-desc">Select specific countries from the sidebar to compare their TB burden, drug resistance, and HIV co-infection rates.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sec-hdr">🏆 Top Countries by Burden</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(charts.bar_chart(df), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="sec-hdr">🫧 Country Bubble Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(charts.bubble_chart(df), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Bubble — New cases vs DR-TB per country (size = burden, color = HIV+)")

    # Full country table
    st.markdown('<div class="sec-hdr">📋 Country Summary Table</div>', unsafe_allow_html=True)
    ctry = df.groupby(["country","region_label"]).agg(
        Years=("year","nunique"),
        Total_Cases=("c_newinc","sum"),
        Max_Year_Cases=("c_newinc","max"),
        Avg_Cases=("c_newinc","mean"),
        DR_TB=("conf_rrmdr","sum"),
        MDR_TB=("conf_mdr","sum"),
        HIV_Pos=("newrel_hivpos","sum"),
        On_ART=("newrel_art","sum"),
    ).reset_index().rename(columns={"country":"Country","region_label":"Region"})
    ctry = ctry.sort_values("Total_Cases",ascending=False)
    for col in ["Total_Cases","Max_Year_Cases","Avg_Cases","DR_TB","MDR_TB","HIV_Pos","On_ART"]:
        ctry[col] = ctry[col].apply(fmt)
    st.dataframe(ctry, use_container_width=True, hide_index=True, height=450)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 05 — DISEASE TYPE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "05":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-tag">DISEASE TYPE ANALYSIS</div>
        <div class="hero-title">TB Case <span>Classification</span><br>& Type Breakdown</div>
        <div class="hero-desc">Analyze smear-positive, smear-negative, extra-pulmonary, lab-confirmed, and clinically diagnosed TB cases.</div>
    </div>
    """, unsafe_allow_html=True)

    # KPI row for disease types
    sp = df["new_sp"].sum(skipna=True)
    sn = df["new_sn"].sum(skipna=True)
    ep = df["new_ep"].sum(skipna=True)
    lc = df["new_labconf"].sum(skipna=True) if "new_labconf" in df.columns else 0
    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-badge">Smear-Positive</div>
            <div class="kpi-val">{fmt(sp)}</div><div class="kpi-lbl">new_sp</div></div>
        <div class="kpi-card pink"><div class="kpi-badge">Smear-Negative</div>
            <div class="kpi-val">{fmt(sn)}</div><div class="kpi-lbl">new_sn</div></div>
        <div class="kpi-card green"><div class="kpi-badge">Extra-Pulmonary</div>
            <div class="kpi-val">{fmt(ep)}</div><div class="kpi-lbl">new_ep</div></div>
        <div class="kpi-card purple"><div class="kpi-badge">Lab-Confirmed</div>
            <div class="kpi-val">{fmt(lc)}</div><div class="kpi-lbl">new_labconf</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sec-hdr">🔬 Smear-Positive vs Smear-Negative</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(charts.scatter_plot(df), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Scatter Plot — Relationship between smear+ and smear- cases by region")

    st.markdown('<div class="sec-hdr">📊 Case Distribution (Histogram)</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(charts.histogram(df), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Histogram — Frequency distribution of new case counts (log scale)")

    # Type breakdown table
    st.markdown('<div class="sec-hdr">📋 Disease Type by Region</div>', unsafe_allow_html=True)
    type_df = df.groupby("region_label")[["new_sp","new_sn","new_ep","new_labconf","new_clindx"]].sum().reset_index()
    type_df.columns = ["Region","Smear+","Smear-","Extra-Pulm","Lab-Confirmed","Clin-Diagnosed"]
    for col in type_df.columns[1:]:
        type_df[col] = type_df[col].apply(fmt)
    st.dataframe(type_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 06 — DRUG-RESISTANT TB
# ══════════════════════════════════════════════════════════════════════════════
elif page == "06":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-tag">DRUG-RESISTANT TB</div>
        <div class="hero-title">RR / MDR / XDR <span>Tuberculosis</span><br>Resistance Intelligence</div>
        <div class="hero-desc">Monitor drug-resistant TB trends including Rifampicin-resistant, Multi-drug-resistant, and Extensively drug-resistant TB cases.</div>
    </div>
    """, unsafe_allow_html=True)

    rr  = df["conf_rrmdr"].sum(skipna=True)
    mdr = df["conf_mdr"].sum(skipna=True)
    xdr = df["all_conf_xdr"].sum(skipna=True)
    rr_pct = (rr/df["c_newinc"].sum(skipna=True)*100) if df["c_newinc"].sum(skipna=True)>0 else 0

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-badge">RR-TB Cases</div>
            <div class="kpi-val">{fmt(rr)}</div><div class="kpi-lbl">conf_rrmdr</div></div>
        <div class="kpi-card pink"><div class="kpi-badge">MDR-TB Cases</div>
            <div class="kpi-val">{fmt(mdr)}</div><div class="kpi-lbl">conf_mdr</div></div>
        <div class="kpi-card green"><div class="kpi-badge">XDR-TB Cases</div>
            <div class="kpi-val">{fmt(xdr)}</div><div class="kpi-lbl">all_conf_xdr</div></div>
        <div class="kpi-card purple"><div class="kpi-badge">DR-TB % of Total</div>
            <div class="kpi-val">{rr_pct:.2f}%</div><div class="kpi-lbl">RR / all new cases</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sec-hdr">📈 Drug-Resistant TB Trend Over Time</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(charts.drtb_trend(df), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Line Chart — RR-TB, MDR-TB, XDR-TB trends over time")

    st.markdown('<div class="sec-hdr">📋 DR-TB by Country (Top 20)</div>', unsafe_allow_html=True)
    dr_ctry = df.groupby("country")[["conf_rrmdr","conf_mdr","all_conf_xdr"]].sum()
    dr_ctry = dr_ctry.dropna(how="all").nlargest(20,"conf_rrmdr").reset_index()
    dr_ctry.columns = ["Country","RR-TB","MDR-TB","XDR-TB"]
    for col in ["RR-TB","MDR-TB","XDR-TB"]:
        dr_ctry[col] = dr_ctry[col].apply(fmt)
    st.dataframe(dr_ctry, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 07 — TB-HIV CO-INFECTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "07":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-tag">TB-HIV CO-INFECTION</div>
        <div class="hero-title">HIV <span>Co-infection</span><br>& ART Coverage Analysis</div>
        <div class="hero-desc">Understand the intersection of TB and HIV — HIV-positive TB patients, testing rates, and ART treatment coverage.</div>
    </div>
    """, unsafe_allow_html=True)

    hiv   = df["newrel_hivpos"].sum(skipna=True)
    test  = df["newrel_hivtest"].sum(skipna=True)
    art   = df["newrel_art"].sum(skipna=True)
    art_c = (art/hiv*100) if hiv>0 else 0
    test_r= (test/df["c_newinc"].sum(skipna=True)*100) if df["c_newinc"].sum(skipna=True)>0 else 0

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-badge">HIV-Positive TB</div>
            <div class="kpi-val">{fmt(hiv)}</div><div class="kpi-lbl">newrel_hivpos</div></div>
        <div class="kpi-card pink"><div class="kpi-badge">HIV Tested</div>
            <div class="kpi-val">{fmt(test)}</div><div class="kpi-lbl">newrel_hivtest</div></div>
        <div class="kpi-card green"><div class="kpi-badge">On ART</div>
            <div class="kpi-val">{fmt(art)}</div><div class="kpi-lbl">newrel_art</div></div>
        <div class="kpi-card purple"><div class="kpi-badge">ART Coverage</div>
            <div class="kpi-val">{art_c:.1f}%</div><div class="kpi-lbl">of HIV+ on ART</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sec-hdr">📋 HIV Co-infection by Region</div>', unsafe_allow_html=True)
    hiv_reg = df.groupby("region_label")[["newrel_hivpos","newrel_hivtest","newrel_art"]].sum().reset_index()
    hiv_reg.columns = ["Region","HIV+","HIV Tested","On ART"]
    for col in ["HIV+","HIV Tested","On ART"]:
        hiv_reg[col] = hiv_reg[col].apply(fmt)
    st.dataframe(hiv_reg, use_container_width=True, hide_index=True)

    st.markdown('<div class="sec-hdr">📋 Top 20 Countries — HIV Co-infection</div>', unsafe_allow_html=True)
    hiv_ctry = df.groupby("country")[["newrel_hivpos","newrel_hivtest","newrel_art","c_newinc"]].sum()
    hiv_ctry = hiv_ctry.dropna(how="all").nlargest(20,"newrel_hivpos").reset_index()
    hiv_ctry.columns = ["Country","HIV+","HIV Tested","On ART","Total Cases"]
    for col in ["HIV+","HIV Tested","On ART","Total Cases"]:
        hiv_ctry[col] = hiv_ctry[col].apply(fmt)
    st.dataframe(hiv_ctry, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 08 — DEMOGRAPHICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "08":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-tag">DEMOGRAPHICS</div>
        <div class="hero-title">Age &amp; Sex <span>TB</span><br>Demographic Analysis</div>
        <div class="hero-desc">Explore TB case distribution across age groups and sex to identify high-risk demographics and inform targeted interventions.</div>
    </div>
    """, unsafe_allow_html=True)

    age_groups = ["014","1524","2534","3544","4554","5564","65"]
    labels     = ["0-14","15-24","25-34","35-44","45-54","55-64","65+"]
    mc = [f"newrel_m{g}" for g in age_groups if f"newrel_m{g}" in df.columns]
    fc = [f"newrel_f{g}" for g in age_groups if f"newrel_f{g}" in df.columns]

    if mc and fc:
        mv = df[mc].sum(skipna=True).values
        fv = df[fc].sum(skipna=True).values
        total_m = mv.sum(); total_f = fv.sum()
        pct_m = total_m/(total_m+total_f)*100 if (total_m+total_f)>0 else 0

        st.markdown(f"""
        <div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-badge">Total Male Cases</div>
                <div class="kpi-val">{fmt(total_m)}</div><div class="kpi-lbl">all age groups</div></div>
            <div class="kpi-card pink"><div class="kpi-badge">Total Female Cases</div>
                <div class="kpi-val">{fmt(total_f)}</div><div class="kpi-lbl">all age groups</div></div>
            <div class="kpi-card green"><div class="kpi-badge">Male Proportion</div>
                <div class="kpi-val">{pct_m:.1f}%</div><div class="kpi-lbl">of age-disaggregated</div></div>
            <div class="kpi-card purple"><div class="kpi-badge">Peak Age Group</div>
                <div class="kpi-val">{labels[int(np.argmax(mv+fv))]}</div><div class="kpi-lbl">highest burden</div></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="sec-hdr">👥 Age Group & Sex Breakdown</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(charts.age_sex_bar(df), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Grouped Bar Chart — TB cases by age group and sex (bonus chart)")

    # Age table
    if mc and fc:
        st.markdown('<div class="sec-hdr">📋 Age-Sex Data Table</div>', unsafe_allow_html=True)
        age_table = pd.DataFrame({
            "Age Group": labels[:len(mc)],
            "Male Cases": [fmt(v) for v in mv[:len(mc)]],
            "Female Cases": [fmt(v) for v in fv[:len(fc)]],
            "Total": [fmt(m+f) for m,f in zip(mv[:len(mc)],fv[:len(fc)])],
        })
        st.dataframe(age_table, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 09 — STATISTICAL DEEP DIVE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "09":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-tag">STATISTICAL DEEP DIVE</div>
        <div class="hero-title">Statistical <span>Distributions</span><br>&amp; Correlation Analysis</div>
        <div class="hero-desc">Advanced statistical charts — box plots, violin plots, heatmaps, and scatter plots for deep epidemiological insight.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sec-hdr">📦 Box Plot — Case Spread by Region</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(charts.box_plot(df), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Box Plot — Median, spread, and outliers of TB cases per WHO region")

    c1,c2 = st.columns(2)
    with c1:
        st.markdown('<div class="sec-hdr">🎻 Violin Plot</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.pyplot(charts.violin_plot(df), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.caption("Violin Plot — TB case probability density per region")
    with c2:
        st.markdown('<div class="sec-hdr">🔬 Scatter Plot</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.pyplot(charts.scatter_plot(df), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.caption("Scatter Plot — Smear+ vs Smear- relationships")

    st.markdown('<div class="sec-hdr">🌡️ Correlation Heatmap</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(charts.heatmap(df), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Heatmap — Pearson correlation matrix of key epidemiological features")

    # Stats table
    st.markdown('<div class="sec-hdr">📋 Descriptive Statistics</div>', unsafe_allow_html=True)
    stat_cols = ["c_newinc","new_sp","new_sn","new_ep","conf_rrmdr","newrel_hivpos","newrel_art"]
    stat_cols = [c for c in stat_cols if c in df.columns]
    stats = df[stat_cols].describe().round(1).reset_index()
    st.dataframe(stats, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 10 — SEARCH & RECORDS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "10":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-tag">SEARCH &amp; RECORDS</div>
        <div class="hero-title">Live <span>Data Search</span><br>&amp; Record Explorer</div>
        <div class="hero-desc">Type any country name in the sidebar search box to instantly filter and explore all matching records with full epidemiological detail.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f'<span class="result-badge">✦ {len(df):,} records match current filters</span>',
                unsafe_allow_html=True)

    # Search result display
    display_cols = ["country","region_label","year","c_newinc","new_sp","new_sn","new_ep",
                    "conf_rrmdr","conf_mdr","all_conf_xdr","newrel_hivpos","newrel_art","ret_rel",
                    "new_labconf","new_clindx"]
    display_cols = [c for c in display_cols if c in df.columns]
    rename_map = {
        "country":"Country","region_label":"WHO Region","year":"Year",
        "c_newinc":"New Cases","new_sp":"Smear+","new_sn":"Smear-",
        "new_ep":"Extra-Pulm","conf_rrmdr":"RR-TB","conf_mdr":"MDR-TB",
        "all_conf_xdr":"XDR-TB","newrel_hivpos":"HIV+","newrel_art":"On ART",
        "ret_rel":"Retreatment","new_labconf":"Lab-Confirmed","new_clindx":"Clin-Diagnosed",
    }
    shown = df[display_cols].rename(columns=rename_map)
    st.dataframe(shown, use_container_width=True, height=350, hide_index=True)

    # Per-country summary if countries selected
    if sel_countries:
        st.markdown('<div class="sec-hdr">📊 Selected Country Summary</div>', unsafe_allow_html=True)
        summ = df.groupby("country").agg(
            Region=("region_label","first"),
            Years=("year","nunique"),
            Total_Cases=("c_newinc","sum"),
            Peak_Cases=("c_newinc","max"),
            Avg_Cases=("c_newinc","mean"),
            RR_TB=("conf_rrmdr","sum"),
            MDR_TB=("conf_mdr","sum"),
            HIV_Pos=("newrel_hivpos","sum"),
            On_ART=("newrel_art","sum"),
        ).reset_index().rename(columns={"country":"Country"})
        for col in ["Total_Cases","Peak_Cases","Avg_Cases","RR_TB","MDR_TB","HIV_Pos","On_ART"]:
            summ[col] = summ[col].apply(fmt)
        st.dataframe(summ, use_container_width=True, hide_index=True)

    # Download button
    st.markdown('<div class="sec-hdr">⬇️ Export Filtered Data</div>', unsafe_allow_html=True)
    csv_data = df[display_cols].rename(columns=rename_map).to_csv(index=False)
    st.download_button(
        label="📥 Download Filtered Dataset as CSV",
        data=csv_data,
        file_name="TB_filtered_data.csv",
        mime="text/csv",
        use_container_width=True,
    )

    # Dataset info
    st.markdown('<div class="sec-hdr">ℹ️ Dataset Information</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="insight-grid">
        <div class="insight-card">
            <div class="insight-num">{df_all.shape[0]:,}</div>
            <div class="insight-text">Total rows in full dataset</div>
        </div>
        <div class="insight-card">
            <div class="insight-num">{df_all.shape[1]}</div>
            <div class="insight-text">Total feature columns (216 + derived)</div>
        </div>
        <div class="insight-card">
            <div class="insight-num">{yr_min}–{yr_max}</div>
            <div class="insight-text">Year coverage in dataset</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
