"""P30 - Sleep and lifestyle: what helps people sleep well?  Run: streamlit run app.py"""
from pathlib import Path

import groq as _groq
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import statsmodels.formula.api as smf
from scipy import stats

st.set_page_config(
    page_title="Sleep & Lifestyle · P30",
    page_icon="😴",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ═══════════════════════════════════════════════════════
   COLOUR TOKENS (GitHub-dark palette)
   bg-deep    #0d1117   deepest surface (sidebar, page bg)
   bg-card    #161b22   raised card, table headers
   bg-raised  #21262d   hover states, borders
   border     #30363d   input borders, dividers
   accent     #1f6feb   primary brand blue
   accent-lt  #58a6ff   links, hover text, light accent
   txt-hi     #e6edf3   headings, metric values
   txt-md     #c9d1d9   body text, table cells
   txt-lo     #8b949e   secondary body, widget text
   txt-dim    #6e7681   captions, labels
   txt-faint  #484f58   section markers, divider labels
   green      #3fb950   positive delta
   red        #f85149   negative / inverse delta
   ═══════════════════════════════════════════════════════ */

/* ── Font ─────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,400;0,500;0,600;0,700;0,800;1,400&display=swap');

/* ── Global reset ─────────────────────────────────────── */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main > div {
    font-family: 'Inter', -apple-system, 'Segoe UI', system-ui, sans-serif !important;
    font-size: 14.5px !important;
    line-height: 1.65 !important;
    color: #c9d1d9 !important;
    background-color: #0d1117 !important;
    -webkit-font-smoothing: antialiased !important;
}

/* ── Headings ─────────────────────────────────────────── */
h1 {
    font-size: 1.9rem !important; font-weight: 800 !important;
    color: #e6edf3 !important; letter-spacing: -0.025em !important;
    line-height: 1.2 !important; margin: 0 0 0.5rem !important;
}
h2 {
    font-size: 1.4rem !important; font-weight: 700 !important;
    color: #e6edf3 !important; letter-spacing: -0.015em !important;
    line-height: 1.25 !important; margin: 0 0 0.35rem !important;
}
h3 {
    font-size: 1.1rem !important; font-weight: 600 !important;
    color: #d0d7de !important; letter-spacing: -0.01em !important;
    margin: 0 0 0.25rem !important;
}
h4 {
    font-size: 0.8rem !important; font-weight: 600 !important;
    color: #8b949e !important; letter-spacing: 0.08em !important;
    text-transform: uppercase !important; margin: 0 0 0.2rem !important;
}
h5, h6 { color: #8b949e !important; font-weight: 600 !important; }

/* ── Body text ────────────────────────────────────────── */
p, li {
    font-size: 0.9rem !important;
    color: #8b949e !important;
    line-height: 1.72 !important;
}
[data-testid="stMarkdownContainer"] p {
    font-size: 0.9rem !important;
    color: #8b949e !important;
    line-height: 1.72 !important;
    margin-bottom: 0.4rem !important;
}
/* Strong text gets a clear lift over body */
strong, b {
    color: #c9d1d9 !important;
    font-weight: 600 !important;
}
em, i { color: #8b949e !important; }
a { color: #58a6ff !important; text-decoration: none !important; transition: color .15s; }
a:hover { color: #79c0ff !important; text-decoration: underline !important; }
code {
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace !important;
    font-size: 0.82rem !important;
    background: #21262d !important;
    color: #79c0ff !important;
    padding: 1px 5px !important;
    border-radius: 4px !important;
    border: 1px solid #30363d !important;
}

/* ── st.subheader ─────────────────────────────────────── */
[data-testid="stHeadingWithActionElements"] h2,
[data-testid="stHeadingWithActionElements"] h3 {
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    color: #c9d1d9 !important;
    letter-spacing: -0.01em !important;
    padding-bottom: 8px !important;
    margin-bottom: 12px !important;
    border-bottom: 1px solid #21262d !important;
}

/* ── st.caption ───────────────────────────────────────── */
[data-testid="stCaptionContainer"] p {
    font-size: 0.77rem !important;
    color: #6e7681 !important;
    font-style: italic !important;
    line-height: 1.6 !important;
}

/* ── st.info / warning / success / error ─────────────── */
[data-testid="stAlert"] {
    border-radius: 8px !important;
    padding: 10px 16px !important;
}
[data-testid="stAlert"] p {
    font-size: 0.875rem !important;
    color: inherit !important;
    line-height: 1.6 !important;
    font-style: normal !important;
}

/* ── st.write plain text ──────────────────────────────── */
[data-testid="stText"] {
    font-size: 0.9rem !important;
    color: #8b949e !important;
    line-height: 1.65 !important;
}

/* ═══════════════════════════════════════
   SIDEBAR
   ═══════════════════════════════════════ */
[data-testid="stSidebar"] {
    background: #0d1117 !important;
    border-right: 1px solid #21262d !important;
    padding-top: 0 !important;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 0 !important; }
/* Reset all sidebar text to medium grey */
[data-testid="stSidebar"] * { color: #8b949e !important; }

/* Sidebar brand — override inline colour */
[data-testid="stSidebar"] .sidebar-brand-name  { color: #e6edf3 !important; }
[data-testid="stSidebar"] .sidebar-brand-sub   { color: #484f58 !important; }

/* Nav radio items */
[data-testid="stSidebar"] .stRadio > div { gap: 2px !important; }
[data-testid="stSidebar"] .stRadio label {
    font-size: 0.84rem !important;
    font-weight: 400 !important;
    color: #8b949e !important;
    padding: 4px 6px !important;
    border-radius: 5px !important;
    transition: background .12s, color .12s !important;
    cursor: pointer !important;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: #161b22 !important;
    color: #c9d1d9 !important;
}
/* Active dot */
[data-testid="stSidebar"] .stRadio [data-baseweb="radio"] input:checked + div {
    background: #1f6feb !important;
    border-color: #1f6feb !important;
    box-shadow: 0 0 0 3px #1f6feb33 !important;
}

/* Sidebar widget labels (Gender, Occupation…) */
[data-testid="stSidebar"] label[data-testid="stWidgetLabel"] span {
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    color: #6e7681 !important;
    text-transform: uppercase !important;
    letter-spacing: .08em !important;
}

/* Sidebar multiselect tags */
[data-testid="stSidebar"] [data-baseweb="tag"] {
    background: #1f2f4a !important;
    border: 1px solid #1f6feb55 !important;
    border-radius: 4px !important;
}
[data-testid="stSidebar"] [data-baseweb="tag"] span {
    color: #58a6ff !important;
    font-size: 0.75rem !important;
}

/* Sidebar slider track */
[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] > div:first-child {
    background: #21262d !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
    background: #1f6feb !important; border-color: #1f6feb !important;
}

/* Sidebar checkbox */
[data-testid="stSidebar"] [data-baseweb="checkbox"] div[role="checkbox"] {
    border-color: #30363d !important;
    background: #161b22 !important;
}
[data-testid="stSidebar"] [data-baseweb="checkbox"] div[role="checkbox"][aria-checked="true"] {
    background: #1f6feb !important; border-color: #1f6feb !important;
}

/* ═══════════════════════════════════════
   WIDGETS — MAIN AREA
   ═══════════════════════════════════════ */

/* Widget label */
label[data-testid="stWidgetLabel"] span {
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    color: #6e7681 !important;
    letter-spacing: .05em !important;
}

/* Selectbox */
[data-baseweb="select"] > div {
    background: #161b22 !important;
    border-color: #30363d !important;
    border-radius: 6px !important;
    color: #c9d1d9 !important;
    font-size: 0.875rem !important;
    transition: border-color .15s !important;
}
[data-baseweb="select"] > div:hover,
[data-baseweb="select"] > div:focus-within {
    border-color: #58a6ff !important;
}

/* Text input */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 6px !important;
    color: #c9d1d9 !important;
    font-size: 0.875rem !important;
    padding: 7px 12px !important;
    transition: border-color .15s !important;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stNumberInput"] input:focus {
    border-color: #58a6ff !important;
    box-shadow: 0 0 0 3px #1f6feb22 !important;
    outline: none !important;
}
[data-testid="stTextInput"] input::placeholder { color: #484f58 !important; }

/* Slider */
[data-testid="stSlider"] [data-baseweb="slider"] > div:first-child { background: #21262d !important; }
[data-testid="stSlider"] [role="slider"] { background: #1f6feb !important; border-color: #1f6feb !important; }

/* Checkbox */
[data-baseweb="checkbox"] div[role="checkbox"] {
    border-color: #30363d !important; background: #161b22 !important; border-radius: 4px !important;
}
[data-baseweb="checkbox"] div[role="checkbox"][aria-checked="true"] {
    background: #1f6feb !important; border-color: #1f6feb !important;
}
[data-testid="stCheckbox"] span { font-size: 0.875rem !important; color: #8b949e !important; }

/* Radio */
.stRadio label { font-size: 0.875rem !important; color: #8b949e !important; }
.stRadio [data-baseweb="radio"] input:checked + div {
    background: #1f6feb !important; border-color: #1f6feb !important;
}

/* Form submit button */
[data-testid="stFormSubmitButton"] > button {
    background: #1f6feb !important;
    border-color: #1f6feb !important;
    color: #fff !important;
    font-weight: 600 !important;
    border-radius: 6px !important;
    font-size: 0.875rem !important;
    padding: 7px 20px !important;
    transition: background .15s !important;
}
[data-testid="stFormSubmitButton"] > button:hover { background: #388bfd !important; }

/* ── Buttons ──────────────────────────────────────────── */
[data-testid="stButton"] > button {
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    border-radius: 6px !important;
    border: 1px solid #30363d !important;
    color: #c9d1d9 !important;
    background: #21262d !important;
    padding: 7px 16px !important;
    letter-spacing: 0.01em !important;
    transition: background .15s, border-color .15s, color .15s !important;
}
[data-testid="stButton"] > button:hover {
    background: #2d333b !important;
    border-color: #58a6ff !important;
    color: #e6edf3 !important;
}
[data-testid="stButton"] > button[kind="primary"] {
    background: #1f6feb !important; border-color: #1f6feb !important;
    color: #ffffff !important; font-weight: 600 !important;
}
[data-testid="stButton"] > button[kind="primary"]:hover {
    background: #388bfd !important; border-color: #388bfd !important;
}

/* Download button */
[data-testid="stDownloadButton"] > button {
    font-size: 0.84rem !important; font-weight: 500 !important;
    border-radius: 6px !important; border: 1px solid #30363d !important;
    color: #8b949e !important; background: #161b22 !important;
    transition: border-color .15s, color .15s !important;
}
[data-testid="stDownloadButton"] > button:hover {
    border-color: #58a6ff !important; color: #c9d1d9 !important;
}

/* ═══════════════════════════════════════
   METRIC CARDS
   ═══════════════════════════════════════ */
[data-testid="stMetric"] {
    background: #161b22 !important;
    border-radius: 8px !important;
    padding: 14px 18px 12px !important;
    border: 1px solid #21262d !important;
    border-left: 3px solid #1f6feb !important;
    transition: border-color .2s !important;
}
[data-testid="stMetric"]:hover { border-color: #30363d !important; border-left-color: #388bfd !important; }
[data-testid="stMetricLabel"] {
    font-size: 0.72rem !important; font-weight: 600 !important;
    letter-spacing: .08em !important; text-transform: uppercase !important;
    color: #6e7681 !important; margin-bottom: 4px !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.55rem !important; font-weight: 700 !important;
    color: #e6edf3 !important; letter-spacing: -0.015em !important;
    line-height: 1.1 !important;
}
[data-testid="stMetricDelta"] > div {
    font-size: 0.74rem !important; font-weight: 500 !important; margin-top: 3px !important;
}

/* ═══════════════════════════════════════
   DATAFRAME / TABLE
   ═══════════════════════════════════════ */
[data-testid="stDataFrame"] {
    border-radius: 8px !important;
    border: 1px solid #21262d !important;
    overflow: hidden !important;
}
/* Glide table header */
[data-testid="stDataFrame"] [role="columnheader"],
[data-testid="stDataFrame"] th {
    background: #161b22 !important;
    color: #6e7681 !important;
    font-size: 0.72rem !important; font-weight: 600 !important;
    text-transform: uppercase !important; letter-spacing: .07em !important;
    border-bottom: 1px solid #30363d !important;
    padding: 8px 12px !important;
}
[data-testid="stDataFrame"] [role="gridcell"],
[data-testid="stDataFrame"] td {
    color: #c9d1d9 !important; font-size: 0.84rem !important;
    border-bottom: 1px solid #21262d !important;
    padding: 7px 12px !important;
}
[data-testid="stDataFrame"] [role="row"]:hover [role="gridcell"] {
    background: #161b22 !important;
}

/* ═══════════════════════════════════════
   EXPANDER
   ═══════════════════════════════════════ */
[data-testid="stExpander"] {
    border: 1px solid #21262d !important;
    border-radius: 8px !important;
    background: #161b22 !important;
    margin-bottom: 10px !important;
    overflow: hidden !important;
}
[data-testid="stExpander"] summary {
    font-size: 0.9rem !important; font-weight: 600 !important;
    color: #c9d1d9 !important; padding: 11px 16px !important;
    background: #161b22 !important;
    border-radius: 8px !important;
    transition: background .15s !important;
}
[data-testid="stExpander"] summary:hover {
    background: #21262d !important; color: #e6edf3 !important;
}
/* Expander arrow */
[data-testid="stExpander"] summary svg { color: #6e7681 !important; }

/* ═══════════════════════════════════════
   CONTAINERS
   ═══════════════════════════════════════ */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #161b22 !important;
    border: 1px solid #21262d !important;
    border-radius: 8px !important;
    padding: 16px 20px !important;
    transition: border-color .2s !important;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover { border-color: #30363d !important; }

/* ── Divider ──────────────────────────────────────────── */
hr { border: none !important; border-top: 1px solid #21262d !important; margin: 20px 0 !important; }

/* ═══════════════════════════════════════
   CUSTOM COMPONENTS
   ═══════════════════════════════════════ */

/* Page hero */
.page-hero {
    background: #161b22;
    border: 1px solid #21262d;
    border-left: 4px solid #1f6feb;
    border-radius: 8px;
    padding: 16px 22px 14px;
    margin-bottom: 22px;
}
.page-hero h2 {
    margin: 0 0 4px !important;
    font-size: 1.2rem !important;
    font-weight: 700 !important;
    color: #e6edf3 !important;
    letter-spacing: -0.01em !important;
}
.page-hero p {
    margin: 0 !important;
    font-size: 0.8rem !important;
    color: #6e7681 !important;
    font-style: normal !important;
    line-height: 1.5 !important;
}

/* Student card */
.student-card {
    background: #161b22;
    border-radius: 8px;
    padding: 14px 16px;
    border: 1px solid #21262d;
    border-top: 2px solid #1f6feb;
    font-size: 0.82rem;
    color: #8b949e;
    line-height: 1.9;
    margin-bottom: 2px;
}
.student-card .sc-name {
    font-size: 0.95rem; font-weight: 700; color: #e6edf3;
    display: block; margin-bottom: 2px;
}
.student-card .sc-row { color: #8b949e; font-size: 0.8rem; }
.student-card .sc-muted { color: #484f58; font-size: 0.75rem; }

/* Section divider label */
.section-label {
    font-size: 0.65rem !important;
    letter-spacing: .2em !important;
    color: #484f58 !important;
    text-transform: uppercase !important;
    margin: 16px 0 6px !important;
    font-weight: 700 !important;
    display: block;
}

/* Filter active badge */
.filter-badge {
    display: inline-block;
    background: #1f2f4a;
    color: #58a6ff !important;
    border: 1px solid #1f6feb44;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.72rem;
    font-weight: 500;
    margin-left: 6px;
    vertical-align: middle;
}

/* Finding card (insights / findings on landing) */
.finding-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 10px;
    transition: border-color .2s;
}
.finding-card:hover { border-color: #30363d; }
.finding-card .fc-num {
    font-size: 0.68rem; font-weight: 700; letter-spacing: .12em;
    text-transform: uppercase; color: #1f6feb; margin-bottom: 4px; display: block;
}
.finding-card .fc-headline {
    font-size: 0.9rem; font-weight: 600; color: #c9d1d9; margin-bottom: 4px;
}
.finding-card .fc-so-what {
    font-size: 0.8rem; color: #6e7681; line-height: 1.6;
}

/* ═══════════════════════════════════════
   PLOTLY CHART WRAPPER
   ═══════════════════════════════════════ */
[data-testid="stPlotlyChart"] {
    border-radius: 8px !important;
    overflow: hidden !important;
    border: 1px solid #21262d !important;
    background: #161b22 !important;
}
</style>
""", unsafe_allow_html=True)

DUR, QUAL, STRESS = "Sleep Duration", "Quality of Sleep", "Stress Level"
ACT, STEPS, HR = "Physical Activity Level", "Daily Steps", "Heart Rate"
NUM = ["Age", DUR, QUAL, ACT, STRESS, HR, STEPS, "Systolic BP", "Diastolic BP"]
CAT = ["Gender", "Occupation", "BMI Category", "Sleep Disorder"]
MEANING = {
    "Person ID": "Row identifier", "Gender": "Male or Female", "Age": "Age in years",
    "Occupation": "Job", DUR: "Hours of sleep per day", QUAL: "Self-rated sleep quality (1-10)",
    ACT: "Minutes of physical activity per day", STRESS: "Self-rated stress (1-10)",
    "BMI Category": "Weight category", "Blood Pressure": "Systolic/diastolic (mmHg)",
    HR: "Resting beats per minute", STEPS: "Steps per day", "Sleep Disorder": "None, Insomnia or Sleep Apnea",
}


@st.cache_data
def load():
    path = Path(__file__).parent / "data" / "sleep_raw.csv"
    # keep_default_na=False keeps the word "None" as a category instead of a missing value
    raw = pd.read_csv(path, keep_default_na=False, na_values=[""])
    df = raw.copy()
    for c in CAT:
        df[c] = df[c].str.strip()
    merged = int((df["BMI Category"] == "Normal Weight").sum())
    df["BMI Category"] = df["BMI Category"].replace({"Normal Weight": "Normal"})
    filled = int(df["Sleep Disorder"].isna().sum())
    df["Sleep Disorder"] = df["Sleep Disorder"].fillna("None")
    bp = df.pop("Blood Pressure").str.split("/", expand=True).astype(int)
    df["Systolic BP"], df["Diastolic BP"] = bp[0], bp[1]
    repeats = int(df.drop(columns="Person ID").duplicated().sum())
    df["Steps Band"] = pd.cut(df[STEPS], [0, 5000, 7000, 8000, np.inf],
                              labels=["≤5000", "5001-7000", "7001-8000", ">8000"]).astype(str)
    df["Age Band"] = pd.cut(df["Age"], [0, 35, 45, 100], labels=["≤35", "36-45", "46+"]).astype(str)
    df["Short Sleep"] = np.where(df[DUR] < 7, "Under 7 h", "7 h or more")
    out = 0
    q1, q3 = df[HR].quantile([0.25, 0.75])
    out = int((~df[HR].between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))).sum())
    log = pd.DataFrame([
        ["'Normal' and 'Normal Weight' mean the same", "Merged into 'Normal'", merged],
        ["Sleep Disorder 'None' can be read as missing", "Kept as the category 'None'",
         int((df["Sleep Disorder"] == "None").sum())],
        ["Blank Sleep Disorder values", "Filled with 'None'", filled],
        ["Blood Pressure stored as text", "Split into Systolic and Diastolic", len(df)],
        ["Exact duplicate rows", "None found", int(raw.duplicated().sum())],
        ["Rows identical except Person ID", "Kept; optional filter removes them", repeats],
        ["Heart Rate outliers (IQR rule)", "Kept: realistic values", out],
    ], columns=["Problem", "Fix", "Rows affected"])
    return raw, df, log


raw, full, clean_log = load()

PAGES = ["1 · Data table", "2 · Profile", "3 · Cleaning", "4 · Manipulation", "5 · Distribution",
         "6 · Statistics", "7 · Correlation", "8 · Visualisation", "12 · Insights"]

MENU = PAGES[:8] + ["9 · Compare groups", "10 · Analysis", "11 · KPI Dashboard", PAGES[8]]

PAGE_DESC = {
    "1 · Data table":    "Browse, search and understand the raw dataset",
    "2 · Profile":       "Data types, missing values and summary statistics",
    "3 · Cleaning":      "What was fixed and why",
    "4 · Manipulation":  "Derived columns and grouped aggregations",
    "5 · Distribution":  "Shape, spread and outlier analysis",
    "6 · Statistics":    "Estimation, hypothesis tests and regression",
    "7 · Correlation":   "Pairwise relationships across all measures",
    "8 · Visualisation": "Key charts with selectable chart types",
    "9 · Compare groups":"Side-by-side group comparisons with significance test",
    "10 · Analysis":     "Sleep explorer, What if, Personal check & Tips",
    "11 · KPI Dashboard":"Live key performance indicators across all metrics",
    "12 · Insights":     "Five evidence-backed findings with supporting charts",
}


def go_to(page):
    st.session_state.page = page


# ---------- left: navigation and filters ----------
with st.sidebar:
    st.markdown("""
    <div style='padding:18px 12px 14px;border-bottom:1px solid #21262d;margin-bottom:4px;'>
      <div style='display:flex;align-items:center;gap:9px;margin-bottom:5px;'>
        <span style='font-size:1.4rem;line-height:1;'>😴</span>
        <span class='sidebar-brand-name'
              style='font-size:1.0rem;font-weight:700;color:#e6edf3;letter-spacing:-0.01em;'>
          Sleep study
        </span>
      </div>
      <span style='font-size:0.68rem;color:#484f58;letter-spacing:.14em;text-transform:uppercase;'>
        P30 &nbsp;·&nbsp; MCA &nbsp;·&nbsp; St. Aloysius
      </span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-label'>Navigation</div>", unsafe_allow_html=True)
    page = st.radio("", MENU, key="page", label_visibility="collapsed")

    st.markdown("<div class='section-label' style='margin-top:18px;'>Filters</div>", unsafe_allow_html=True)
    genders = st.multiselect("Gender", sorted(full.Gender.unique()), placeholder="All genders")
    jobs = st.multiselect("Occupation", sorted(full.Occupation.unique()), placeholder="All occupations")
    ages = st.slider("Age range", int(full.Age.min()), int(full.Age.max()),
                     (int(full.Age.min()), int(full.Age.max())))
    unique_only = st.checkbox("Remove repeated records",
                              help="Keeps one of each set of rows that differ only by Person ID")

df = full.copy()
if unique_only:
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "Person ID"])
if genders:
    df = df[df.Gender.isin(genders)]
if jobs:
    df = df[df.Occupation.isin(jobs)]
df = df[df.Age.between(*ages)]
filtered = len(df) != len(full)

main, quick = st.columns([4, 1], gap="large")

# ---------- right: student card + live metrics ----------
with quick:
    st.markdown("""
    <div class='student-card'>
      <span class='sc-name'>Navya</span>
      <span class='sc-row'>Roll 26250160 &nbsp;·&nbsp; MCA 1st yr</span><br>
      <span class='sc-row'>St. Aloysius College</span><br>
      <span class='sc-muted'>19 / 12 / 2026</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-label' style='margin-top:14px;'>Live snapshot</div>",
                unsafe_allow_html=True)
    if len(df):
        st.metric("People", len(df),
                  f"{len(df)-len(full):+d}" if filtered else None)
        st.metric("Avg sleep", f"{df[DUR].mean():.2f} h",
                  f"{df[DUR].mean()-full[DUR].mean():+.2f} h" if filtered else None)
        st.metric("Avg quality", f"{df[QUAL].mean():.2f}/10",
                  f"{df[QUAL].mean()-full[QUAL].mean():+.2f}" if filtered else None)
        st.metric("Avg stress", f"{df[STRESS].mean():.2f}/10",
                  f"{df[STRESS].mean()-full[STRESS].mean():+.2f}" if filtered else None,
                  delta_color="inverse")

    st.markdown("<div class='section-label' style='margin-top:14px;'>Jump to</div>",
                unsafe_allow_html=True)
    st.button("💡 Insights",      on_click=go_to, args=(PAGES[8],),         width="stretch")
    st.button("🔬 Analysis",      on_click=go_to, args=("10 · Analysis",),   width="stretch")
    st.button("📊 KPI Dashboard", on_click=go_to, args=("11 · KPI Dashboard",), width="stretch")
    st.download_button("⬇️ Cleaned CSV", df.to_csv(index=False),
                       "sleep_clean.csv", "text/csv", width="stretch")


# Dark Plotly template matching the UI palette
_PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#161b22",
    plot_bgcolor="#161b22",
    font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", size=12, color="#8b949e"),
    title=dict(font=dict(size=14, color="#c9d1d9"), x=0, xanchor="left", pad=dict(l=4)),
    xaxis=dict(gridcolor="#21262d", linecolor="#30363d",
               tickfont=dict(size=11, color="#6e7681"), title_font=dict(color="#8b949e")),
    yaxis=dict(gridcolor="#21262d", linecolor="#30363d",
               tickfont=dict(size=11, color="#6e7681"), title_font=dict(color="#8b949e")),
    legend=dict(bgcolor="#161b22", bordercolor="#21262d", borderwidth=1,
                font=dict(size=11, color="#8b949e")),
    margin=dict(l=12, r=12, t=44, b=12),
    hoverlabel=dict(bgcolor="#21262d", bordercolor="#30363d",
                    font=dict(size=12, color="#c9d1d9")),
)

def show(fig):
    fig.update_layout(**_PLOTLY_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)


def table(data, **kw):
    st.dataframe(data, width="stretch", **kw)


def strength(r):
    a = abs(r)
    return "very strong" if a >= .8 else "strong" if a >= .6 else "moderate" if a >= .4 else "weak" if a >= .2 else "very weak"


def cohen_d(a, b):
    pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / pooled if pooled else 0.0


def bar_by(data, group, value, title, unit, lowest=False):
    g = data.groupby(group)[value].agg(["mean", "count"]).reset_index().sort_values("mean", ascending=lowest)
    g["colour"] = ["#e8a400"] + ["#9aa0a6"] * (len(g) - 1)
    fig = px.bar(g, x=group, y="mean", title=title, hover_data=["count"],
                 labels={"mean": f"Average {value} ({unit})"})
    fig.update_traces(marker_color=g.colour)
    return fig


def certainty(data, number, headline):
    """Confidence interval, p-value and sample size behind each insight."""
    def corr(a, b):
        r = data[a].corr(data[b])
        if not np.isfinite(r) or abs(r) >= 1:
            return f"not enough variation to estimate (n = {len(data)})."
        h = 1.96 / np.sqrt(len(data) - 3)
        lo, hi = np.tanh([np.arctanh(r) - h, np.arctanh(r) + h])
        return f"95% CI for r {lo:.2f} to {hi:.2f}, p = {stats.pearsonr(data[a], data[b]).pvalue:.2g}, n = {len(data)}."

    def diff(a, b):
        t = stats.ttest_ind(a, b, equal_var=False)
        ci = t.confidence_interval()
        return (f"difference {a.mean() - b.mean():.2f}, 95% CI {ci.low:.2f} to {ci.high:.2f}, "
                f"p = {t.pvalue:.2g}, n = {len(a)} and {len(b)}.")

    if headline.startswith("Stress and sleep quality"):
        return corr(STRESS, QUAL)
    if headline.startswith("Stress and sleep duration"):
        return corr(STRESS, DUR)
    if headline.startswith("Activity"):
        return corr(ACT, QUAL)
    if headline.startswith("Average quality"):
        return diff(data[data["BMI Category"] == "Normal"][QUAL], data[data["BMI Category"] == "Overweight"][QUAL])
    occ = data.groupby("Occupation")[DUR].agg(["mean", "count"]).query("count >= 10").sort_values("mean")
    return diff(data[data.Occupation == occ.index[-1]][DUR], data[data.Occupation == occ.index[0]][DUR])


def insights(data):
    """Five findings, each with a number, a chart and a 'so what'."""
    r_q = data[STRESS].corr(data[QUAL])
    r_d = data[STRESS].corr(data[DUR])
    occ = data.groupby("Occupation")[DUR].agg(["mean", "count"])
    occ = occ[occ["count"] >= 10].sort_values("mean")
    r_a = data[ACT].corr(data[QUAL])
    bmi = data.groupby("BMI Category")[QUAL].mean()
    out = [
        (f"Stress and sleep quality move in {'opposite directions' if r_q < 0 else 'the same direction'} (r = {r_q:.2f}, {strength(r_q)})",
         px.box(data, x=STRESS, y=QUAL, title="Sleep quality at each stress level"),
         "Stress is the first thing to look at when someone reports poor sleep."),
        (f"Stress and sleep duration: r = {r_d:.2f} ({strength(r_d)})",
         px.box(data, x=STRESS, y=DUR, title="Hours of sleep at each stress level"),
         "Stress is linked to how long people sleep, as well as how well."),
    ]
    if len(occ) >= 2:
        out.append((f"{occ.index[-1]}s average {occ['mean'].iloc[-1]:.2f} h of sleep and {occ.index[0]}s {occ['mean'].iloc[0]:.2f} h",
                    bar_by(data[data.Occupation.isin(occ.index)], "Occupation", DUR,
                           "Average sleep by occupation (groups of 10 or more)", "hours"),
                    "Sleep support should start with the shortest-sleeping job groups."))
    out.append((f"Activity minutes have a {strength(r_a)} link with sleep quality (r = {r_a:.2f})",
                px.scatter(data, x=ACT, y=QUAL, trendline="ols", title="Activity and sleep quality"),
                "Being active is worthwhile, but in this data it explains little about sleep quality."))
    if {"Normal", "Overweight"} <= set(bmi.index):
        out.append((f"Average quality is {bmi['Normal']:.2f} for Normal BMI and {bmi['Overweight']:.2f} for Overweight",
                    bar_by(data, "BMI Category", QUAL, "Sleep quality by BMI category", "1-10"),
                    "Weight category is worth including in a sleep health check."))
    return out


# ---------- middle: results ----------
_ICONS = {
    "Data": "🛏️", "Profile": "🔍", "Clean": "🧹", "Manip": "⚙️",
    "Distrib": "📊", "Stat": "📐", "Corr": "🔗", "Visual": "🎨",
    "Compare": "🆚", "Analysis": "🔬", "KPI": "📈", "Insight": "💡",
}

def _icon(p):
    for k, v in _ICONS.items():
        if k.lower() in p.lower():
            return v
    return "📌"

with main:
    desc = PAGE_DESC.get(page, "")
    st.markdown(f"""
    <div class='page-hero'>
      <h2>{_icon(page)}&nbsp;&nbsp;{page}</h2>
      <p>{desc}</p>
    </div>
    """, unsafe_allow_html=True)

    if len(df) < 10:
        st.warning("Fewer than 10 rows match these filters. Widen the filters to see results.")
        st.stop()

    if page == "11 · KPI Dashboard":
        st.caption("Live KPIs for the filtered dataset — deltas compare against the full 374-person dataset.")

        # ── Row 1: core sleep KPIs ──────────────────────────────────────────
        st.subheader("Sleep")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("People", len(df), f"{len(df) - len(full):+d} vs all" if filtered else None)
        k2.metric("Avg Sleep Duration", f"{df[DUR].mean():.2f} h",
                  f"{df[DUR].mean() - full[DUR].mean():+.2f} h vs all")
        k3.metric("Avg Sleep Quality", f"{df[QUAL].mean():.2f} / 10",
                  f"{df[QUAL].mean() - full[QUAL].mean():+.2f} vs all")
        k4.metric("Under 7 h Sleep", f"{(df[DUR] < 7).mean():.0%}",
                  f"{(df[DUR] < 7).mean() - (full[DUR] < 7).mean():+.1%} vs all")
        k5.metric("With Sleep Disorder", f"{(df['Sleep Disorder'] != 'None').mean():.0%}",
                  f"{(df['Sleep Disorder'] != 'None').mean() - (full['Sleep Disorder'] != 'None').mean():+.1%} vs all")

        st.divider()

        # ── Row 2: stress & activity KPIs ──────────────────────────────────
        st.subheader("Stress & Activity")
        k6, k7, k8, k9, k10 = st.columns(5)
        k6.metric("Avg Stress Level", f"{df[STRESS].mean():.2f} / 10",
                  f"{df[STRESS].mean() - full[STRESS].mean():+.2f} vs all", delta_color="inverse")
        k7.metric("High Stress (≥7)", f"{(df[STRESS] >= 7).mean():.0%}",
                  f"{(df[STRESS] >= 7).mean() - (full[STRESS] >= 7).mean():+.1%} vs all", delta_color="inverse")
        k8.metric("Avg Activity (min)", f"{df[ACT].mean():.1f}",
                  f"{df[ACT].mean() - full[ACT].mean():+.1f} vs all")
        k9.metric("Avg Daily Steps", f"{df[STEPS].mean():,.0f}",
                  f"{df[STEPS].mean() - full[STEPS].mean():+,.0f} vs all")
        k10.metric("Avg Heart Rate", f"{df[HR].mean():.1f} bpm",
                   f"{df[HR].mean() - full[HR].mean():+.1f} vs all", delta_color="inverse")

        st.divider()

        # ── Row 3: gauge charts ─────────────────────────────────────────────
        st.subheader("Gauge Overview")
        gc1, gc2, gc3 = st.columns(3)

        def gauge_fig(value, ref, title, max_val, color, invert=False):
            delta_val = value - ref
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=value,
                delta={"reference": ref, "valueformat": ".2f",
                       "increasing": {"color": "#d32f2f" if invert else "#2e7d32"},
                       "decreasing": {"color": "#2e7d32" if invert else "#d32f2f"}},
                title={"text": title, "font": {"size": 14}},
                gauge={"axis": {"range": [0, max_val]},
                       "bar": {"color": color},
                       "steps": [{"range": [0, max_val * .5], "color": "#f5f5f5"},
                                 {"range": [max_val * .5, max_val * .75], "color": "#e8f5e9"},
                                 {"range": [max_val * .75, max_val], "color": "#c8e6c9"}]}
            ))
            fig.update_layout(height=240, margin=dict(t=60, b=10, l=20, r=20))
            return fig

        with gc1:
            show(gauge_fig(df[QUAL].mean(), full[QUAL].mean(),
                           "Avg Sleep Quality (1–10)", 10, "#1976d2"))
        with gc2:
            show(gauge_fig(df[STRESS].mean(), full[STRESS].mean(),
                           "Avg Stress Level (1–10)", 10, "#e53935", invert=True))
        with gc3:
            show(gauge_fig(df[DUR].mean(), full[DUR].mean(),
                           "Avg Sleep Duration (h)", 12, "#43a047"))

        st.divider()

        # ── Row 4: breakdown selectors ──────────────────────────────────────
        st.subheader("KPI Breakdown by Group")
        kpi_col = st.selectbox("KPI metric", [DUR, QUAL, STRESS, ACT, STEPS, HR],
                               key="kpi_metric")
        kpi_group = st.selectbox("Break down by", ["Occupation", "Gender", "BMI Category",
                                                    "Sleep Disorder", "Age Band"], key="kpi_group")
        kpi_chart = st.selectbox("Chart type", ["Bar", "Box Plot", "Violin", "Pie"],
                                 key="kpi_chart_type")

        g_kpi = df.groupby(kpi_group)[kpi_col].agg(
            Mean="mean", Median="median", Count="count", Std="std"
        ).round(2).sort_values("Mean", ascending=False)
        g_kpi["vs Overall"] = (g_kpi["Mean"] - df[kpi_col].mean()).round(2)
        g_kpi["vs Overall (%)"] = ((g_kpi["Mean"] / df[kpi_col].mean() - 1) * 100).round(1)
        st.dataframe(g_kpi, use_container_width=True)

        if kpi_chart == "Bar":
            show(bar_by(df, kpi_group, kpi_col, f"Average {kpi_col} by {kpi_group}", "avg"))
        elif kpi_chart == "Box Plot":
            show(px.box(df, x=kpi_group, y=kpi_col, points="all",
                        title=f"{kpi_col} distribution by {kpi_group}"))
        elif kpi_chart == "Violin":
            show(px.violin(df, x=kpi_group, y=kpi_col, box=True, points="all",
                           title=f"{kpi_col} distribution by {kpi_group}"))
        elif kpi_chart == "Pie":
            pie_kpi = df.groupby(kpi_group)[kpi_col].mean().reset_index()
            show(px.pie(pie_kpi, names=kpi_group, values=kpi_col,
                        title=f"Share of average {kpi_col} by {kpi_group}"))

        st.divider()

        # ── Row 5: sleep disorder breakdown ────────────────────────────────
        st.subheader("Sleep Disorder KPIs")
        disorder_cols = [DUR, QUAL, STRESS, ACT, STEPS, HR]
        disorder_table = df.groupby("Sleep Disorder")[disorder_cols].mean().round(2)
        disorder_table.insert(0, "Count", df["Sleep Disorder"].value_counts())
        disorder_table["% of group"] = (
            df["Sleep Disorder"].value_counts() / len(df) * 100
        ).round(1)
        st.dataframe(disorder_table, use_container_width=True)
        show(px.bar(
            disorder_table.reset_index().melt("Sleep Disorder", value_vars=[DUR, QUAL, STRESS]),
            x="Sleep Disorder", y="value", color="variable", barmode="group",
            title="Sleep, Quality & Stress by Disorder type",
            labels={"value": "Average", "variable": "Metric"}
        ))

    elif page == "9 · Compare groups":
        by = st.selectbox("Compare by", ["Occupation", "Gender", "BMI Category", "Age Band", "Sleep Disorder"])
        options = list(df[by].value_counts().index)
        if len(options) < 2:
            st.info("The current filters leave only one group. Widen the filters or compare by something else.")
        else:
            left, right = st.columns(2)
            first = left.selectbox("First group", options, index=0)
            second = right.selectbox("Second group", [o for o in options if o != first], index=0)
            one, two = df[df[by] == first], df[df[by] == second]
            for column, name, data, other in ((left, first, one, two), (right, second, two, one)):
                with column.container(border=True):
                    st.markdown(f"### {name}")
                    st.caption(f"{len(data)} people")
                    for label, col in (("Sleep hours", DUR), ("Sleep quality", QUAL), ("Stress", STRESS),
                                       ("Activity minutes", ACT), ("Daily steps", STEPS)):
                        st.metric(label, f"{data[col].mean():,.2f}",
                                  f"{data[col].mean() - other[col].mean():+,.2f} vs other",
                                  delta_color="off")
            if min(len(one), len(two)) < 10:
                st.warning("One group has fewer than 10 people, so this comparison is not reliable.")
            both = df[df[by].isin([first, second])]
            measure = st.selectbox("Chart", [DUR, QUAL, STRESS, ACT])
            show(px.box(both, x=by, y=measure, color=by, points="all", title=f"{measure}: {first} and {second}"))

    elif page == "10 · Analysis":
        st.caption("Four interactive tools — click any section to expand it.")

        # ── 1. Sleep Explorer ───────────────────────────────────────────────
        with st.expander("🔎 Sleep Explorer — explore averages and distributions by group", expanded=False):
            ea, eb, ec = st.columns(3)
            ex = ea.selectbox("Explore by", ["Occupation", "Gender", "BMI Category",
                                             "Sleep Disorder", "Age Band", "Steps Band"], key="an_exp_by")
            ey = eb.selectbox("Measure", [DUR, QUAL, STRESS, ACT], key="an_exp_measure")
            ect = ec.selectbox("Chart type", ["Bar", "Pie", "Box Plot", "Violin", "Histogram"],
                               key="an_exp_chart")
            if ect == "Bar":
                show(bar_by(df, ex, ey, f"Average {ey} by {ex}", "average"))
            elif ect == "Pie":
                show(px.pie(df.groupby(ex)[ey].mean().reset_index(), names=ex, values=ey,
                            title=f"Average {ey} share by {ex}"))
            elif ect == "Box Plot":
                show(px.box(df, x=ex, y=ey, points="all", title=f"{ey} by {ex}"))
            elif ect == "Violin":
                show(px.violin(df, x=ex, y=ey, box=True, points="all", title=f"{ey} by {ex}"))
            elif ect == "Histogram":
                show(px.histogram(df, x=ey, color=ex, barmode="overlay",
                                  title=f"Distribution of {ey} by {ex}"))
            show(px.box(df, x=ex, y=ey, points="all", title=f"Spread of {ey} across {ex}"))

        # ── 2. What If ──────────────────────────────────────────────────────
        with st.expander("🤔 What If — estimate your sleep quality with the regression model", expanded=False):
            st.write("Move the sliders to see the sleep quality the regression model estimates.")
            st.caption("An estimate from patterns in synthetic data. It does not show that changing one thing "
                       "will change your sleep, and it is not medical advice.")
            wi_inputs = [STRESS, ACT, STEPS]
            if any(df[c].nunique() < 2 for c in wi_inputs + [QUAL]):
                st.info("These filters leave too little variation to fit the model. Widen the filters.")
            else:
                wi_model = smf.ols(
                    'Q("Quality of Sleep") ~ Q("Stress Level") + Q("Physical Activity Level") + Q("Daily Steps")',
                    df).fit()
                wi_values = {}
                for wi_col, wi_step in ((STRESS, 1), (ACT, 5), (STEPS, 100)):
                    wi_values[wi_col] = st.slider(wi_col,
                                                  int(df[wi_col].min()), int(df[wi_col].max()),
                                                  int(df[wi_col].median()), wi_step,
                                                  key=f"an_wi_{wi_col}")
                wi_est = float(np.clip(wi_model.predict(pd.DataFrame([wi_values])).iloc[0], 1, 10))
                wi_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta", value=wi_est,
                    number={"valueformat": ".1f", "suffix": " / 10"},
                    delta={"reference": df[QUAL].mean(), "valueformat": ".1f"},
                    title={"text": "Estimated sleep quality (change from average)"},
                    gauge={"axis": {"range": [0, 10]}, "bar": {"color": "#f2b705"}}))
                show(wi_gauge)
                st.caption(f"Model R² = {wi_model.rsquared:.2f} on {len(df)} rows. "
                           "Unusual slider combinations are less trustworthy.")

        # ── 3. Personal Check ───────────────────────────────────────────────
        with st.expander("📝 Personal Check — compare yourself to the dataset", expanded=False):
            st.caption("Compares your answers with this synthetic dataset. It is not a medical assessment or diagnosis.")
            with st.form("an_check"):
                pc_hours = st.slider("Hours of sleep", 3.0, 12.0, 7.0, .1)
                pc_stress = st.slider("Stress level (1-10)", 1, 10, 5)
                pc_activity = st.slider("Activity (minutes a day)", 0, 180, 45)
                pc_steps = st.number_input("Daily steps", 0, 40000, 6000, 500)
                pc_sent = st.form_submit_button("Compare me")
            if pc_sent:
                st.write(f"You sleep more than **{(full[DUR] < pc_hours).mean():.0%}** of people in the data.")
                st.write(f"Your stress is higher than **{(full[STRESS] < pc_stress).mean():.0%}**, your activity "
                         f"higher than **{(full[ACT] < pc_activity).mean():.0%}** and your steps higher than "
                         f"**{(full[STEPS] < pc_steps).mean():.0%}**.")
                pc_same = full[full[STRESS] == pc_stress]
                if len(pc_same):
                    st.write(f"People at stress level {pc_stress} average "
                             f"**{pc_same[DUR].mean():.1f} h** of sleep and quality "
                             f"**{pc_same[QUAL].mean():.1f}/10** ({len(pc_same)} people).")
                else:
                    st.write(f"The data has nobody at stress level {pc_stress} "
                             f"(it covers {full[STRESS].min()} to {full[STRESS].max()}).")
                st.write("If poor sleep is affecting your days, talk to a doctor.")

        # ── 4. Tips ─────────────────────────────────────────────────────────
        with st.expander("💡 Tips — ideas suggested by patterns in this dataset", expanded=False):
            st.caption("Ideas suggested by patterns in this synthetic dataset. "
                       "They are not proven effects or medical advice.")
            tp_low = full[full[STRESS] <= 4]
            tp_high = full[full[STRESS] >= 7]
            tp_long = full[full["Short Sleep"] != "Under 7 h"]
            tp_short = full[full["Short Sleep"] == "Under 7 h"]

            with st.container(border=True):
                st.subheader("1. Look after your stress")
                st.write(f"Evidence: people with stress 4 or less average "
                         f"**{tp_low[DUR].mean():.2f} h** of sleep; "
                         f"with stress 7 or more, **{tp_high[DUR].mean():.2f} h**.")
                show(px.box(full, x=STRESS, y=DUR,
                            title="Sleep duration across stress levels",
                            labels={DUR: "Sleep (hours)"}))

            with st.container(border=True):
                st.subheader("2. Protect at least 7 hours")
                st.write(f"Evidence: quality averages "
                         f"**{tp_long[QUAL].mean():.1f}/10** at 7 hours or more and "
                         f"**{tp_short[QUAL].mean():.1f}/10** below 7.")
                show(px.box(full, x="Short Sleep", y=QUAL,
                            title="Sleep quality: under vs over 7 hours",
                            labels={QUAL: "Sleep quality (1-10)"}))

            with st.container(border=True):
                st.subheader("3. Stay active, without expecting it to fix sleep alone")
                r_act = full[ACT].corr(full[QUAL])
                st.write(f"Evidence: activity and sleep quality have only r = **{r_act:.2f}**.")
                show(px.scatter(full, x=ACT, y=QUAL, trendline="ols",
                                title="Activity minutes vs Sleep quality",
                                labels={ACT: "Activity (min/day)", QUAL: "Sleep quality (1-10)"}))

    elif page == PAGES[0]:
        # ── Project title & description banner ─────────────────────────────
        st.markdown("""
        <div style='background:linear-gradient(135deg,#0f2744 0%,#1a1a2e 100%);
                    border-radius:12px;padding:28px 32px 22px;margin-bottom:22px;
                    border:1px solid #1e3a5f;'>
            <div style='font-size:0.72rem;letter-spacing:.18em;color:#3b82f6;
                        text-transform:uppercase;margin-bottom:8px;'>P30 · Project</div>
            <h1 style='margin:0 0 10px;font-size:1.8rem;font-weight:800;color:#f1f5f9;
                       line-height:1.25;'>Sleep and lifestyle:<br>what helps people sleep well?</h1>
            <p style='margin:0 0 14px;font-size:0.95rem;color:#94a3b8;line-height:1.6;'>
                How are <strong style='color:#60a5fa;'>stress</strong>,
                <strong style='color:#34d399;'>activity</strong> and
                <strong style='color:#f59e0b;'>occupation</strong>
                linked to sleep duration and quality?
            </p>
            <hr style='border:none;border-top:1px solid #1e3a5f;margin:14px 0;'>
            <p style='margin:0;font-size:0.82rem;color:#64748b;line-height:1.7;'>
                This project analyses <strong style='color:#cbd5e1;'>374 people's</strong>
                sleep, stress, activity, occupation and health records. It cleans the data,
                tests which factors go with sleep duration and quality, and presents the findings,
                comparisons and an estimate tool in an interactive app.
                The data is <em>synthetic teaching data</em>, and the links found are
                associations, not proof of cause.<br>
                <span style='color:#3b82f6;'>Data source:</span>
                <a href='https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset'
                   style='color:#60a5fa;'>Kaggle — Sleep Health and Lifestyle dataset</a>
            </p>
        </div>
        """, unsafe_allow_html=True)

        # ── Summary metric cards ────────────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("People (rows)", len(df))
        c2.metric("Avg sleep duration", f"{df[DUR].mean():.2f} h")
        c3.metric("Sleep under 7 h", f"{(df[DUR] < 7).mean():.0%}")
        c4.metric("With sleep disorder", f"{(df['Sleep Disorder'] != 'None').mean():.0%}")

        st.divider()

        # ── Top 3 findings ──────────────────────────────────────────────────
        st.markdown("""
        <div style='font-size:0.72rem;font-weight:700;letter-spacing:.16em;text-transform:uppercase;
                    color:#484f58;margin:0 0 10px;'>Top 3 findings</div>
        """, unsafe_allow_html=True)
        findings_html = ""
        for i, (headline, _, so_what) in enumerate(insights(df)[:3], 1):
            findings_html += f"""
            <div class='finding-card'>
              <span class='fc-num'>Finding {i}</span>
              <div class='fc-headline'>{headline}</div>
              <div class='fc-so-what'>{so_what}</div>
            </div>"""
        st.markdown(findings_html, unsafe_allow_html=True)

        fa, fb, fc = st.columns(3)
        fa.button("💡 See all insights",   on_click=go_to, args=(PAGES[8],),           type="primary", width="stretch")
        fb.button("🆚 Compare groups",     on_click=go_to, args=("9 · Compare groups",), width="stretch")
        fc.button("🔬 Analysis tools",     on_click=go_to, args=("10 · Analysis",),    width="stretch")

        st.divider()

        # ── Data table ──────────────────────────────────────────────────────
        st.markdown("#### Dataset")
        st.info("One row = one person's sleep, lifestyle and health record. "
                "Person ID is the key. No dates or places. Data is synthetic.")
        st.write(f"**Size:** {raw.shape[0]} rows × {raw.shape[1]} columns.  "
                 "**Source:** [Kaggle: Sleep Health and Lifestyle]"
                 "(https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset)")
        text = st.text_input("Search the table")
        view = df
        if text:
            view = df[df.astype(str).apply(lambda c: c.str.contains(text, case=False, regex=False)).any(axis=1)]
        table(view, hide_index=True)
        st.subheader("What each column means")
        table(pd.DataFrame(MEANING.items(), columns=["Column", "Meaning"]), hide_index=True)
        st.subheader("Questions this table should answer")
        st.markdown("1. Is stress linked to sleep duration and quality?\n2. Which occupations sleep least?\n"
                    "3. Does activity go with better sleep?\n4. Do BMI categories differ in sleep quality?")

    elif page == PAGES[1]:
        base = raw.loc[df.index]
        prof = pd.DataFrame({"Type": base.dtypes.astype(str), "Missing %": (base.isna().mean() * 100).round(1),
                             "Unique": base.nunique(), "Example": base.iloc[0].astype(str),
                             "Meaning": pd.Series(MEANING)})
        table(prof)
        a, b = st.columns(2)
        a.metric("Exact duplicate rows", int(base.duplicated().sum()))
        b.metric("Duplicate Person IDs", int(base["Person ID"].duplicated().sum()))
        show(px.bar(prof.reset_index(), x="index", y="Missing %", range_y=[0, 100],
                    title=f"Missing values: {int(base.isna().sum().sum())} cells", labels={"index": "Column"}))
        st.subheader("Numeric summary")
        table(df[NUM].describe().T.round(2))
        st.subheader("Categorical summary")
        table(df[CAT].describe().T)

    elif page == PAGES[2]:
        st.subheader("Cleaning log (full dataset)")
        table(clean_log, hide_index=True)
        a, b = st.columns(2)
        a.write("**Before**")
        a.write(f"{raw.shape[0]} rows, {raw.shape[1]} columns, {raw['BMI Category'].nunique()} BMI categories")
        table_a = raw["BMI Category"].value_counts()
        a.dataframe(table_a)
        b.write("**After**")
        b.write(f"{full.shape[0]} rows, {raw.shape[1] + 1} columns (plus 3 derived), "
                f"{full['BMI Category'].nunique()} BMI categories")
        b.dataframe(full["BMI Category"].value_counts())

    elif page == PAGES[3]:
        st.write("Derived columns: **Steps Band**, **Age Band** and **Short Sleep** (under 7 hours).")
        table(df[["Person ID", STEPS, "Steps Band", "Age", "Age Band", DUR, "Short Sleep"]].head(10), hide_index=True)
        st.subheader("Averages by occupation")
        g = df.groupby("Occupation")[[DUR, QUAL, STRESS, ACT]].mean().round(2)
        g.insert(0, "People", df.Occupation.value_counts())
        table(g.sort_values(DUR))
        st.caption("Groups with very few people are not reliable.")
        st.subheader("Steps bands")
        table(df.groupby("Steps Band")[[DUR, QUAL, STRESS]].agg(["mean", "median", "count"]).round(2))
        st.subheader("Pivot: average sleep quality by gender and BMI category")
        table(df.pivot_table(index="Gender", columns="BMI Category", values=QUAL, aggfunc="mean").round(2))

    elif page == PAGES[4]:
        col = st.selectbox("Numeric column", NUM, index=1)
        chart_type_dist = st.selectbox(
            "Chart type",
            ["Histogram", "Box Plot", "Violin", "ECDF"],
            key="dist_chart_type",
        )
        x = df[col]
        title_dist = f"{col}: median {x.median():g}, mean {x.mean():.2f}"
        if chart_type_dist == "Histogram":
            show(px.histogram(df, x=col, marginal="box", title=title_dist))
        elif chart_type_dist == "Box Plot":
            show(px.box(df, y=col, title=title_dist, points="all"))
        elif chart_type_dist == "Violin":
            show(px.violin(df, y=col, box=True, points="all", title=title_dist))
        elif chart_type_dist == "ECDF":
            show(px.ecdf(df, x=col, title=f"{col}: Empirical Cumulative Distribution"))
        skew = x.skew()
        shape = "roughly symmetric" if abs(skew) < .5 else "right skewed" if skew > 0 else "left skewed"
        mode = x.mode().iloc[0]
        table(pd.DataFrame([{"Mean": x.mean(), "Median": x.median(), "Mode": mode, "SD": x.std(),
                             "IQR": x.quantile(.75) - x.quantile(.25), "Min": x.min(), "Max": x.max(),
                             "Skew": skew, "Kurtosis": x.kurt()}]).round(2), hide_index=True)
        st.write(f"Shape: **{shape}**")
        if x.nunique() > 1:
            (osm, osr), (slope, inter, _) = stats.probplot(x)
            fig = go.Figure([go.Scatter(x=osm, y=osr, mode="markers", name="Data"),
                             go.Scatter(x=osm, y=slope * osm + inter, mode="lines", name="Normal line")])
            fig.update_layout(title="Q-Q plot", xaxis_title="Normal quantiles", yaxis_title=col)
            show(fig)
        if len(x) >= 20 and x.nunique() > 1:
            p = stats.normaltest(x).pvalue
            st.write(f"D'Agostino normality test p = {p:.2g}: " +
                     ("**not** normally distributed." if p < .05 else "no evidence against normality."))
        iqr = x.quantile(.75) - x.quantile(.25)
        out = df[~x.between(x.quantile(.25) - 1.5 * iqr, x.quantile(.75) + 1.5 * iqr)]
        z = int((np.abs((x - x.mean()) / x.std()) > 3).sum()) if x.std() else 0
        st.write(f"Outliers: **{len(out)}** by the IQR rule, **{z}** with |z| > 3.")
        if len(out):
            table(out, hide_index=True)
        if abs(skew) > 1:
            show(px.histogram(x=np.log1p(x), title="Log transform (because |skew| > 1)"))
        st.subheader("Compare across groups")
        group = st.selectbox("Group by", CAT)
        show(px.violin(df, x=group, y=col, box=True, title=f"{col} by {group}"))
        st.subheader("Categorical columns")
        cat = st.selectbox("Category", CAT, index=1)
        counts = df[cat].value_counts()
        rare = counts[counts < 5].index
        counts = df[cat].where(~df[cat].isin(rare), "Other").value_counts().reset_index()
        counts["%"] = (counts["count"] / len(df) * 100).round(1)
        show(px.bar(counts, x=cat, y="count", text="%", title=f"People per {cat} (label = %)"))

    elif page == PAGES[5]:
        measure = st.selectbox("Main measure", [QUAL, DUR, STRESS])
        group = st.selectbox("Group by", CAT)
        x = df[measure]
        st.subheader("Describe")
        g = df.groupby(group)[measure].describe()
        g["CV %"] = df.groupby(group)[measure].std() / df.groupby(group)[measure].mean() * 100
        table(g.round(2))
        usable = g[g["count"] >= 10]
        if len(usable):
            st.write(f"Most consistent group (10+ people): **{usable['CV %'].idxmin()}**")
        st.subheader("Estimate")
        lo, hi = stats.t.interval(.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
        rng = np.random.default_rng(42)
        boot = np.median(rng.choice(x.to_numpy(), (3000, len(x))), axis=1)
        a, b = st.columns(2)
        a.metric("95% CI for the mean", f"{lo:.2f} to {hi:.2f}")
        b.metric("Bootstrap 95% CI for the median", f"{np.percentile(boot, 2.5):.2f} to {np.percentile(boot, 97.5):.2f}")
        samples = pd.DataFrame({f"n = {n}": rng.choice(x.to_numpy(), (1000, n)).mean(axis=1) for n in (30, 300)})
        show(px.histogram(samples, barmode="overlay", title="1,000 sample means: larger samples vary less",
                          labels={"value": f"Sample mean of {measure}"}))
        frac = min(1.0, 100 / len(df))
        strat = df.groupby(group, group_keys=False).sample(frac=frac, random_state=42)
        st.write("**Stratified sample** (group shares, %)")
        table((pd.DataFrame({"All": df[group].value_counts(normalize=True),
                             "Sample": strat[group].value_counts(normalize=True)}) * 100).round(1))

        st.subheader("Test and decide: men vs women")
        m, f = df[df.Gender == "Male"][measure], df[df.Gender == "Female"][measure]
        if len(m) >= 5 and len(f) >= 5:
            t = stats.ttest_ind(f, m, equal_var=False)
            pooled, obs = np.concatenate([f, m]), f.mean() - m.mean()
            diffs = []
            for _ in range(3000):
                s = rng.permutation(pooled)
                diffs.append(s[:len(f)].mean() - s[len(f):].mean())
            perm = (np.sum(np.abs(diffs) >= abs(obs)) + 1) / 3001
            d = cohen_d(f, m)
            st.write(f"H₀: the average {measure} is the same. H₁: it differs.")
            st.write(f"Female {f.mean():.2f}, Male {m.mean():.2f}. Welch t-test p = {t.pvalue:.2g}; "
                     f"shuffle test p = {perm:.3g}; Cohen's d = {d:.2f}.")
            st.success("Decision: the difference is unlikely to be chance. Check age and job before acting."
                       if t.pvalue < .05 else "Decision: not enough evidence of a difference. Collect more data.")
        else:
            st.write("Select both genders (5+ people each) to run the test.")
        sm_, sf_ = df[df.Gender == "Male"][STEPS], df[df.Gender == "Female"][STEPS]
        if len(sm_) >= 5 and len(sf_) >= 5:
            p = stats.ttest_ind(sf_, sm_, equal_var=False).pvalue
            st.write(f"**A claim to check:** 'men and women walk different amounts'. p = {p:.2g}, "
                     + ("so the difference is significant here." if p < .05 else
                        "which is **not significant**. This does not prove they are equal; the data cannot show a difference."))

        st.subheader("ANOVA: sleep quality by BMI category")
        groups = [v[QUAL].to_numpy() for _, v in df.groupby("BMI Category") if len(v) >= 2]
        if len(groups) >= 2 and df[QUAL].nunique() > 1:
            res = stats.f_oneway(*groups)
            means = df.groupby("BMI Category")[QUAL].transform("mean")
            eta = ((means - df[QUAL].mean()) ** 2).sum() / ((df[QUAL] - df[QUAL].mean()) ** 2).sum()
            st.write(f"F = {res.statistic:.2f}, p = {res.pvalue:.2g}, effect size η² = {eta:.2f}")

        st.subheader("Regression: quality from stress, activity and steps")
        model = smf.ols('Q("Quality of Sleep") ~ Q("Stress Level") + Q("Physical Activity Level") + Q("Daily Steps")', df).fit()
        coef = pd.DataFrame({"Coefficient": model.params, "p-value": model.pvalues})
        coef.index = ["Intercept", STRESS, ACT, STEPS]
        table(coef.style.format("{:.4g}"))
        st.write(f"R² = {model.rsquared:.2f}. Each coefficient is the change in quality for one more unit, "
                 "holding the others fixed. This is an association, not proof of cause.")

    elif page == PAGES[6]:
        method = st.radio("Method", ["pearson", "spearman"], horizontal=True)
        corr = df[NUM].corr(method=method)
        show(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                       title=f"{method.title()} correlations", height=600))
        pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().dropna()
        pairs = pairs.reindex(pairs.abs().sort_values(ascending=False).index).head(10)
        top = pd.DataFrame([(a, b, round(r, 2), strength(r), "Check before modelling" if abs(r) > .8 else "")
                            for (a, b), r in pairs.items()],
                           columns=["Column A", "Column B", "r", "Strength", "Multicollinearity"])
        st.subheader("Top 10 pairs")
        table(top, hide_index=True)
        for _, row in top.head(3).iterrows():
            st.write(f"• {row['Column A']} and {row['Column B']} (r = {row.r}): correlation, not proof of cause, "
                     "because other factors may affect both and the data is a single snapshot.")
            show(px.scatter(df, x=row["Column A"], y=row["Column B"], trendline="ols", opacity=.5))
        st.subheader("Pick any two columns")
        a, b = st.columns(2)
        xcol, ycol = a.selectbox("X", NUM, index=4), b.selectbox("Y", NUM, index=2)
        if xcol != ycol:
            show(px.scatter(df, x=xcol, y=ycol, color="Gender", trendline="ols",
                            title=f"r = {df[xcol].corr(df[ycol]):.2f}"))
        st.subheader("Pair plot")
        show(px.scatter_matrix(df, dimensions=[STRESS, QUAL, DUR, ACT], color="Gender", height=650))
        st.subheader("BMI category vs sleep disorder")
        ct = pd.crosstab(df["BMI Category"], df["Sleep Disorder"])
        table((ct.div(ct.sum(axis=1), axis=0) * 100).round(1))
        show(px.bar(ct.div(ct.sum(axis=1), axis=0).reset_index().melt("BMI Category"), x="BMI Category",
                    y="value", color="Sleep Disorder", title="Share of sleep disorders in each BMI category",
                    labels={"value": "Share"}))
        if min(ct.shape) > 1:
            chi, p, _, exp = stats.chi2_contingency(ct)
            v = np.sqrt(chi / (ct.to_numpy().sum() * (min(ct.shape) - 1)))
            st.write(f"Chi-square p = {p:.2g}, Cramér's V = {v:.2f}")
            if (exp < 5).any():
                st.caption("Some expected counts are below 5, so treat this p-value with caution.")

    elif page == PAGES[7]:
        # --- Chart 1: Stress vs Sleep Quality ---
        st.subheader("Chart 1 · Stress vs Sleep Quality")
        ct1 = st.selectbox("Chart type", ["Scatter", "Box Plot", "Violin", "Bar"], key="vis_ct1")
        r = df[STRESS].corr(df[QUAL])
        if ct1 == "Scatter":
            show(px.scatter(df.assign(jitter=df[STRESS] + np.random.default_rng(1).uniform(-.15, .15, len(df))),
                            x="jitter", y=QUAL, color="Occupation", hover_data=[DUR, "Age"],
                            title=f"Stress and sleep quality (r = {r:.2f})", labels={"jitter": "Stress level (1-10)"}))
        elif ct1 == "Box Plot":
            show(px.box(df, x=STRESS, y=QUAL, title=f"Sleep quality at each stress level (r = {r:.2f})"))
        elif ct1 == "Violin":
            show(px.violin(df, x=STRESS, y=QUAL, box=True, title=f"Sleep quality distribution by stress level (r = {r:.2f})"))
        elif ct1 == "Bar":
            show(px.bar(df.groupby(STRESS)[QUAL].mean().reset_index(), x=STRESS, y=QUAL,
                        title=f"Average sleep quality by stress level (r = {r:.2f})", labels={QUAL: "Average " + QUAL}))

        # --- Chart 2: Sleep Duration by Occupation ---
        st.subheader("Chart 2 · Sleep Duration by Occupation")
        ct2 = st.selectbox("Chart type", ["Box Plot", "Bar", "Violin", "Strip"], key="vis_ct2")
        order = df.groupby("Occupation")[DUR].median().sort_values().index
        big = df.groupby("Occupation")[DUR].agg(["median", "count"]).query("count >= 10")["median"]
        occ_title = (f"{big.idxmin()}: lowest median sleep among groups of 10 or more" if len(big) > 1
                     else "Sleep duration by occupation")
        if ct2 == "Box Plot":
            show(px.box(df, x="Occupation", y=DUR, category_orders={"Occupation": list(order)},
                        title=occ_title, labels={DUR: "Sleep (hours)"}))
        elif ct2 == "Bar":
            show(bar_by(df, "Occupation", DUR, occ_title, "hours"))
        elif ct2 == "Violin":
            show(px.violin(df, x="Occupation", y=DUR, box=True,
                           category_orders={"Occupation": list(order)},
                           title=occ_title, labels={DUR: "Sleep (hours)"}))
        elif ct2 == "Strip":
            show(px.strip(df, x="Occupation", y=DUR, category_orders={"Occupation": list(order)},
                          title=occ_title, labels={DUR: "Sleep (hours)"}))

        # --- Chart 3: Correlation Heatmap ---
        st.subheader("Chart 3 · Correlations among main measures")
        ct3 = st.selectbox("Chart type", ["Heatmap", "Bar (top pairs)", "Scatter Matrix"], key="vis_ct3")
        corr_cols = [DUR, QUAL, STRESS, ACT, STEPS, HR]
        if ct3 == "Heatmap":
            show(px.imshow(df[corr_cols].corr(), text_auto=".2f", zmin=-1, zmax=1,
                           color_continuous_scale="RdBu_r", title="How the main measures move together"))
        elif ct3 == "Bar (top pairs)":
            corr_m = df[corr_cols].corr()
            pairs_v = corr_m.where(np.triu(np.ones(corr_m.shape, bool), 1)).stack().dropna()
            pairs_v = pairs_v.reindex(pairs_v.abs().sort_values(ascending=False).index).head(10).reset_index()
            pairs_v.columns = ["Col A", "Col B", "r"]
            pairs_v["Pair"] = pairs_v["Col A"] + " & " + pairs_v["Col B"]
            show(px.bar(pairs_v, x="Pair", y="r", title="Top 10 correlation pairs", range_y=[-1, 1]))
        elif ct3 == "Scatter Matrix":
            show(px.scatter_matrix(df, dimensions=corr_cols, color="Gender", height=700,
                                   title="Scatter matrix of main measures"))

        # --- Chart 4: Stress vs Sleep Duration by Gender ---
        st.subheader("Chart 4 · Stress vs Sleep Duration by Gender")
        ct4 = st.selectbox("Chart type", ["Scatter (faceted)", "Box Plot", "Violin", "Histogram"], key="vis_ct4")
        if ct4 == "Scatter (faceted)":
            show(px.scatter(df, x=STRESS, y=DUR, facet_col="Gender", trendline="ols",
                            title="Stress and sleep duration, by gender", labels={DUR: "Sleep (hours)"}))
        elif ct4 == "Box Plot":
            show(px.box(df, x=STRESS, y=DUR, color="Gender",
                        title="Sleep duration at each stress level, by gender", labels={DUR: "Sleep (hours)"}))
        elif ct4 == "Violin":
            show(px.violin(df, x="Gender", y=DUR, color=STRESS.replace(" ", "_") if False else "Gender",
                           box=True, points="all",
                           title="Sleep duration distribution by gender", labels={DUR: "Sleep (hours)"}))
        elif ct4 == "Histogram":
            show(px.histogram(df, x=DUR, color="Gender", facet_col="Gender", barmode="overlay",
                              title="Sleep duration distribution by gender", labels={DUR: "Sleep (hours)"}))

    elif page == PAGES[8]:
        if filtered:
            st.info("Filters are on: the numbers below describe only the selected rows.")

        INSIGHT_CHARTS = {
            1: ["Box Plot", "Scatter", "Bar", "Violin"],
            2: ["Box Plot", "Scatter", "Bar", "Violin"],
            3: ["Bar", "Box Plot", "Violin", "Pie"],
            4: ["Scatter", "Bar", "Histogram", "Box Plot"],
            5: ["Bar", "Pie", "Violin", "Box Plot"],
        }

        def build_insight_chart(i, data, chart_choice, orig_fig):
            """Return a figure for insight i based on chart_choice."""
            if i == 1:
                if chart_choice == "Box Plot":
                    return px.box(data, x=STRESS, y=QUAL, title="Sleep quality at each stress level")
                elif chart_choice == "Scatter":
                    return px.scatter(data, x=STRESS, y=QUAL, trendline="ols", opacity=.5,
                                      title="Stress vs Sleep Quality")
                elif chart_choice == "Bar":
                    return px.bar(data.groupby(STRESS)[QUAL].mean().reset_index(), x=STRESS, y=QUAL,
                                  title="Average sleep quality by stress level")
                elif chart_choice == "Violin":
                    return px.violin(data, x=STRESS, y=QUAL, box=True, title="Sleep quality distribution by stress")
            elif i == 2:
                if chart_choice == "Box Plot":
                    return px.box(data, x=STRESS, y=DUR, title="Hours of sleep at each stress level")
                elif chart_choice == "Scatter":
                    return px.scatter(data, x=STRESS, y=DUR, trendline="ols", opacity=.5,
                                      title="Stress vs Sleep Duration")
                elif chart_choice == "Bar":
                    return px.bar(data.groupby(STRESS)[DUR].mean().reset_index(), x=STRESS, y=DUR,
                                  title="Average sleep duration by stress level")
                elif chart_choice == "Violin":
                    return px.violin(data, x=STRESS, y=DUR, box=True, title="Sleep duration distribution by stress")
            elif i == 3:
                occ = data.groupby("Occupation")[DUR].agg(["mean", "count"]).query("count >= 10")
                sub = data[data.Occupation.isin(occ.index)]
                if chart_choice == "Bar":
                    return bar_by(sub, "Occupation", DUR, "Average sleep by occupation", "hours")
                elif chart_choice == "Box Plot":
                    return px.box(sub, x="Occupation", y=DUR, title="Sleep duration by occupation")
                elif chart_choice == "Violin":
                    return px.violin(sub, x="Occupation", y=DUR, box=True,
                                     title="Sleep duration distribution by occupation")
                elif chart_choice == "Pie":
                    pie_d = sub.groupby("Occupation")[DUR].mean().reset_index()
                    return px.pie(pie_d, names="Occupation", values=DUR,
                                  title="Average sleep share by occupation")
            elif i == 4:
                if chart_choice == "Scatter":
                    return px.scatter(data, x=ACT, y=QUAL, trendline="ols", title="Activity and sleep quality")
                elif chart_choice == "Bar":
                    return bar_by(data, "Steps Band", QUAL, "Average sleep quality by steps band", "1-10")
                elif chart_choice == "Histogram":
                    return px.histogram(data, x=ACT, color="Short Sleep", barmode="overlay",
                                        title="Activity distribution by sleep length")
                elif chart_choice == "Box Plot":
                    return px.box(data, x="Steps Band", y=QUAL, title="Sleep quality by steps band")
            elif i == 5:
                if chart_choice == "Bar":
                    return bar_by(data, "BMI Category", QUAL, "Sleep quality by BMI category", "1-10")
                elif chart_choice == "Pie":
                    bmi_d = data.groupby("BMI Category")[QUAL].mean().reset_index()
                    return px.pie(bmi_d, names="BMI Category", values=QUAL,
                                  title="Average sleep quality share by BMI category")
                elif chart_choice == "Violin":
                    return px.violin(data, x="BMI Category", y=QUAL, box=True,
                                     title="Sleep quality distribution by BMI category")
                elif chart_choice == "Box Plot":
                    return px.box(data, x="BMI Category", y=QUAL, points="all",
                                  title="Sleep quality by BMI category")
            return orig_fig  # fallback

        for i, (headline, fig, so_what) in enumerate(insights(df), 1):
            st.subheader(f"{i}. {headline}")
            chart_opts = INSIGHT_CHARTS.get(i, ["Default"])
            chosen = st.selectbox("Chart type", chart_opts, key=f"insight_ct_{i}")
            show(build_insight_chart(i, df, chosen, fig))
            st.write(f"**So what?** {so_what}")
            st.caption(f"How sure: {certainty(df, i, headline)}")
        if not filtered:
            st.divider()
            st.subheader("Answer to the question")
            st.success("Higher stress goes with shorter and clearly poorer sleep. Occupations differ, with salespeople "
                       "sleeping less than engineers. Physical activity has only a weak link with sleep.")
            st.markdown("**Most important factor:** stress (r = -0.90 with sleep quality).\n\n"
                        "**Recommendations to an employer's health team**\n"
                        "1. Trial a stress-reduction programme with high-stress groups and measure sleep before and after.\n"
                        "2. Offer voluntary sleep-health checks, especially where sleep is short.\n\n"
                        "**How sure?** The main stress result also holds after removing repeated records "
                        "(r = -0.88, 132 rows).")
            st.markdown("**Shows:** associations in this table. **Guess:** that lowering stress would improve sleep.\n\n"
                        "**Limitations:** synthetic data, self-rated scores, one snapshot in time, many repeated records, "
                        "very small occupation groups.\n\n"
                        "**Next steps:** collect real data over several weeks, with measured sleep and work hours.")



# ════════════════════════════════════════════════════════════════════════════
# AI ASSISTANT  —  persistent bottom panel inside the main column
# ════════════════════════════════════════════════════════════════════════════
with main:
    st.markdown("---")
    st.markdown("""
    <div style='display:flex;align-items:center;gap:10px;margin-bottom:4px;'>
      <span style='font-size:1.2rem;'>🤖</span>
      <span style='font-size:1.05rem;font-weight:700;color:#e6edf3;letter-spacing:-0.01em;'>
        AI Sleep Assistant
      </span>
      <span style='font-size:0.72rem;color:#484f58;padding:2px 8px;background:#161b22;
                   border:1px solid #21262d;border-radius:999px;margin-left:4px;'>
        Powered by Groq
      </span>
    </div>
    <p style='color:#6e7681;font-size:0.82rem;margin:0 0 12px;'>
      Ask anything about sleep, the dataset, the charts, or the analysis.
      Your API key is used only for this session and never stored.
    </p>
    """, unsafe_allow_html=True)

    # ── API key input ────────────────────────────────────────────────────────
    with st.expander("🔑  Enter your Groq API key to enable the assistant", expanded="groq_key" not in st.session_state):
        typed_key = st.text_input(
            "Groq API key",
            type="password",
            placeholder="gsk_••••••••••••••••••••••••••••••••••••••••••••••••••••",
            help="Get a free key at https://console.groq.com — keys start with gsk_",
            label_visibility="collapsed",
        )
        col_save, col_clear = st.columns([2, 1])
        if col_save.button("Save key & enable chat", type="primary", use_container_width=True):
            if typed_key.strip().startswith("gsk_"):
                st.session_state["groq_key"] = typed_key.strip()
                st.success("✓ Key saved — start chatting below!")
                st.rerun()
            else:
                st.error("That doesn't look like a Groq key (should start with gsk_). "
                         "Get one free at https://console.groq.com")
        if col_clear.button("Clear key", use_container_width=True):
            st.session_state.pop("groq_key", None)
            st.session_state.pop("chat_history", None)
            st.rerun()
        st.caption("Your key is stored only in this browser session and is never sent anywhere except directly to Groq.")

    # ── Chat UI  (only shown when key is saved) ──────────────────────────────
    if "groq_key" in st.session_state:

        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = []

        # Build a compact dataset context for the system prompt
        _ctx_lines = [
            f"Dataset: {len(full)} rows, columns: {', '.join(full.columns.tolist())}.",
            f"Key stats — Avg sleep: {full[DUR].mean():.2f}h, Avg quality: {full[QUAL].mean():.2f}/10, "
            f"Avg stress: {full[STRESS].mean():.2f}/10, Avg steps: {full[STEPS].mean():,.0f}.",
            f"Stress–quality correlation: r={full[STRESS].corr(full[QUAL]):.2f}.",
            f"Sleep disorders present: {full['Sleep Disorder'].value_counts().to_dict()}.",
            f"Occupations: {sorted(full['Occupation'].unique().tolist())}.",
            "Data is synthetic (Kaggle teaching dataset). All findings are associations, not causal proof.",
        ]
        _SYSTEM_PROMPT = (
            "You are a helpful, concise data analysis assistant for a sleep and lifestyle study app (P30). "
            "You have access to the following dataset context:\n"
            + "\n".join(_ctx_lines)
            + "\n\nAnswer questions clearly and concisely. When relevant, relate answers to the dataset. "
            "If asked something outside your knowledge, say so honestly. "
            "Format numbers to 2 decimal places. Keep responses under 200 words unless a longer answer is clearly needed."
        )

        # Render chat history
        chat_container = st.container()
        with chat_container:
            for msg in st.session_state["chat_history"]:
                role = msg["role"]
                content = msg["content"]
                if role == "user":
                    st.markdown(f"""
                    <div style='display:flex;justify-content:flex-end;margin:6px 0;'>
                      <div style='background:#1f2f4a;border:1px solid #1f6feb44;border-radius:12px 12px 2px 12px;
                                  padding:10px 14px;max-width:78%;font-size:0.875rem;color:#c9d1d9;line-height:1.6;'>
                        {content}
                      </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style='display:flex;justify-content:flex-start;margin:6px 0;'>
                      <div style='background:#161b22;border:1px solid #21262d;border-radius:12px 12px 12px 2px;
                                  padding:10px 14px;max-width:82%;font-size:0.875rem;color:#c9d1d9;line-height:1.6;'>
                        <span style='font-size:0.68rem;font-weight:700;letter-spacing:.1em;
                                     text-transform:uppercase;color:#1f6feb;display:block;margin-bottom:4px;'>
                          AI Assistant
                        </span>
                        {content}
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

        # Input row
        with st.form("ai_chat_form", clear_on_submit=True):
            inp_col, btn_col = st.columns([6, 1])
            user_input = inp_col.text_input(
                "Ask a question",
                placeholder="e.g. Which occupation sleeps the least? What does r = -0.90 mean?",
                label_visibility="collapsed",
            )
            send = btn_col.form_submit_button("Send ↑", use_container_width=True)

        # Suggested starter questions as pills
        if not st.session_state["chat_history"]:
            st.markdown("""
            <div style='margin:8px 0 4px;'>
              <span style='font-size:0.72rem;color:#484f58;letter-spacing:.1em;text-transform:uppercase;
                           font-weight:700;'>Try asking</span>
            </div>
            """, unsafe_allow_html=True)
            suggestions = [
                "Which occupation sleeps the least?",
                "What does r = -0.90 between stress and sleep quality mean?",
                "How many people have insomnia in this dataset?",
                "What is the average sleep duration for people with high stress?",
                "Explain what sleep quality score of 7.5 means.",
            ]
            pill_cols = st.columns(len(suggestions))
            for col, suggestion in zip(pill_cols, suggestions):
                if col.button(suggestion, key=f"sugg_{suggestion[:20]}", use_container_width=True):
                    st.session_state["_pending_question"] = suggestion
                    st.rerun()

        # Handle pending question from suggestion pill
        if "_pending_question" in st.session_state:
            user_input = st.session_state.pop("_pending_question")
            send = True

        # Process send
        if send and user_input and user_input.strip():
            question = user_input.strip()
            st.session_state["chat_history"].append({"role": "user", "content": question})

            with st.spinner("Thinking…"):
                try:
                    client = _groq.Groq(api_key=st.session_state["groq_key"])
                    messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
                    # Include last 6 turns for context (keep token cost low)
                    for m in st.session_state["chat_history"][-6:]:
                        messages.append({"role": m["role"], "content": m["content"]})
                    response = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=messages,
                        max_tokens=400,
                        temperature=0.4,
                    )
                    answer = response.choices[0].message.content.strip()
                except _groq.AuthenticationError:
                    answer = "⚠️ Invalid API key. Please check your Groq key and try again."
                except _groq.RateLimitError:
                    answer = "⚠️ Groq rate limit reached. Please wait a moment and try again."
                except Exception as exc:
                    answer = f"⚠️ Error: {exc}"

            st.session_state["chat_history"].append({"role": "assistant", "content": answer})
            st.rerun()

        # Clear conversation button
        if st.session_state["chat_history"]:
            if st.button("🗑 Clear conversation", key="clear_chat"):
                st.session_state["chat_history"] = []
                st.rerun()

    else:
        st.markdown("""
        <div style='background:#161b22;border:1px solid #21262d;border-radius:8px;
                    padding:16px 20px;text-align:center;'>
          <span style='font-size:1.5rem;'>🔑</span><br>
          <span style='font-size:0.875rem;color:#6e7681;'>
            Enter your Groq API key above to start chatting.
            It's free — sign up at
            <a href='https://console.groq.com' style='color:#58a6ff;'>console.groq.com</a>.
          </span>
        </div>
        """, unsafe_allow_html=True)
