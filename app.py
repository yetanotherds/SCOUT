"""
app.py  —  SCOUT Concepts & VIX Forecast Dashboard
==================================================
An interactive proof-of-value app for the JAIS revision. It presents:

  (1) VIX and window-averaged forecasts over time — actual VIX across the chosen
      window with each selected model's forecast averaged over a decision window
      (D1-D4, D5-D9 week-ahead, or D10-D14) overlaid: SCOUT in blue, the
      unsupervised topic models and GDCM in pink, EPU-only brown, the no-text
      baseline grey. Market-stress incidents are marked.
  (2) SCOUT concepts (primary interpretability) — for a chosen evaluation vintage
      (concepts frozen on 2018..E-2, applied to eval year E), the model's learned
      personal-finance concepts, which topics' share-of-voice rises or falls ahead
      of market uncertainty (correlation with the forward VIX window SCOUT is
      guided on), how the concept mix moves through the year, and exemplars.
  (3) Household worry themes (supporting analysis, at the bottom) — the 7 a-priori
      household-worry themes, a model-independent corroboration of the SCOUT reading.

The learned SCOUT concepts are the paper's primary interpretability channel; the
worry themes are kept as an independent cross-check. Numbers come from the R3
separated-protocol run (export_R3), eval years 2020-2026, K=20 concepts.

Run (the base conda env has streamlit 1.54 + plotly + pyarrow):
    conda activate base
    streamlit run app.py

Data (all precomputed, read-only; rebuilt from export_R3 into ./data):
    data/forecasts/<method>__<arch>.parquet   (ds, cutoff, yhat, y; h = ds - cutoff)
    data/concepts/stats_<E>.parquet           (date, concept_0..19, vix_t5..t9)
    data/concepts/text_<E>.parquet            (text, concept_0..19)
    data/worry_themes/daily_theme_shares.csv  (+ t2r_events, theme_exemplars)
"""
import os
import glob
import re
import math
from collections import Counter
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── paths (self-contained bundle: everything lives under ./data) ──────────────
BASE        = os.path.dirname(os.path.abspath(__file__))
DATA        = os.path.join(BASE, "data")
WT_DIR      = os.path.join(DATA, "worry_themes")
DAILY_PATH  = os.path.join(WT_DIR, "daily_theme_shares.csv")
EXEMP_PATH  = os.path.join(WT_DIR, "theme_exemplars.md")
EVENT_PATH  = os.path.join(WT_DIR, "t2r_events.csv")
CONCEPT_DIR = os.path.join(DATA, "concepts")     # stats_<year>.parquet + text_<year>.parquet
FC_DIR      = os.path.join(DATA, "forecasts")     # <method>__<arch>.parquet

# ── SCOUT concept metadata ───────────────────────────────────────────────────
# Concepts are re-learned per vintage, so a concept index is meaningful only within
# its own vintage. Under the separated protocol each vintage is identified by its
# evaluation year E: concepts are frozen on 2018..E-2 and applied forward, and the
# event dropdown drives which vintage is shown. Evaluation years run 2020-2026.
CONCEPT_YEARS = list(range(2020, 2027))
DEFAULT_CONCEPT_YEAR = 2022          # a clear stress-year vintage (COVID / Ukraine)
N_CONCEPTS = 20

# Concepts are re-learned per vintage, so a raw concept index carries no fixed
# meaning. Rather than a hand-curated per-year index map, we name each concept by
# matching its top TF-IDF keywords to a stable set of personal-finance topics
# (THEME_RULES below, applied in curate()/build_labels). This gives a human-readable
# name that is CONSISTENT across evaluation years: the same topic (e.g. bonds/CDs/
# HYSA) gets the same label every year, instead of whatever its top two keywords
# happened to be. A concept matching no theme keeps a two-keyword fallback label.
THEME_RULES = [
    ("Recession & downturn",        "downturn recession crash inflation recover bubble worst concern drop duration treasuries"),
    ("Investing & markets",         "invest investing market equities stocks portfolio voo vti vtsax dca etfs brokerage gains returns allocation shares margin growth target blended"),
    ("Bonds & savings yield",       "bonds bond yield hysa treasury cds taxable apy usfr spaxx piggy liquid"),
    ("Housing & mortgages",         "mortgage refinance refi pmi hoa condo closing downpayment escrow property houses homes arm fha appraisal realtor equity recast land"),
    ("Renting",                     "renting rent apartment lease bedroom rental tenant"),
    ("Taxes",                       "tax irs turbotax filing file withholding withhold refund cpa deduction deductions agi mfj fica quarterly freetaxusa block accountant stimulus"),
    ("Retirement accounts",         "roth ira rollover backdoor rmd rmds pension annuity distribution conversion conversions contribution contribute contributions match vesting solo magi traditional deferred retire retirement"),
    ("Benefits & Social Security",  "pia gpo wep ssa fra benefits disability unemployment unemployed cobra application appeal irmaa claiming entitlement"),
    ("Jobs & pay",                  "job jobs career pto raise raises compensation comp boss bonus counter interview quit internship remote gig hustle employer wage salary laid role negotiating startup retention"),
    ("Banking & savings",           "bank banks ally chase wells fargo schwab fidelity marcus sofi apy atm deposit checking debit overdraft zelle ach fdic insured cma wealthfront varo union branch transactions banking wallet"),
    ("Credit & lending",            "score utilization fico lender lenders cosigner signer approved denied financing loan forgiveness forbearance accruing refinancing statement cibc"),
    ("Debt & bankruptcy",           "debt debts bankruptcy chapter collections collection consolidation snowball payday owe owed settle"),
    ("Credit-card rewards",         "rewards points cashback amex citi sapphire costco preferred tiers perks promo blue verizon category"),
    ("Car buying",                  "car cars truck vehicle honda toyota subaru dealer dealership miles mileage warranty msrp drive reliable hybrid newer suv"),
    ("Insurance & health",          "insurance premium premiums deductible hdhp hsa aca medicare medicaid coverage policy policies geico dental umbrella network farm"),
    ("Student loans & education",   "student loans college tuition school fafsa pslf degree semester scholarships aid utma custodial kids child kid university classes education schools"),
    ("Estate & family",             "estate trust trusts inheritance probate beneficiary attorney mom dad father mother divorce married marriage wedding husband partner relationship gift death die passed brother fianc"),
    ("Everyday essentials",         "utilities gas food groceries rent necessities internet household eating tight paycheck paychecks survive homeless uber doordash plasma restaurant"),
    ("Budgeting & lifestyle",       "budget budgeting ynab spending frugal lifestyle vacation goals travel entertainment hcol subscription"),
    ("Financial advisors",          "advisor advisors fiduciary planner cfp cfps aum personalfinance wiki subreddit reddit sub"),
    ("Scams & disputes",            "scam fraud dispute complaint chargeback refunded ripped buyer timeshare bureau claims claim"),
]
THEME_SETS = [(name, set(sig.split())) for name, sig in THEME_RULES]
# Stopwords for TF-IDF concept-keyword derivation.
CONCEPT_STOP = set((
    "the a an to of and or in on for with i you it is are was be been being have has "
    "had do does did not no if but as at by from about into out up down so than then "
    "just get got go going make made money need want really like know think im ive "
    "dont doesnt cant youre theyre thats what which who when where how much many more "
    "most some any all other also because here there their his her she he will would "
    "could should can pay paying account year years month months time back way take "
    "even still lot my your our we they them this that these those "
    # forum / URL scraping boilerplate (e.g. Bogleheads 'viewtopic.php' links)
    "viewtopic php http https www com html htm org net url href aspx index "
    "forum thread post reply quote edit"
).split())

# Diverging polarity for the concept–VIX correlation: warm = share rises with
# uncertainty (protection/planning), cool = share falls (discretionary). Sign is
# also carried by bar direction and the value label, so colour is never the only cue.
CORR_POS = "#D55E00"   # vermillion  (rises with VIX)
CORR_NEG = "#0072B2"   # blue        (falls with VIX)
CORR_MID = "#BBBBBB"   # neutral grey near zero
# Categorical palette for the concept share-of-voice lines (Okabe-Ito, CVD-safe).
CONCEPT_LINE_PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
                        "#E69F00", "#56B4E9", "#661100", "#117733"]

# ── worry-theme metadata (supporting analysis) ───────────────────────────────
THEMES = ["recession_fear", "job_security", "sell_off", "inflation_costs",
          "debt_stress", "housing_worry", "emergency_savings"]
LABEL = {
    "recession_fear": "Recession fear", "job_security": "Job security",
    "sell_off": "Sell-off urge", "inflation_costs": "Inflation / costs",
    "debt_stress": "Debt stress", "housing_worry": "Housing",
    "emergency_savings": "Emergency savings",
}
THEME_COLOR = {
    "recession_fear": "#D55E00", "job_security": "#E69F00",
    "sell_off": "#CC79A7", "inflation_costs": "#0072B2",
    "debt_stress": "#009E73", "housing_worry": "#56B4E9",
    "emergency_savings": "#999999",
}
VIX_COLOR = "#111111"

# ── forecast methods (uniform schema: unique_id, ds, cutoff, yhat, y) ─────────
# The lineup mirrors the paper's Table 4/5: SCOUT and SCOUT+EPU (our method), the
# unsupervised topic models TextualFactors and BERTopic, the guided-generative
# GDCM, news-based EPU alone, and the no-text baseline, all at K=20 concepts.
# Forecasts are reported over three decision windows rather than a single horizon.
WINDOWS = {"D1 to D4": (1, 4), "D5 to D9 (week ahead)": (5, 9), "D10 to D14": (10, 14)}
METHODS = ["scout", "scout_epu", "textfactors", "berttopic", "gdcm_tuned",
           "epu", "base"]
# one consolidated file per (method, arch): data/forecasts/<method>__<arch>.parquet,
# columns ds, cutoff, yhat, y.
FC_NAME = {
    "scout": "SCOUT", "scout_epu": "SCOUT+EPU",
    "textfactors": "TextualFactors", "berttopic": "BERTopic",
    "gdcm_tuned": "GDCM", "epu": "EPU only (no text)",
    "base": "No-text baseline",
}
FC_COLOR = {
    "scout": "#08519C", "scout_epu": "#3182BD",               # blues (our method)
    "textfactors": "#C51B8A", "berttopic": "#F768A1",          # pink (unsupervised)
    "gdcm_tuned": "#FA9FB5",                                   # pink (guided-generative)
    "epu": "#B15928",                                         # brown (EPU only, no text)
    "base": "#7F7F7F",                                        # grey (baseline)
}
FC_DASH = {
    "scout": "dash", "scout_epu": "longdashdot",
    "textfactors": "dot", "berttopic": "dashdot", "gdcm_tuned": "longdash",
    "epu": "dot", "base": "solid",
}

st.set_page_config(page_title="SCOUT — Concepts & VIX Forecast",
                   page_icon="📈", layout="wide")


# ══════════════════════════════════════════════════════════════════════════════
#  LOADERS
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_daily():
    df = pd.read_csv(DAILY_PATH, parse_dates=["ds"]).sort_values("ds").reset_index(drop=True)
    hard = df[[f"{t}_hard" for t in THEMES]].clip(lower=0)
    tot = hard.sum(axis=1).replace(0, np.nan)
    for t in THEMES:
        df[f"{t}_mix"] = (df[f"{t}_hard"] / tot).fillna(0.0)
    return df


@st.cache_data(show_spinner=False)
def load_events():
    if not os.path.exists(EVENT_PATH):
        return pd.DataFrame(columns=["t0", "incident"])
    e = pd.read_csv(EVENT_PATH, parse_dates=["t0"])
    m = ((e.get("no_vix_event", False) == False) &
         (e.get("manually_excluded", False) == False) &
         (e["t0"] >= "2019-01-01") & (e["t0"] <= "2026-07-09"))
    return e.loc[m, ["t0", "incident"]].sort_values("t0").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_exemplars():
    if not os.path.exists(EXEMP_PATH):
        return ""
    with open(EXEMP_PATH, encoding="utf-8") as fh:
        return fh.read()


def _stats_pq(year):
    return os.path.join(CONCEPT_DIR, f"stats_{year}.parquet")


def _text_pq(year):
    return os.path.join(CONCEPT_DIR, f"text_{year}.parquet")


@st.cache_data(show_spinner=True)
def concept_stats(year):
    """Per-concept forward-VIX correlation, share-of-voice, and daily share series.
    Correlates each concept's daily share against SCOUT's own guidance target,
    mean(VIX[t+5..t+9]) centred at t+7 (02_scout_train.py), i.e. what a topic's
    prevalence anticipates about future VIX."""
    ccols = [f"concept_{i}" for i in range(N_CONCEPTS)]
    fwd = [f"vix_t{k}" for k in range(5, 10)]
    df = pd.read_parquet(_stats_pq(year), columns=["date"] + ccols + fwd)
    df["date"] = pd.to_datetime(df["date"])
    df["vix_fwd"] = df[fwd].mean(axis=1)
    daily = df.groupby("date")[ccols + ["vix_fwd"]].mean().reset_index()
    corr = {i: float(daily[f"concept_{i}"].corr(daily["vix_fwd"])) for i in range(N_CONCEPTS)}
    share = {i: float(df[f"concept_{i}"].mean()) for i in range(N_CONCEPTS)}
    daily = daily.rename(columns={f"concept_{i}": f"share_{i}" for i in range(N_CONCEPTS)})
    return daily, corr, share


@st.cache_data(show_spinner=True)
def concept_text(year, topn=12, n_ex=3):
    """Derive per-concept keywords (TF-IDF over the year's 20 concepts) and a few
    exemplar sentences, straight from the parquet, so every year is described the
    same way regardless of which keyword files were exported."""
    ccols = [f"concept_{i}" for i in range(N_CONCEPTS)]
    df = pd.read_parquet(_text_pq(year), columns=["text"] + ccols)
    assign = df[ccols].values.argmax(1)
    toks = df["text"].fillna("").str.lower().str.findall(r"[a-z]{3,}")
    per = [Counter() for _ in range(N_CONCEPTS)]
    ex = [[] for _ in range(N_CONCEPTS)]
    for c, t, raw in zip(assign, toks, df["text"]):
        for w in t:
            if w not in CONCEPT_STOP:
                per[c][w] += 1
        if len(ex[c]) < n_ex and isinstance(raw, str) and 60 <= len(raw) <= 320:
            ex[c].append(raw.strip())
    dfreq = Counter()
    for i in range(N_CONCEPTS):
        for w, ct in per[i].items():
            if ct >= 5:
                dfreq[w] += 1
    kw = {}
    for i in range(N_CONCEPTS):
        tot = sum(per[i].values()) or 1
        sc = [(w, (per[i][w] / tot) * math.log(N_CONCEPTS / (dfreq[w] or 1)))
              for w in per[i] if per[i][w] >= 5]
        sc.sort(key=lambda x: -x[1])
        kw[i] = [w for w, _ in sc[:topn]]
    return kw, ex


def _kw_label(words):
    return " / ".join(w.title() for w in words[:2]) if words else "Misc"


def curate(kw):
    """Map a concept's top keywords to a stable topic name via THEME_RULES, so the
    same topic carries the same label across evaluation years. The score rewards
    theme keywords that appear high in the concept's keyword list; a concept that
    matches no theme falls back to a two-keyword label."""
    best, best_score = None, 0.0
    for name, sig in THEME_SETS:
        s = sum((10 - r) for r, w in enumerate(kw[:10]) if w in sig)
        if s > best_score:
            best_score, best = s, name
    return best if best else _kw_label(kw)


def build_labels(year, kw):
    """Curated topic name per concept (THEME_RULES). Duplicated names within a
    year are disambiguated by a leading keyword."""
    names = {i: curate(kw[i]) for i in range(N_CONCEPTS)}
    seen = {}
    for i in range(N_CONCEPTS):
        seen.setdefault(names[i], []).append(i)
    for nm, idxs in seen.items():
        if len(idxs) > 1:
            for i in idxs:
                names[i] = f"{nm} ({kw[i][0] if kw[i] else i})"
    return names


def load_concepts(year):
    """Assemble concept diagnostics + consistent labels for an evaluation vintage.
    Labels come from THEME_RULES (build_labels), so the same topic carries the same
    name across years; the raw top keywords remain available for inspection."""
    daily, corr, share = concept_stats(year)
    kw, ex = concept_text(year)
    label = build_labels(year, kw)
    return {"daily": daily, "corr": corr, "share": share,
            "label": label, "keywords": kw, "examples": ex}


@st.cache_data(show_spinner=False)
def load_forecasts():
    """Load D1-D14 forecasts keyed by (method, arch) -> DataFrame[ds, cutoff, yhat, y, h]."""
    out = {}
    for method in METHODS:
        for arch in ("NBEATSx", "NHITS"):
            path = os.path.join(FC_DIR, f"{method}__{arch}.parquet")
            if not os.path.exists(path):
                continue
            df = pd.read_parquet(path)
            df["ds"] = pd.to_datetime(df["ds"])
            df["cutoff"] = pd.to_datetime(df["cutoff"])
            df["h"] = (df["ds"] - df["cutoff"]).dt.days
            out[(method, arch)] = df.sort_values(["cutoff", "ds"]).reset_index(drop=True)
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
st.sidebar.title("⚙️  Controls")
arch = st.sidebar.radio("Forecaster", ["NBEATSx", "NHITS"], index=0,
                        help="Both are reported; NBEATSx is the stronger base.")
window_lbl = st.sidebar.selectbox(
    "Forecast window", list(WINDOWS), index=1,
    help="Forecasts are averaged over each decision window (as in the paper's "
         "Table 4): short term (D1-D4), the week ahead (D5-D9), or two weeks "
         "ahead (D10-D14).")
# The SCOUT concept model shown is driven entirely by the event dropdown in the
# main panel (resolved below, once events are loaded), not a separate control.
show_events = st.sidebar.checkbox("Mark market-stress incidents", value=True)
show_fc_overlay = st.sidebar.checkbox("Overlay forecasts", value=True)
overlay_methods = st.sidebar.multiselect(
    "Methods to overlay", METHODS,
    default=METHODS,
    format_func=lambda m: FC_NAME[m], disabled=not show_fc_overlay,
    help="Which models' window-averaged VIX forecasts to draw. SCOUT is blue, the "
         "unsupervised topic models and GDCM pink, EPU-only (no text) brown, the "
         "no-text baseline grey.")
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**What you are seeing**\n\n"
    "The dark line is VIX over time; dashed lines are the selected models' "
    "day-ahead VIX forecasts. Below, SCOUT's own learned personal-finance concepts "
    "show which household-money topics rise or fall as market uncertainty builds. "
    "The household worry themes at the bottom are an independent cross-check.\n\n"
    "Data: Reddit r/personalfinance, StackExchange Personal Finance, Bogleheads."
)

# ══════════════════════════════════════════════════════════════════════════════
#  LOAD
# ══════════════════════════════════════════════════════════════════════════════
daily = load_daily()
events = load_events()
forecasts = load_forecasts()

dmin, dmax = daily["ds"].min().date(), daily["ds"].max().date()

st.title("📈  SCOUT — VIX Forecasts and Concepts from Personal-Finance Forums")
st.markdown(
    "SCOUT turns personal-finance-forum discourse into short-horizon VIX forecasts "
    "and, because its concepts are interpretable, names the signal it forecasts. "
    "The chart tracks VIX with the day-ahead forecasts overlaid and market-stress "
    "incidents marked; the section below reads the uncertainty signal off SCOUT's "
    "own learned concepts."
)

# ── jump-to-incident (snaps the window + as-of date to a chosen event) ─────────
FREE = "— free explore —"
PAD = 30
inc_labels = [f"{r.t0:%Y-%m-%d} · {r.incident}" for r in events.itertuples()]


def _frame_event(ev):
    lo = max(dmin, (pd.Timestamp(ev) - pd.Timedelta(days=PAD)).date())
    hi = min(dmax, (pd.Timestamp(ev) + pd.Timedelta(days=PAD)).date())
    return lo, hi


def _snap_to_incident():
    pick = st.session_state.get("incident_pick", FREE)
    if pick == FREE:
        return
    ev = pd.Timestamp(pick.split(" · ")[0]).date()
    st.session_state.win_range = _frame_event(ev)
    st.session_state.asof_date = ev
    # drive the SCOUT concept model to the event's training year
    st.session_state.concept_year_sel = min(max(ev.year, CONCEPT_YEARS[0]), CONCEPT_YEARS[-1])


default_idx = len(inc_labels) if inc_labels else 0
if "win_range" not in st.session_state and inc_labels:
    _ev0 = events["t0"].max().date()
    st.session_state.win_range = _frame_event(_ev0)
    st.session_state.asof_date = _ev0
    # first load: default the concept model to the default event's year too, so the
    # concept section is consistent with the rest of the page (2026 events -> 2025)
    st.session_state.concept_year_sel = min(max(_ev0.year, CONCEPT_YEARS[0]), CONCEPT_YEARS[-1])
if "concept_year_sel" not in st.session_state:
    st.session_state.concept_year_sel = DEFAULT_CONCEPT_YEAR

st.selectbox(
    "Jump to a market-stress incident",
    [FREE] + inc_labels, index=default_idx, key="incident_pick",
    on_change=_snap_to_incident,
    help="Snaps the time window and the forecast 'as-of' date to the event; "
         "switch to free explore to drag freely.")

# concept model follows the selected event (clamped to years with a forward-VIX target)
concept_year = int(min(max(st.session_state.concept_year_sel,
                           CONCEPT_YEARS[0]), CONCEPT_YEARS[-1]))
concepts = load_concepts(concept_year)

# ── as-of / window controls ───────────────────────────────────────────────────
c_l, c_r = st.columns([3, 2])
with c_l:
    win = st.slider("Time window", min_value=dmin, max_value=dmax,
                    value=(pd.Timestamp("2019-06-01").date(), dmax),
                    format="MMM YYYY", key="win_range")
if "asof_date" in st.session_state:
    st.session_state.asof_date = min(max(st.session_state.asof_date, win[0]), win[1])
with c_r:
    as_of = st.slider("Forecast 'as-of' date", min_value=win[0], max_value=win[1],
                      value=win[1], format="MMM DD, YYYY", key="asof_date",
                      help="SCOUT forecasts VIX for the next 14 days from here.")

w0, w1 = pd.Timestamp(win[0]), pd.Timestamp(win[1])
as_of_ts = pd.Timestamp(as_of)
dwin = daily[(daily["ds"] >= w0) & (daily["ds"] <= w1)]

# ── metric row ─────────────────────────────────────────────────────────────────
row_asof = daily.iloc[(daily["ds"] - as_of_ts).abs().argmin()]
strongest_up = max(concepts["corr"], key=lambda i: concepts["corr"][i])
strongest_dn = min(concepts["corr"], key=lambda i: concepts["corr"][i])
m1, m2, m3, m4 = st.columns(4)
m1.metric("As-of date", as_of_ts.date().isoformat())
m2.metric("VIX (as-of)", f"{row_asof['vix']:.1f}")
m3.metric(f"Rises most with VIX ({concept_year})", concepts["label"][strongest_up],
          f"r = {concepts['corr'][strongest_up]:+.2f}")
m4.metric(f"Falls most with VIX ({concept_year})", concepts["label"][strongest_dn],
          f"r = {concepts['corr'][strongest_dn]:+.2f}")

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
#  PANEL 1 — VIX OVER TIME WITH SCOUT FORECASTS OVERLAID
# ══════════════════════════════════════════════════════════════════════════════
st.subheader(f"VIX and window-averaged forecasts over time ({window_lbl})")

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=dwin["ds"], y=dwin["vix"], name="VIX",
    mode="lines", line=dict(color=VIX_COLOR, width=1.8),
    hovertemplate="%{x|%b %d %Y}  VIX=%{y:.1f}<extra></extra>"))

if show_fc_overlay:
    lo, hi = WINDOWS[window_lbl]
    center = int(round((lo + hi) / 2))
    wtag = window_lbl.split(" (")[0]
    for method in [m for m in METHODS if m in overlay_methods]:
        mk = (method, arch)
        if mk not in forecasts:
            continue
        sub = forecasts[mk]
        sub = sub[(sub["h"] >= lo) & (sub["h"] <= hi)]
        if sub.empty:
            continue
        g = sub.groupby("cutoff", as_index=False).agg(yhat=("yhat", "mean"))
        g["x"] = g["cutoff"] + pd.Timedelta(days=center)
        g = g[(g["x"] >= w0) & (g["x"] <= w1)].sort_values("x")
        if g.empty:
            continue
        fig.add_trace(go.Scatter(
            x=g["x"], y=g["yhat"], name=f"{FC_NAME[method]} ({wtag})",
            mode="lines+markers", marker=dict(size=4),
            line=dict(color=FC_COLOR[method], width=2, dash=FC_DASH[method]),
            hovertemplate="%{x|%b %d %Y}  " + FC_NAME[method] + "=%{y:.1f}<extra></extra>"))

if show_events:
    for _, ev in events[(events.t0 >= w0) & (events.t0 <= w1)].iterrows():
        fig.add_vline(x=ev["t0"], line_width=1, line_dash="dot",
                      line_color="rgba(80,80,80,0.55)")
        fig.add_annotation(x=ev["t0"], y=1.0, yref="paper", showarrow=False,
                           text=ev["incident"].split("(")[0].strip()[:22],
                           textangle=-90, xanchor="left", yanchor="top",
                           font=dict(size=8, color="rgba(60,60,60,0.8)"))

fig.add_vline(x=as_of_ts, line_width=2, line_color="#D55E00")
fig.add_annotation(x=as_of_ts, y=1.0, yref="paper", text="as-of", showarrow=False,
                   xanchor="left", yanchor="bottom", font=dict(size=11, color="#D55E00"))
fig.update_layout(
    height=480, margin=dict(l=50, r=30, t=30, b=40),
    yaxis=dict(title="VIX"),
    xaxis=dict(title="Date", rangeslider=dict(visible=True), type="date"),
    showlegend=True, legend=dict(orientation="h", y=-0.30, x=0, title_text="Series"),
    hovermode="x unified")
st.plotly_chart(fig, width='stretch')
_ov = (f"Coloured lines are each model's forecast averaged over the {window_lbl} "
       "window, plotted at the window's midpoint: SCOUT blue, the unsupervised topic "
       "models and GDCM pink, EPU-only (no text) brown, the no-text baseline grey "
       "solid. " if show_fc_overlay else "")
st.caption(_ov + "Dotted verticals are market-stress incidents; drag the slider "
           "under the chart to zoom.")

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
#  PANEL 2 — SCOUT CONCEPTS: WHICH TOPICS ANTICIPATE UNCERTAINTY
# ══════════════════════════════════════════════════════════════════════════════
st.header("SCOUT concepts: reading uncertainty off the model's own topics")
st.markdown(
    f"SCOUT's concepts are hard-assigned, nameable personal-finance topics for the "
    f"**{concept_year}** evaluation vintage (concepts frozen on 2018 to {concept_year - 2} "
    f"and applied forward), following the event selected above. Each concept is trained "
    "so its daily share-of-voice tracks a forward VIX window; the correlation below "
    "says what a topic's prevalence anticipates. Protection and planning topics (taxes, "
    "retirement, jobs, investing) rise with uncertainty; discretionary topics "
    "(car-buying, credit spending) fade.")

# ── concept–VIX correlation (diverging bar, Table 7) ──────────────────────────
order = sorted(range(N_CONCEPTS), key=lambda i: concepts["corr"][i])   # neg → pos
corr_vals = [concepts["corr"][i] for i in order]
corr_lbls = [concepts["label"][i] for i in order]
corr_kw = ["; ".join(concepts["keywords"][i][:3]) for i in order]


def _corr_color(v):
    if v >= 0.05:
        return CORR_POS
    if v <= -0.05:
        return CORR_NEG
    return CORR_MID


cbar = go.Figure(go.Bar(
    x=corr_vals, y=corr_lbls, orientation="h",
    marker_color=[_corr_color(v) for v in corr_vals],
    text=[f"{v:+.2f}" for v in corr_vals], textposition="outside",
    customdata=corr_kw,
    hovertemplate="<b>%{y}</b><br>corr with VIX = %{x:+.2f}"
                  "<br>keywords: %{customdata}<extra></extra>"))
cbar.update_layout(
    height=560, margin=dict(l=10, r=30, t=10, b=40),
    xaxis=dict(title="Correlation of daily share-of-voice with forward VIX (t+5..t+9, ~1 week ahead)",
               zeroline=True, zerolinewidth=1.5, zerolinecolor="#888"),
    yaxis=dict(title=""), bargap=0.25)
st.plotly_chart(cbar, width='stretch')
st.caption(f"Concept share-of-voice vs. the forward VIX window SCOUT is guided on "
           f"(mean of VIX t+5..t+9, centred at t+7), {concept_year} evaluation vintage. "
           "Warm bars are topics whose forum attention rises about a week before "
           "uncertainty climbs; cool bars fall. Hover for each concept's keywords.")

# ── concept share-of-voice over the training year (single-scale lines) ────────
st.subheader(f"How the concept mix moves through {concept_year}")
cdaily = concepts["daily"].copy()
cdaily = cdaily.set_index("date").sort_index()
weekly = cdaily.resample("W").mean()
top_by_mag = sorted(range(N_CONCEPTS), key=lambda i: -abs(concepts["corr"][i]))[:6]

lfig = go.Figure()
for k, i in enumerate(sorted(top_by_mag, key=lambda i: -concepts["corr"][i])):
    lfig.add_trace(go.Scatter(
        x=weekly.index, y=weekly[f"share_{i}"] * 100,
        name=f"{concepts['label'][i]} ({concepts['corr'][i]:+.2f})",
        mode="lines", line=dict(color=CONCEPT_LINE_PALETTE[k % len(CONCEPT_LINE_PALETTE)], width=2),
        hovertemplate="%{x|%b %d %Y}  " + concepts["label"][i] +
                      " = %{y:.1f}% of voice<extra></extra>"))
yr0, yr1 = pd.Timestamp(f"{concept_year}-01-01"), pd.Timestamp(f"{concept_year}-12-31")
if show_events:
    for _, ev in events[(events.t0 >= yr0) & (events.t0 <= yr1)].iterrows():
        lfig.add_vline(x=ev["t0"], line_width=1, line_dash="dot",
                       line_color="rgba(80,80,80,0.55)")
        lfig.add_annotation(x=ev["t0"], y=1.0, yref="paper", showarrow=False,
                            text=ev["incident"].split("(")[0].strip()[:20],
                            textangle=-90, xanchor="left", yanchor="top",
                            font=dict(size=8, color="rgba(60,60,60,0.8)"))
lfig.update_layout(
    height=380, margin=dict(l=50, r=30, t=20, b=40),
    yaxis=dict(title="Share of voice (%)"),
    xaxis=dict(title="Date", range=[yr0, yr1], type="date"),
    showlegend=True, legend=dict(orientation="h", y=-0.28, x=0, title_text="Concept (corr)"),
    hovermode="x unified")
st.plotly_chart(lfig, width='stretch')
st.caption("Weekly share-of-voice of the six concepts with the strongest VIX "
           "correlation (sign in the legend). Dotted verticals mark market-stress "
           "incidents within the training year, where the mix visibly shifts.")

# ── concept exemplars ─────────────────────────────────────────────────────────
with st.expander(f"Representative sentences per SCOUT concept ({concept_year})"):
    for i in sorted(range(N_CONCEPTS), key=lambda i: -abs(concepts["corr"][i])):
        ex = concepts["examples"][i]
        if not ex:
            continue
        kw = ", ".join(concepts["keywords"][i][:4])
        st.markdown(f"**{concepts['label'][i]}**  ·  r = {concepts['corr'][i]:+.2f}  ·  _{kw}_")
        for s in ex:
            st.markdown(f"> {s}")

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
#  PANEL 3 — SUPPORTING ANALYSIS: HOUSEHOLD WORRY THEMES
# ══════════════════════════════════════════════════════════════════════════════
st.header("Supporting analysis: household worry themes")
st.markdown(
    "An independent, model-free cross-check on the SCOUT reading above. These seven "
    "a-priori household-money worries are scored directly with the frozen encoder "
    "(no forecasting objective), so agreement with SCOUT's learned concepts is "
    "corroboration.")

mix_now = {t: row_asof[f"{t}_mix"] for t in THEMES}
order_t = sorted(THEMES, key=lambda t: -mix_now[t])
st.subheader(f"Current worry mix (as of {as_of_ts.date()})")
bar = go.Figure(go.Bar(
    x=[mix_now[t] * 100 for t in order_t], y=[LABEL[t] for t in order_t],
    orientation="h", marker_color=[THEME_COLOR[t] for t in order_t],
    text=[f"{mix_now[t]*100:.0f}%" for t in order_t], textposition="outside",
    hovertemplate="%{y}: %{x:.1f}% of mix<extra></extra>"))
bar.update_layout(height=300, margin=dict(l=10, r=30, t=10, b=30),
                  xaxis_title="Share of worry mix (%)",
                  yaxis=dict(autorange="reversed"))
st.plotly_chart(bar, width='stretch')
st.caption("The mix of household-money worries in forum discourse on this date. "
           "Recession fear and job security are the themes that track VIX, echoing "
           "SCOUT's protection-topics-up pattern above.")

with st.expander("Representative sentences per worry theme"):
    ex = load_exemplars()
    st.markdown(ex if ex else "_theme_exemplars.md not found._")
