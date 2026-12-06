"""FlowCast dashboard (M7) - all nine required views (PRD 14.1).

This app only READS files written by src/build_dashboard_data.py and src/build_analytics_data.py
(PRD 14: it never loads a model or retrains). Every number on screen is a model output or an
aggregate of one.

Run (from flowcast/):
    python src/build_dashboard_data.py      # predictions + confidence
    python src/build_analytics_data.py      # history, heatmap, comparison, importances, weather
    streamlit run dashboard/app.py

Important framing: the app replays the held-out TEST period (2025-05-09 to 2025-05-31). It is a
batch replay with known outcomes, not a live sensor feed (live ingestion is out of scope, PRD 2).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dashboard"

# --- colour: one meaning per colour, the same in every view (PRD 14.3) -----------------------
# Severity uses the fixed status palette; series use categorical slots 1-2; text uses neutral inks.
ORDER = ["Free-flow", "Moderate", "Heavy", "Severe"]
SEVERITY = {"Free-flow": "#0aac23", "Moderate": "#fbb315", "Heavy": "#f18a59", "Severe": "#dc3c3d"}
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
ACTUAL, GRU, XGB = INK, "#257de0", "#f47230"
SLATE = "#4d5a6a"                      # single-series aggregates that belong to no model
WEEKDAY, WEEKEND = "#6a4ce2", "#00b894"  # categorical slots 7 and 3 (validated as a pair)
TARGETS = {"mape": 12.0, "macro_f1": 0.80, "roc_auc": 0.75}   # PRD 3.3
BAND = "rgba(37,125,224,0.16)"

QUANTITIES = {  # label -> (prediction column, actual column, unit, series colour)
    "Volume - GRU": ("pred_volume_gru", "y_volume", "vehicles per 30 min", GRU),
    "Volume - XGBoost": ("pred_volume_xgb", "y_volume", "vehicles per 30 min", XGB),
    "Travel time - XGBoost": ("pred_travel_time", "y_travel_time", "minutes", GRU),
}

st.set_page_config(page_title="FlowCast", page_icon=None, layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load():
    pred = pd.read_parquet(DATA / "predictions_test.parquet")
    cov = pd.read_csv(DATA / "coverage.csv")
    meta = json.loads((DATA / "meta.json").read_text())
    pred["road"] = pred["road_id"] + " - " + pred["road_name"].astype(str)
    return pred.sort_values(["road_id", "timestamp"]).reset_index(drop=True), cov, meta


@st.cache_data(show_spinner=False)
def read_table(name: str):
    f = DATA / f"{name}.parquet"
    return pd.read_parquet(f) if f.exists() else None


@st.cache_data(show_spinner=False)
def read_csv(name: str):
    f = DATA / name
    return pd.read_csv(f) if f.exists() else None


def need_table(name: str) -> pd.DataFrame:
    t = read_table(name)
    if t is None:
        st.error(f"Missing data/dashboard/{name}.parquet. From the project folder run:  "
                 "`python src/build_analytics_data.py`")
        st.stop()
    return t


def need_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if not (DATA / "predictions_test.parquet").exists():
        st.error("No dashboard data yet. From the project folder run:  "
                 "`python src/build_dashboard_data.py`")
        st.stop()
    return load()


def style(fig: go.Figure, ytitle: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=60, r=20, t=40, b=50), paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE, font=dict(color=INK_2, size=13), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK)),
        yaxis_title=ytitle)
    # automargin lets Plotly grow the margins to fit tick labels and axis titles (without the
    # Streamlit chart theme nothing else does, and fixed small margins clip the labels)
    fig.update_xaxes(showgrid=False, linecolor=GRID, ticks="outside", tickcolor=GRID,
                     automargin=True, tickfont=dict(color=INK_2, size=12),
                     title_font=dict(color=INK_2, size=13))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True, title_standoff=10,
                     tickfont=dict(color=INK_2, size=12), title_font=dict(color=INK_2, size=13))
    return fig


def badge(label: str) -> str:
    """Severity is never colour alone: a coloured dot plus the class name."""
    return (f"<span style='font-size:1.7rem;font-weight:600;color:{INK}'>"
            f"<span style='color:{SEVERITY[label]}'>&#9679;</span> {label}</span>")


def road_picker(pred: pd.DataFrame) -> pd.DataFrame:
    """One road selector shared by every view, so the choice survives switching views."""
    roads = sorted(pred["road"].unique())
    if "road" not in st.session_state and "road_sel" in st.session_state:
        st.session_state["road"] = st.session_state["road_sel"]     # restore after a view without it
    pick = st.sidebar.selectbox("Road segment", roads, key="road")
    st.session_state["road_sel"] = pick
    return pred[pred["road"] == pick]


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def mape(a, b) -> float:
    a = np.asarray(a, float)
    return float(np.mean(np.abs(a - np.asarray(b)) / a) * 100)


# ------------------------------------------------------------------ view 1: live prediction
def view_live(pred, g, cov, meta):
    st.header("Live prediction")
    st.caption("Next-window forecast per segment, with its confidence. This replays the held-out "
               "test period (9-31 May 2025), so the outcome is known and shown for comparison; "
               "it is not a live sensor feed.")
    stamps = list(g["timestamp"])
    when = st.select_slider("Forecast issued at", options=stamps, value=stamps[-1],
                            format_func=lambda t: pd.Timestamp(t).strftime("%a %d %b %H:%M"))
    r = g[g["timestamp"] == when].iloc[0]

    horizon = int(r["horizon_min"])
    st.markdown(f"**{r['road']}** - forecast for **{pd.Timestamp(r['target_timestamp']):%a %d %b %H:%M}** "
                f"({horizon} min ahead)")
    if horizon != 30:
        st.warning(f"The next recorded window is {horizon} min ahead because the sensor log has a "
                   "gap here; the forecast is for that later window.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Volume (GRU), vehicles / 30 min", f"{r['pred_volume_gru']:.0f}",
                  delta=f"{r['pred_volume_gru'] - r['traffic_volume']:+.0f} vs now",
                  delta_color="off")
        st.caption(f"90% interval: {r['pred_volume_gru_lo']:.0f} to {r['pred_volume_gru_hi']:.0f}")
    with c2:
        st.markdown("Congestion (Random Forest)")
        st.markdown(badge(r["pred_congestion"]), unsafe_allow_html=True)
        st.caption(f"Top-class probability {r['conf_congestion']:.0%}")
    with c3:
        st.metric("Travel time (XGBoost), min", f"{r['pred_travel_time']:.2f}")
        st.caption(f"90% interval: {r['pred_travel_time_lo']:.2f} to {r['pred_travel_time_hi']:.2f}")
    with c4:
        st.metric("Accident risk score", f"{r['accident_risk']:.2f}")
        st.caption("Flagged" if r["accident_flag"] else "Not flagged")
        st.caption("Weak model (ROC-AUC about 0.63): a low-confidence risk score, not a "
                   "calibrated probability.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Congestion class probabilities")
        probs = [r[f"p_{c}"] for c in ORDER]
        fig = go.Figure(go.Bar(
            x=probs, y=ORDER, orientation="h", marker_color=[SEVERITY[c] for c in ORDER],
            text=[f"{p:.0%}" for p in probs], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
        style(fig, height=240).update_layout(hovermode="closest", showlegend=False)
        fig.update_xaxes(range=[0, 1.05], tickformat=".0%")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        st.plotly_chart(fig, width="stretch", theme=None)
        st.caption("Random Forest vote shares, not calibrated probabilities: 100% means every "
                   "tree agreed, not that the outcome is certain.")
    with right:
        st.subheader("What actually happened")
        inside = r["pred_volume_gru_lo"] <= r["y_volume"] <= r["pred_volume_gru_hi"]
        st.markdown(f"- Volume: **{r['y_volume']:.0f}** "
                    f"({'inside' if inside else 'outside'} the interval)")
        st.markdown(f"- Congestion: **{r['y_congestion']}** "
                    f"({'correct' if r['y_congestion'] == r['pred_congestion'] else 'missed'})")
        st.markdown(f"- Travel time: **{r['y_travel_time']:.2f}** min")
        st.markdown(f"- Accident in the next window: **{'yes' if r['y_accident'] else 'no'}**")
        st.caption(f"Current window: volume {r['traffic_volume']:.0f}, speed {r['avg_speed']:.0f} km/h, "
                   f"capacity {r['road_capacity']:.0f} veh/h.")


# ------------------------------------------------------------------ view 2: confidence
def date_window(g: pd.DataFrame, key: str, default_days: int = 3):
    lo, hi = g["timestamp"].min().date(), g["timestamp"].max().date()
    start = max(lo, (g["timestamp"].max() - pd.Timedelta(days=default_days - 1)).date())
    span = st.sidebar.date_input("Date range", value=(start, hi), min_value=lo, max_value=hi,
                                 key=f"dates_{key}")
    if isinstance(span, tuple) and len(span) == 2:
        a, b = span
    else:
        a = b = span[0] if isinstance(span, tuple) else span
    m = (g["timestamp"].dt.date >= a) & (g["timestamp"].dt.date <= b)
    return g[m]


def view_confidence(pred, g, cov, meta):
    st.header("Prediction confidence")
    alpha = meta["alpha"]
    methods = meta.get("interval_methods", {})
    st.caption(f"Split-conformal {1 - alpha:.0%} intervals: each half-width is a quantile of "
               "validation-set errors (the test set is never used to size them). The width method was "
               "chosen per forecast by a rule fixed in advance (see reports/conformal_selection.csv). "
               "The guarantee assumes exchangeable data, which a time series only approximates, so "
               "coverage is measured on the test period below.")
    label = st.sidebar.radio("Forecast", list(QUANTITIES), key="q_conf")
    col, ycol, unit, colour = QUANTITIES[label]
    dec = 2 if unit == "minutes" else 0          # whole vehicles, hundredths of a minute
    w = date_window(g, "conf")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w["target_timestamp"], y=w[f"{col}_hi"], mode="lines",
                             line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=w["target_timestamp"], y=w[f"{col}_lo"], mode="lines",
                             line=dict(width=0), fill="tonexty", fillcolor=BAND,
                             name=f"{1 - alpha:.0%} interval", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=w["target_timestamp"], y=w[col], mode="lines", name="Forecast",
                             line=dict(color=colour, width=2),
                             hovertemplate=f"%{{y:.{dec}f}}<extra>Forecast</extra>"))
    fig.add_trace(go.Scatter(x=w["target_timestamp"], y=w[ycol], mode="lines", name="Actual",
                             line=dict(color=ACTUAL, width=2, dash="dot"),
                             hovertemplate=f"%{{y:.{dec}f}}<extra>Actual</extra>"))
    st.plotly_chart(style(fig, unit), width="stretch", theme=None)

    if len(w):
        inside = ((w[ycol] >= w[f"{col}_lo"]) & (w[ycol] <= w[f"{col}_hi"])).mean()
        st.markdown(f"In the window shown, **{inside:.0%}** of actual values fall inside the "
                    f"interval (mean width {(w[f'{col}_hi'] - w[f'{col}_lo']).mean():.1f} {unit}).")

    st.subheader("Does the interval deliver what it promises? (whole test period)")
    c = cov[cov["quantity"] == col]
    overall = c[c["scope"] == "all"].iloc[0]
    k1, k2, k3 = st.columns(3)
    k1.metric("Promised coverage", f"{overall['nominal']:.0%}")
    k2.metric("Measured coverage", f"{overall['empirical']:.1%}")
    k3.metric(f"Mean interval width ({unit.replace('per', '/')})", f"{overall['mean_width']:.1f}")
    roads = c[c["scope"] != "all"].sort_values("empirical")
    fig2 = go.Figure()
    fig2.add_hline(y=overall["nominal"], line=dict(color=INK, width=1.5, dash="dash"))
    fig2.add_trace(go.Scatter(x=roads["scope"], y=roads["empirical"], mode="markers",
                              name="Measured coverage, per road",
                              marker=dict(color=colour, size=11, line=dict(color=SURFACE, width=2)),
                              hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
    fig2.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"Promised {overall['nominal']:.0%}",
                              line=dict(color=INK, width=1.5, dash="dash")))
    style(fig2, "share of actual values inside the interval", 300).update_layout(hovermode="closest")
    lo = min(float(roads["empirical"].min()), float(overall["nominal"])) - 0.02
    fig2.update_yaxes(range=[lo, max(1.0, float(roads["empirical"].max()) + 0.02)], tickformat=".0%")
    st.plotly_chart(fig2, width="stretch", theme=None)
    st.caption("Each dot is one road, sorted from lowest to highest coverage. The axis is zoomed "
               "to the data range, not drawn from zero.")
    lvl = read_csv("coverage_by_level.csv")
    if lvl is not None and (lvl["quantity"] == col).any():
        lv = lvl[lvl["quantity"] == col].sort_values("band")
        st.subheader("Is it equally reliable at quiet and busy times? (test period)")
        names = [f"{r.pred_from:,.{dec}f} to {r.pred_to:,.{dec}f}" for r in lv.itertuples()]
        fig3 = go.Figure()
        fig3.add_hline(y=float(lv["nominal"].iloc[0]), line=dict(color=INK, width=1.5, dash="dash"))
        fig3.add_trace(go.Scatter(x=names, y=lv["coverage"], mode="markers", name="Measured coverage",
                                  marker=dict(color=colour, size=11, line=dict(color=SURFACE, width=2)),
                                  hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
        fig3.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"Promised {lv['nominal'].iloc[0]:.0%}",
                                  line=dict(color=INK, width=1.5, dash="dash")))
        style(fig3, "share inside the interval", 300).update_layout(hovermode="closest")
        fig3.update_xaxes(title_text=f"forecast level ({unit}), fifths of the test windows, lowest to highest")
        lo3 = min(float(lv["coverage"].min()), float(lv["nominal"].iloc[0])) - 0.02
        fig3.update_yaxes(range=[lo3, max(1.0, float(lv["coverage"].max()) + 0.02)], tickformat=".0%")
        st.plotly_chart(fig3, width="stretch", theme=None)
        st.caption(f"Width method: {lv['method'].iloc[0]}. The axis is zoomed to the data range, not drawn from zero.")
    with st.expander("Show the data table"):
        t = w[["timestamp", "target_timestamp", col, f"{col}_lo", f"{col}_hi", ycol]].copy()
        nums = [col, f"{col}_lo", f"{col}_hi", ycol]
        t[nums] = t[nums].round(dec)
        st.dataframe(t.rename(columns={"timestamp": "issued at"}), width="stretch")


# ------------------------------------------------------------------ view 3: forecast overlay
def view_forecast(pred, g, cov, meta):
    st.header("Forecast visualisation")
    st.caption("Predicted against actual next-window volume over the chosen period, for the GRU "
               "(the better model) and XGBoost (the best classical model).")
    w = date_window(g, "fc")
    show = st.sidebar.multiselect("Series", ["GRU", "XGBoost"], default=["GRU", "XGBoost"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w["target_timestamp"], y=w["y_volume"], mode="lines", name="Actual",
                             line=dict(color=ACTUAL, width=2, dash="dot"),
                             hovertemplate="%{y:.0f}<extra>Actual</extra>"))
    if "GRU" in show:
        fig.add_trace(go.Scatter(x=w["target_timestamp"], y=w["pred_volume_gru"], mode="lines",
                                 name="GRU", line=dict(color=GRU, width=2),
                                 hovertemplate="%{y:.0f}<extra>GRU</extra>"))
    if "XGBoost" in show:
        fig.add_trace(go.Scatter(x=w["target_timestamp"], y=w["pred_volume_xgb"], mode="lines",
                                 name="XGBoost", line=dict(color=XGB, width=2),
                                 hovertemplate="%{y:.0f}<extra>XGBoost</extra>"))
    st.plotly_chart(style(fig, "vehicles per 30 min"), width="stretch", theme=None)

    st.subheader("Error over the period shown")
    if len(w) < 2:
        st.info("Choose a longer date range.")
        return
    rows = []
    for n, c in (("GRU", "pred_volume_gru"), ("XGBoost", "pred_volume_xgb")):
        rows.append({"Model": n, "RMSE (this view)": rmse(w["y_volume"], w[c]),
                     "MAPE % (this view)": mape(w["y_volume"], w[c]),
                     "RMSE (all test rows)": rmse(pred["y_volume"], pred[c]),
                     "MAPE % (all test rows)": mape(pred["y_volume"], pred[c])})
    st.table(pd.DataFrame(rows).set_index("Model").style.format("{:.2f}"))
    st.caption("'All test rows' covers the 26,502 rows of all 25 roads (one trained model per "
               "family; the GRU shown is seed 42, the five-seed mean RMSE is in the M6 report).")

    st.subheader("Predicted against actual, all roads")
    model = st.radio("Model", ["GRU", "XGBoost"], horizontal=True, key="sc_model")
    col, colour = (("pred_volume_gru", GRU) if model == "GRU" else ("pred_volume_xgb", XGB))
    s = pred.sample(min(len(pred), 6000), random_state=0)
    top = float(max(s["y_volume"].max(), s[col].max()))
    fig2 = go.Figure()
    fig2.add_trace(go.Scattergl(x=s["y_volume"], y=s[col], mode="markers", name=model,
                                marker=dict(color=colour, size=5, opacity=0.35),
                                hovertemplate="actual %{x:.0f}, predicted %{y:.0f}<extra></extra>"))
    fig2.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="perfect forecast",
                              line=dict(color=INK, width=1.5, dash="dash")))
    style(fig2, "predicted", 420).update_layout(hovermode="closest")
    fig2.update_xaxes(title_text="actual")
    st.plotly_chart(fig2, width="stretch", theme=None)
    st.caption("A random sample of 6,000 of the 26,502 test rows.")
    with st.expander("Show the data table"):
        t = w[["timestamp", "target_timestamp", "y_volume", "pred_volume_gru", "pred_volume_xgb"]].copy()
        t[["y_volume", "pred_volume_gru", "pred_volume_xgb"]] = t[["y_volume", "pred_volume_gru",
                                                                     "pred_volume_xgb"]].round(1)
        st.dataframe(t, width="stretch")


# ------------------------------------------------------------------ view: congestion heatmap
def legend_line() -> str:
    return "  &nbsp;&nbsp;".join(f"<span style='color:{SEVERITY[c]};font-size:1.1rem'>&#9632;</span> {c}"
                                 for c in ORDER)


def view_heatmap(pred, g, cov, meta):
    st.header("Congestion heatmap")
    st.caption("Every road segment against every 30-minute window, coloured by congestion class "
               "(volume-to-capacity band). Blank cells are windows missing from the sensor log.")
    grid = need_table("congestion_grid")
    mode = st.sidebar.radio("Show", ["Observed", "Forecast (test period)"], key="hm_mode",
                            help="Forecast = the Random Forest's one-window-ahead class, shown at "
                                 "the time it is forecast for. Available for the test period only.")
    idx = {c: i for i, c in enumerate(ORDER)}
    if mode == "Observed":
        times = grid["timestamp"]
    else:
        times = pred["target_timestamp"]
    lo, hi = times.min().date(), times.max().date()
    start = max(lo, (times.max() - pd.Timedelta(days=1)).date())
    span = st.sidebar.date_input("Date range", value=(start, hi), min_value=lo, max_value=hi,
                                 key="hm_dates")
    a, b = (span if isinstance(span, tuple) and len(span) == 2 else (span[0], span[0]))
    if mode == "Observed":
        d = grid[(grid["timestamp"].dt.date >= a) & (grid["timestamp"].dt.date <= b)]
        piv = d.pivot(index="road_id", columns="timestamp", values="level")
    else:
        p = pred[(pred["target_timestamp"].dt.date >= a) & (pred["target_timestamp"].dt.date <= b)]
        p = p.assign(level=p["pred_congestion"].map(idx))
        piv = p.pivot(index="road_id", columns="target_timestamp", values="level")
    if piv.empty:
        st.info("No windows in this range."); return

    cs = []
    for i, c in enumerate(ORDER):
        cs += [[i / 4, SEVERITY[c]], [(i + 1) / 4, SEVERITY[c]]]
    names = piv.apply(lambda col: col.map(lambda v: ORDER[int(v)] if pd.notna(v) else "no reading"))
    fig = go.Figure(go.Heatmap(
        z=piv.values, x=piv.columns, y=list(piv.index), text=names.values, colorscale=cs,
        zmin=-0.5, zmax=3.5, showscale=False, ygap=1,
        hovertemplate="%{y}  %{x|%a %d %b %H:%M}<br>%{text}<extra></extra>"))
    style(fig, "", max(380, 22 * len(piv) + 120)).update_layout(hovermode="closest", showlegend=False)
    fig.update_yaxes(autorange="reversed", type="category", showgrid=False)
    st.markdown(legend_line(), unsafe_allow_html=True)
    st.plotly_chart(fig, width="stretch", theme=None)

    share = ((piv >= 2).sum(axis=1) / piv.notna().sum(axis=1)).sort_values(ascending=False)
    roads = pred.drop_duplicates("road_id").set_index("road_id")["road_name"]
    top = pd.DataFrame({"Road": share.index, "Name": roads.reindex(share.index).to_numpy(),
                        "Share of windows Heavy or Severe": share.to_numpy()}).head(5)
    st.subheader("Most congested segments in this selection")
    st.dataframe(top.style.format({"Share of windows Heavy or Severe": "{:.1%}"}), hide_index=True)


# ------------------------------------------------------------------ view: road comparison
def view_compare(pred, g, cov, meta):
    st.header("Road comparison")
    st.caption("All 25 segments side by side over the whole period (January to May 2025). "
               "Roads keep the same order in all three charts.")
    rc = need_table("road_comparison")
    metrics = {"Mean volume": "mean_volume", "Mean speed": "mean_speed",
               "Buffer index (reliability)": "buffer_index"}
    sort_label = st.sidebar.selectbox("Sort roads by", list(metrics), key="cmp_sort")
    asc = st.sidebar.checkbox("Ascending", value=False, key="cmp_asc")
    rc = rc.sort_values(metrics[sort_label], ascending=asc)
    titles = ["Mean volume (vehicles / 30 min)", "Mean speed (km/h)", "Buffer index (lower = more reliable)"]
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, subplot_titles=titles, horizontal_spacing=0.04)
    for j, (col, fmt) in enumerate((("mean_volume", ".0f"), ("mean_speed", ".1f"), ("buffer_index", ".2f")), 1):
        fig.add_trace(go.Bar(x=rc[col], y=rc["road_id"], orientation="h", marker_color=SLATE,
                             customdata=rc["road_name"],
                             hovertemplate=f"%{{y}} %{{customdata}}<br>%{{x:{fmt}}}<extra></extra>"),
                      row=1, col=j)
    style(fig, "", max(520, 24 * len(rc) + 120)).update_layout(showlegend=False, hovermode="closest",
                                                              margin=dict(l=60, r=20, t=60, b=40))
    fig.update_yaxes(autorange="reversed", type="category", showgrid=False)
    fig.update_xaxes(gridcolor=GRID)
    fig.update_annotations(font=dict(color=INK, size=13))
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("Buffer index = (95th-percentile travel time - mean travel time) / mean travel time: "
               "the extra time a traveller should allow to be on time 19 days in 20. "
               "Bars start at zero.")
    with st.expander("Show the data table"):
        t = rc.rename(columns={
            "road_id": "Road", "road_name": "Name", "road_capacity": "Capacity (veh/h)",
            "n_windows": "Windows", "mean_volume": "Mean volume", "p95_volume": "95th pct volume",
            "volume_cv": "Volume variability (CV)", "mean_speed": "Mean speed", "mean_vc": "Mean V/C",
            "share_heavy_severe": "Share Heavy/Severe", "travel_time_mean": "Mean travel time (min)",
            "travel_time_p95": "95th pct travel time (min)", "buffer_index": "Buffer index",
            "gru_rmse_test": "GRU test RMSE", "gru_mape_test": "GRU test MAPE %"})
        st.dataframe(t.style.format({c: "{:.2f}" for c in t.columns if t[c].dtype.kind == "f"})
                     .format({"Share Heavy/Severe": "{:.1%}"}), hide_index=True)


# ------------------------------------------------------------------ view: historical trends
def view_trends(pred, g, cov, meta):
    rid, name = g["road_id"].iloc[0], g["road_name"].iloc[0]
    st.header("Historical trends")
    st.caption(f"{rid} - {name}. Peak-hour patterns and the day-by-day trend, January to May 2025.")
    hp = need_table("hourly_profile")
    hp = hp[hp["road_id"] == rid]
    dt = need_table("daily_trend")
    dt = dt[dt["road_id"] == rid]

    def profile(col, ytitle):
        fig = go.Figure()
        for wk, label, colour in ((0, "Weekday", WEEKDAY), (1, "Weekend", WEEKEND)):
            x = hp[hp["is_weekend"] == wk].sort_values("hour")
            fig.add_trace(go.Scatter(x=x["hour"], y=x[col], mode="lines", name=label,
                                     line=dict(color=colour, width=2),
                                     hovertemplate="%{y:.1f}<extra>" + label + "</extra>"))
        style(fig, ytitle, 320).update_layout(hovermode="x unified")
        fig.update_xaxes(tickmode="array", tickvals=list(range(0, 24, 3)),
                         ticktext=[f"{h:02d}:00" for h in range(0, 24, 3)], title_text="hour of day")
        return fig

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Volume through the day")
        st.plotly_chart(profile("mean_volume", "mean vehicles / 30 min"), width="stretch", theme=None)
    with c2:
        st.subheader("Speed through the day")
        st.plotly_chart(profile("mean_speed", "mean speed (km/h)"), width="stretch", theme=None)
    for wk, label in ((0, "Weekday"), (1, "Weekend")):
        x = hp[hp["is_weekend"] == wk]
        if len(x):
            r = x.loc[x["mean_volume"].idxmax()]
            slow = x.loc[x["mean_speed"].idxmin()]
            st.markdown(f"**{label}:** volume peaks at **{int(r['hour']):02d}:00** "
                        f"({r['mean_volume']:.0f} vehicles per 30 min); speed is lowest at "
                        f"**{int(slow['hour']):02d}:00** ({slow['mean_speed']:.1f} km/h).")

    st.subheader("Day by day")
    d1, d2 = st.columns(2)
    for colbox, col, ytitle, colour in ((d1, "mean_volume", "mean vehicles / 30 min", SLATE),
                                         (d2, "mean_speed", "mean speed (km/h)", SLATE)):
        with colbox:
            fig = go.Figure(go.Scatter(x=dt["date"], y=dt[col], mode="lines", name=ytitle,
                                       line=dict(color=colour, width=2),
                                       hovertemplate="%{y:.1f}<extra></extra>"))
            style(fig, ytitle, 300).update_layout(showlegend=False)
            st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("Daily values are the mean per recorded 30-minute window, so days with sensor gaps "
               "stay comparable.")
    with st.expander("Show the data table"):
        t = hp.sort_values(["is_weekend", "hour"]).rename(columns={"is_weekend": "weekend"})
        st.dataframe(t.style.format({"mean_volume": "{:.1f}", "mean_speed": "{:.1f}", "mean_vc": "{:.2f}",
                                     "share_heavy_severe": "{:.1%}"}), hide_index=True)


# ------------------------------------------------------------------ view: model performance
def fmt_pm(series) -> str:
    return f"{series.mean():.2f} ± {series.std(ddof=1):.2f}"


def bar_h(labels, values, colours, target=None, fmt=".2f", height=None, xtitle=""):
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colours,
                           text=[format(v, fmt) for v in values], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x:" + fmt + "}<extra></extra>"))
    if target is not None:
        fig.add_vline(x=target[0], line=dict(color=INK, width=1.5, dash="dash"),
                      annotation_text=target[1], annotation_position="top", annotation_font_color=INK)
    style(fig, "", height or 70 + 46 * len(labels)).update_layout(hovermode="closest", showlegend=False)
    fig.update_yaxes(autorange="reversed", type="category", showgrid=False)
    fig.update_xaxes(range=[0, max(values) * 1.25], title_text=xtitle, showgrid=True, gridcolor=GRID)
    return fig


def view_models(pred, g, cov, meta):
    st.header("Model performance")
    st.caption("Test-period metrics (9-31 May 2025, 26,502 rows). Single-run rows are computed from the "
               "dashboard's prediction table; five-seed rows come from the M6 result files.")
    mm = read_csv("model_metrics.csv")
    if mm is None:
        st.error("Missing data/dashboard/model_metrics.csv. Run `python src/build_analytics_data.py`.")
        st.stop()
    seeds, mt = read_csv("gru_seeds.csv"), read_csv("mt_seeds.csv")
    val = lambda task, model, metric: float(mm[(mm.task == task) & (mm.model == model) & (mm.metric == metric)]["value"].iloc[0])
    tabs = st.tabs(["Volume", "Travel time", "Congestion", "Accident risk", "All classical models (M5 report)"])

    with tabs[0]:
        rows = []
        for model in ("Persistence (next = now)", "XGBoost", "GRU (seed 42)"):
            rows.append({"Model": model, **{k: val("Volume", model, k) for k in ("RMSE", "MAE", "MAPE %", "R2")}})
        t = pd.DataFrame(rows)
        extra = []
        if seeds is not None and len(seeds):
            extra.append({"Model": f"GRU, {len(seeds)} seeds (mean ± std)", "RMSE": fmt_pm(seeds["test_rmse"]),
                          "MAE": fmt_pm(seeds["test_mae"]), "MAPE %": fmt_pm(seeds["test_mape"]),
                          "R2": f"{seeds['test_r2'].mean():.3f}"})
        if mt is not None and len(mt):
            extra.append({"Model": f"Multi-task GRU, {len(mt)} seeds (mean ± std)", "RMSE": fmt_pm(mt["rmse"]),
                          "MAE": "-", "MAPE %": fmt_pm(mt["mape"]), "R2": "-"})
        full = pd.concat([t.astype({c: object for c in t.columns}), pd.DataFrame(extra)], ignore_index=True)
        full = full.map(lambda v: f"{v:.2f}" if isinstance(v, float) else v)
        st.dataframe(full, hide_index=True)
        labels = list(t["Model"]); values = list(t["RMSE"]); cols = [SLATE, XGB, GRU]
        if seeds is not None and len(seeds):
            labels.append("GRU, 5-seed mean"); values.append(float(seeds["test_rmse"].mean())); cols.append(GRU)
        st.plotly_chart(bar_h(labels, values, cols, xtitle="test RMSE (vehicles / 30 min, lower is better)"),
                        width="stretch", theme=None)
        x_m, g_m = val("Volume", "XGBoost", "MAPE %"), val("Volume", "GRU (seed 42)", "MAPE %")
        st.markdown(f"PRD target (MAPE at most {TARGETS['mape']:.0f}%): XGBoost **{x_m:.2f}%**, GRU **{g_m:.2f}%** - "
                    f"{'met' if max(x_m, g_m) <= TARGETS['mape'] else 'not met'}. "
                    "PRD deep-vs-classical criterion: the GRU's RMSE should be below XGBoost's "
                    f"({val('Volume', 'GRU (seed 42)', 'RMSE'):.2f} against {val('Volume', 'XGBoost', 'RMSE'):.2f}).")
    with tabs[1]:
        t = pd.DataFrame([{k: val("Travel time", "XGBoost", k) for k in ("RMSE", "MAE", "MAPE %", "R2")}], index=["XGBoost"])
        st.dataframe(t.style.format("{:.3f}"))
        st.caption("The PRD sets no numeric target for travel time (minutes).")
    with tabs[2]:
        c = mm[(mm.task == "Congestion") & (mm.metric == "Macro-F1")].copy()
        labels, values = list(c["model"]), list(c["value"])
        cols = [SLATE if "Persistence" in m else (GRU if "GRU" in m else (XGB if "XGB" in m else SLATE)) for m in labels]
        if mt is not None and len(mt):
            labels += [f"Multi-task GRU class head, {len(mt)}-seed mean", f"Multi-task GRU banded, {len(mt)}-seed mean"]
            values += [float(mt["macro_f1"].mean()), float(mt["macro_f1_band"].mean())]; cols += [GRU, GRU]
        st.plotly_chart(bar_h(labels, values, cols, target=(TARGETS["macro_f1"], "PRD target 0.80"), fmt=".3f",
                              xtitle="macro-F1 on the test period (higher is better)"), width="stretch", theme=None)
        piv = mm[(mm.task == "Congestion") & (~mm.metric.isin(["Macro-F1"]))].pivot(index="model", columns="metric", values="value")
        piv.insert(0, "Macro-F1", c.set_index("model")["value"])
        st.dataframe(piv.style.format("{:.3f}"))
        st.caption("Banded = forecast volume, then the same volume-to-capacity band as the label. "
                   "No model reaches 0.80; the M5 and M6 reports analyse why.")
    with tabs[3]:
        a = mm[mm.task == "Accident"][["metric", "value"]].set_index("metric")
        st.dataframe(a.style.format("{:.4f}"))
        auc = float(a.loc["ROC-AUC", "value"])
        st.markdown(f"ROC-AUC **{auc:.3f}** against the PRD target of {TARGETS['roc_auc']:.2f}: "
                    f"{'met' if auc >= TARGETS['roc_auc'] else 'not met'}. The signal is weak, so the "
                    "accident output elsewhere in the dashboard is a low-confidence risk score.")
    with tabs[4]:
        f = ROOT / "reports" / "model_selection.md"
        if f.exists():
            text = f.read_text(encoding="utf-8")
            i, j = text.find("## 3."), text.find("## 4.")
            st.markdown(text[i:j] if 0 <= i < j else text)
            st.caption("Shown as written in reports/model_selection.md (M5).")
        else:
            st.info("reports/model_selection.md not found.")


# ------------------------------------------------------------------ view: feature importance
def view_importance(pred, g, cov, meta):
    st.header("Feature importance")
    fi = need_table("feature_importance")
    tasks = list(dict.fromkeys(fi["task"]))
    task = st.sidebar.radio("Model", tasks, key="fi_task")
    top = st.sidebar.slider("Features shown", 5, 30, 15, key="fi_top")
    sub = fi[fi["task"] == task].nsmallest(top, "rank")
    st.caption(f"Ranked drivers of the {task} predictions. Measure: {sub['measure'].iloc[0]}, "
               "scaled so all features sum to 100%.")
    fig = go.Figure(go.Bar(x=sub["importance"], y=sub["feature"], orientation="h", marker_color=SLATE,
                           hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    style(fig, "", 60 + 30 * len(sub)).update_layout(hovermode="closest", showlegend=False)
    fig.update_yaxes(autorange="reversed", type="category", showgrid=False)
    fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=GRID, rangemode="tozero")
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("These are the models' built-in importances. They rank what the model relies on, can favour "
               "features with many distinct values, and split credit between correlated features (for "
               "example the current volume and its lags). They show what the model uses, not what causes traffic.")
    with st.expander("Show the data table"):
        st.dataframe(sub[["rank", "feature", "importance"]].style.format({"importance": "{:.2%}"}), hide_index=True)


# ------------------------------------------------------------------ view: weather vs traffic
def view_weather(pred, g, cov, meta):
    st.header("Weather vs traffic")
    ws, we = need_table("weather_summary"), need_table("weather_error")
    dim = st.sidebar.radio("Group by", list(dict.fromkeys(ws["dimension"])), key="wx_dim")
    sub = ws[ws["dimension"] == dim].sort_values("order")
    st.caption("Volume and speed compared with what is typical for the same road, hour of day and "
               "weekday-or-weekend, so the daily rush-hour cycle is removed. 0% means typical. "
               "These are associations in five months of data, not proof that weather causes the change.")
    labels = [f"{b} (n={n:,})" for b, n in zip(sub["bucket"], sub["n"])]
    c1, c2 = st.columns(2)
    for box, col, title in ((c1, "rel_volume", "Volume vs typical"), (c2, "rel_speed", "Speed vs typical")):
        pct = (sub[col] - 1) * 100
        fig = go.Figure(go.Bar(x=pct, y=labels, orientation="h", marker_color=SLATE,
                               text=[f"{v:+.1f}%" for v in pct], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{x:+.1f}%<extra></extra>"))
        style(fig, "", 120 + 52 * len(sub)).update_layout(hovermode="closest", showlegend=False,
                                                          title=dict(text=title, font=dict(color=INK, size=14)))
        fig.update_yaxes(autorange="reversed", type="category", showgrid=False)
        m = max(float(pct.abs().max()), 1.0) * 1.45       # room on both sides for the value labels
        fig.update_xaxes(ticksuffix="%", zeroline=True, zerolinecolor=INK, gridcolor=GRID, range=[-m, m])
        with box:
            st.plotly_chart(fig, width="stretch", theme=None)
    small = sub[sub["n"] < 1500]
    if len(small):
        st.warning("Fewer than 1,500 windows in: " + ", ".join(f"{b} ({n:,})" for b, n in zip(small["bucket"], small["n"]))
                   + ". Treat these averages with extra care.")
    with st.expander("Show the data table"):
        t = sub.rename(columns={"bucket": "Group", "n": "Windows", "mean_volume": "Mean volume",
                                "mean_speed": "Mean speed (km/h)", "mean_travel_time": "Mean travel time (min)",
                                "rel_volume": "Volume vs typical", "rel_speed": "Speed vs typical",
                                "share_heavy_severe": "Share Heavy/Severe"}).drop(columns=["dimension", "order"])
        st.dataframe(t.style.format({"Mean volume": "{:.1f}", "Mean speed (km/h)": "{:.1f}",
                                     "Mean travel time (min)": "{:.2f}", "Volume vs typical": "{:.3f}",
                                     "Speed vs typical": "{:.3f}", "Share Heavy/Severe": "{:.1%}"}), hide_index=True)

    st.subheader("How does the volume forecast behave in each weather condition?")
    st.caption("Test period only (9-31 May 2025), actual against GRU-predicted next-window volume.")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=we["condition"], y=we["mean_actual"], name="Actual mean", marker_color=ACTUAL,
                         hovertemplate="%{y:.0f}<extra>Actual</extra>"))
    fig.add_trace(go.Bar(x=we["condition"], y=we["mean_predicted_gru"], name="GRU predicted mean",
                         marker_color=GRU, hovertemplate="%{y:.0f}<extra>GRU</extra>"))
    style(fig, "mean vehicles / 30 min", 320).update_layout(barmode="group", hovermode="x unified")
    st.plotly_chart(fig, width="stretch", theme=None)
    t = we.rename(columns={"condition": "Condition", "n": "Test windows", "mean_actual": "Mean actual",
                           "mean_predicted_gru": "Mean GRU predicted", "gru_rmse": "GRU RMSE",
                           "gru_mape": "GRU MAPE %", "xgb_rmse": "XGBoost RMSE"})
    st.dataframe(t.style.format({c: "{:.1f}" for c in t.columns if t[c].dtype.kind == "f"})
                 .format({"Test windows": "{:,}"}), hide_index=True)
    few = we[we["n"] < 500]
    if len(few):
        st.warning("Fewer than 500 test windows in: " + ", ".join(f"{c} ({n:,})" for c, n in zip(few["condition"], few["n"]))
                   + ". Their error figures are noisy.")
    st.caption("Error in absolute terms differs by condition partly because volumes differ; compare MAPE. "
               "Conditions with few test windows give noisy error figures.")


# ------------------------------------------------------------------ shell: flat navigation
VIEWS = {"Congestion heatmap": view_heatmap, "Road comparison": view_compare,
         "Live prediction": view_live, "Prediction confidence": view_confidence,
         "Forecast visualisation": view_forecast, "Historical trends": view_trends,
         "Model performance": view_models, "Feature importance": view_importance,
         "Weather vs traffic": view_weather}
ROAD_VIEWS = {"Live prediction", "Prediction confidence", "Forecast visualisation", "Historical trends"}


def main() -> None:
    pred, cov, meta = need_data()
    st.sidebar.title("FlowCast")
    st.sidebar.caption("Northline Corridor - traffic forecasts")
    view = st.sidebar.radio("View", list(VIEWS), key="view")
    g = road_picker(pred) if view in ROAD_VIEWS else None
    st.sidebar.divider()
    VIEWS[view](pred, g, cov, meta)
    st.sidebar.divider()
    st.sidebar.caption(f"Test period {pred['timestamp'].min():%d %b} - {pred['timestamp'].max():%d %b %Y}"
                       f" - built {meta['built_at'][:16].replace('T', ' ')} UTC")


main()