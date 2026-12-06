"""FlowCast dashboard (M7) - views 1-3: Live prediction, Prediction confidence, Forecast visualisation.

This app only READS files written by src/build_dashboard_data.py (PRD 14: it never loads a
model or retrains). Every number on screen is a model output or an aggregate of one.

Run (from flowcast/):
    python src/build_dashboard_data.py      # once, or after any model change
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

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dashboard"

# --- colour: one meaning per colour, the same in every view (PRD 14.3) -----------------------
# Severity uses the fixed status palette; series use categorical slots 1-2; text uses neutral inks.
ORDER = ["Free-flow", "Moderate", "Heavy", "Severe"]
SEVERITY = {"Free-flow": "#0aac23", "Moderate": "#fbb315", "Heavy": "#f18a59", "Severe": "#dc3c3d"}
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
ACTUAL, GRU, XGB = INK, "#257de0", "#f47230"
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
    pick = st.sidebar.selectbox("Road segment", roads, key="road")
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
    st.caption(f"Split-conformal {1 - alpha:.0%} intervals: per road, the half-width is a quantile of "
               "validation-set errors (the test set is never used to size them). The guarantee "
               "assumes exchangeable data, which a time series only approximates, so coverage is "
               "measured on the test period below.")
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


# ------------------------------------------------------------------ shell: flat navigation
VIEWS = {"Live prediction": view_live, "Prediction confidence": view_confidence,
         "Forecast visualisation": view_forecast}


def main() -> None:
    pred, cov, meta = need_data()
    st.sidebar.title("FlowCast")
    st.sidebar.caption("Northline Corridor - traffic forecasts")
    view = st.sidebar.radio("View", list(VIEWS), key="view")
    g = road_picker(pred)
    st.sidebar.divider()
    VIEWS[view](pred, g, cov, meta)
    st.sidebar.divider()
    st.sidebar.caption(f"Test period {pred['timestamp'].min():%d %b} - {pred['timestamp'].max():%d %b %Y}"
                       f" - built {meta['built_at'][:16].replace('T', ' ')} UTC")


main()