"""Interactive map of the day-ahead forecast.

    python -m streamlit run app.py

Run scripts/prepare_data.py and scripts/train.py first.

TLC publishes trip data about two months late, so there's no "yesterday" to forecast a
live "tomorrow" from. Instead the app replays the test period: pick a day, and you see
the forecast the model would have made the night before, next to what actually happened.
"""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from taxi_forecast import config

st.set_page_config(page_title="NYC taxi demand forecast", page_icon=":material/local_taxi:", layout="wide")

PRED_PATH = config.PROCESSED_DIR / "predictions.parquet"
GEO_PATH = config.DATA_DIR / "taxi_zones.geojson"
ZONES_PATH = config.DATA_DIR / "taxi_zone_lookup.csv"
NOMINAL = config.INTERVAL[1] - config.INTERVAL[0]
COLOR_OPTIONS = {"Forecast": "pred", "Actual": "pickups", "Error": "error_pct"}


@st.cache_data(show_spinner="Loading forecasts...")
def load():
    preds = pd.read_parquet(PRED_PATH)
    preds["date"] = preds["ts"].dt.date
    zones = pd.read_csv(ZONES_PATH)[["LocationID", "Zone", "Borough"]].rename(columns={"LocationID": "zone"})
    preds = preds.drop(columns="borough").merge(zones, on="zone", how="left")
    preds["Zone"] = preds["Zone"].fillna("Zone " + preds["zone"].astype(str))
    with open(GEO_PATH, encoding="utf-8") as f:
        geo = json.load(f)
    return preds, geo


missing = [p.name for p in (PRED_PATH, GEO_PATH, ZONES_PATH) if not p.exists()]
if missing:
    st.error(f"Run `python scripts/prepare_data.py` and then `python scripts/train.py` first. "
             f"Missing: {', '.join(missing)}.", title="No forecasts yet", icon=":material/error:")
    st.stop()

preds, geo = load()
dates = sorted(preds["date"].unique())


def select_zone_from_map():
    """Clicking a zone on the map shows it in the zone detail card."""
    points = st.session_state["zone_map"].selection.points
    if points and "location" in points[0]:
        st.session_state["zone_detail"] = int(points[0]["location"])


# ---- Sidebar filters (kept in the URL so any view can be shared) --------------
with st.sidebar:
    st.header("Settings")
    day = st.date_input("Day to forecast", value=dates[0], min_value=dates[0], max_value=dates[-1],
                        key="day", bind="query-params")
    period = st.segmented_control("Time of day", ["Whole day", "Single hour"], default="Whole day",
                                  required=True, key="period", bind="query-params")
    hour = None
    if period == "Single hour":
        hour = st.slider("Hour", 0, 23, 18, format="%d:00", key="hour", bind="query-params")
    color_by = st.segmented_control("Color zones by", list(COLOR_OPTIONS), default="Forecast",
                                    required=True, key="color_by", bind="query-params")
    boroughs = st.pills("Boroughs", sorted(preds["Borough"].dropna().unique()), selection_mode="multi",
                        key="boroughs", bind="query-params", help="None selected means all boroughs")

day_df = preds[preds["date"] == day]
if boroughs:
    day_df = day_df[day_df["Borough"].isin(boroughs)]

# ---- Header ------------------------------------------------------------------
st.title("NYC taxi demand: day-ahead forecast", anchor=False)
st.caption("Each forecast uses only what was known by midnight the night before: demand up to that day, the "
           "calendar, scheduled events, and the weather *forecast*. TLC publishes trips about two "
           "months late, so this replays the test period rather than predicting a live tomorrow.")
if day_df["is_outage"].any():
    st.warning("Far fewer trips than usual were recorded, so the actual numbers are unreliable.",
               title="Incomplete trip records", icon=":material/warning:")
if day_df["stormy_day"].any():
    st.info("Heavy rain or snow. Expect larger forecast errors.", title="Stormy day", icon=":material/rainy:")

# ---- Map data ----------------------------------------------------------------
if hour is not None:
    view = day_df[day_df["ts"].dt.hour == hour].copy()
    view["range"] = view["lo"].round().astype(int).astype(str) + "–" + view["hi"].round().astype(int).astype(str)
    when = f"{day:%a %b} {day.day}, {hour}:00–{hour}:59"
else:
    view = day_df.groupby(["zone", "Zone", "Borough"], as_index=False, dropna=False)[["pickups", "pred"]].sum()
    when = f"{day:%a %b} {day.day}, whole day"
view["error_pct"] = (view["pred"] - view["pickups"]) / view["pickups"].where(view["pickups"] > 0) * 100

# ---- KPIs --------------------------------------------------------------------
total_pred, total_actual = view["pred"].sum(), view["pickups"].sum()
zone_hours = day_df if hour is None else view
wape = (zone_hours["pickups"] - zone_hours["pred"]).abs().sum() / max(zone_hours["pickups"].sum(), 1)
coverage = zone_hours["pickups"].between(zone_hours["lo"], zone_hours["hi"]).mean()
bias = total_pred / total_actual - 1 if total_actual else float("nan")

with st.container(horizontal=True):
    st.metric("Forecast pickups", f"{total_pred:,.0f}", border=True, height="stretch")
    st.metric("Actual pickups", f"{total_actual:,.0f}", border=True, height="stretch")
    st.metric("Forecast vs actual", f"{bias:+.1%}", border=True, height="stretch",
              help="How far the total forecast was above (+) or below (−) actual pickups")
    st.metric("Zone-hour error (WAPE)", f"{wape:.1%}", border=True, height="stretch",
              help="Total absolute error across zone-hours, as a share of actual trips. Lower is better.")
    st.metric(f"Inside {NOMINAL:.0%} range", f"{coverage:.0%}", border=True, height="stretch",
              help=f"Share of zone-hours where the actual count fell inside the forecast range. Target: {NOMINAL:.0%}.")

# ---- Map ---------------------------------------------------------------------
color_col = COLOR_OPTIONS[color_by]
hover = {"pred": ":,.0f", "pickups": ":,.0f", "error_pct": ":+.0f", "zone": False}
if hour is not None:
    hover["range"] = True
labels = {"pred": "Forecast", "pickups": "Actual", "error_pct": "Error (%)", "range": f"{NOMINAL:.0%} range"}

if color_col == "error_pct":
    limit = max(10, view["error_pct"].abs().quantile(0.95)) if view["error_pct"].notna().any() else 50
    map_kwargs = dict(color_continuous_scale="RdBu_r", range_color=(-limit, limit))
    map_note = "Red zones were over-forecast, blue zones under-forecast. Hover for exact numbers."
else:
    cap = view[color_col].quantile(0.98) if len(view) else 1   # one very busy zone (e.g. JFK) would flatten the rest
    map_kwargs = dict(color_continuous_scale="Viridis", range_color=(0, max(cap, 1)))
    map_note = "Brighter zones have more pickups; the scale is capped so one very busy zone doesn't wash out the rest."

top = view.sort_values(color_col if color_col != "error_pct" else "pred", ascending=False).head(3)["Zone"].tolist()

with st.container(border=True):
    st.markdown(f"**{color_by} by zone** · {when}")
    st.caption(map_note + " Click a zone to see it hour by hour below.")
    fig = px.choropleth_map(
        view, geojson=geo, locations="zone", featureidkey="properties.LocationID",
        color=color_col, hover_name="Zone", hover_data=hover, labels=labels,
        map_style="carto-positron", center={"lat": 40.72, "lon": -73.94}, zoom=9.6, opacity=0.75,
        **map_kwargs,
    )
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=520)
    st.plotly_chart(
        fig, key="zone_map", on_select=select_zone_from_map, selection_mode="points",
        alt=f"Map of NYC taxi zones colored by {color_by.lower()} for {when}; busiest: {', '.join(top)}",
    )

# ---- Charts ------------------------------------------------------------------
LINE = {"type": "line", "showSymbol": False}
FORECAST = {**LINE, "name": "Forecast", "lineStyle": {"type": "dashed"}}   # dashed, so it isn't told apart by color alone
ACTUAL = {**LINE, "name": "Actual", "lineStyle": {"width": 2.5}}

city = day_df.groupby("ts", as_index=False)[["pred", "pickups"]].sum().rename(
    columns={"ts": "time", "pred": "Forecast", "pickups": "Actual"})

zone_ids = view.sort_values("pred", ascending=False)["zone"].tolist()
zone_names = day_df.drop_duplicates("zone").set_index("zone")["Zone"].to_dict()
if zone_ids and st.session_state.get("zone_detail") not in zone_ids:
    st.session_state["zone_detail"] = zone_ids[0]

left, right = st.columns(2)
with left, st.container(border=True, height="stretch"):
    st.markdown("**All selected zones, by hour**")
    peak = city.loc[city["Actual"].idxmax(), "time"] if len(city) else None
    st.echarts_chart(
        {
            "dataset": {"source": city},
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "%,d"},
            "xAxis": {"type": "time"},
            "yAxis": {"type": "value", "name": "pickups"},
            "series": [
                {**FORECAST, "encode": {"x": "time", "y": "Forecast"}},
                {**ACTUAL, "encode": {"x": "time", "y": "Actual"}},
            ],
        },
        height=360, key="city_chart",
        alt=f"Hourly pickups across selected zones, forecast vs actual; actual peaked at {peak.hour}:00"
        if peak is not None else "Hourly pickups across selected zones, forecast vs actual",
    )

with right, st.container(border=True, height="stretch"):
    zid = st.selectbox("Zone detail", zone_ids, format_func=lambda z: zone_names.get(z, f"Zone {z}"),
                       key="zone_detail")
    st.caption(f"Shaded: the {NOMINAL:.0%} forecast range. Hover for exact values.")
    if zid is not None:
        z = (day_df[day_df["zone"] == zid][["ts", "lo", "hi", "pred", "pickups"]]
             .rename(columns={"ts": "time", "pred": "Forecast", "pickups": "Actual"}))
        z["width"] = z["hi"] - z["lo"]
        # Same name as the forecast, so the shaded range shares its color and legend entry
        band = {**LINE, "name": "Forecast", "stack": "band", "stackStrategy": "all",
                "tooltip": {"show": False}, "lineStyle": {"width": 0}}
        st.echarts_chart(
            {
                "dataset": {"source": z},
                "legend": {},
                "tooltip": {"trigger": "axis", "valueFormatter": "%,d"},
                "xAxis": {"type": "time"},
                "yAxis": {"type": "value", "name": "pickups"},
                "series": [
                    {**band, "encode": {"x": "time", "y": "lo"}},
                    {**band, "encode": {"x": "time", "y": "width"}, "areaStyle": {"opacity": 0.2}},
                    {**FORECAST, "encode": {"x": "time", "y": "Forecast", "tooltip": ["hi", "Forecast", "lo"]}},
                    {**ACTUAL, "encode": {"x": "time", "y": "Actual"}},
                ],
            },
            height=300, key="zone_chart",
            alt=f"Hourly pickups in {zone_names.get(zid)}: forecast with its {NOMINAL:.0%} range, and actual",
        )

# ---- Table -------------------------------------------------------------------
with st.container(border=True):
    st.markdown("**Busiest zones**")
    table = view.sort_values("pred", ascending=False).head(15)
    columns = ["Zone", "Borough", "pred", "pickups", "error_pct"] + (["range"] if hour is not None else [])
    st.dataframe(
        table[columns], hide_index=True,
        column_config={
            "pred": st.column_config.NumberColumn("Forecast", format="%,d"),
            "pickups": st.column_config.NumberColumn("Actual", format="%,d"),
            "error_pct": st.column_config.NumberColumn("Error", format="%+.0f%%",
                                                       help="Forecast minus actual, as a share of actual"),
            "range": st.column_config.TextColumn(f"{NOMINAL:.0%} range"),
        },
        alt=f"The 15 zones with the highest forecast for {when}, with actual pickups and error",
    )
