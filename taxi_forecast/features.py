"""Build the zone x hour feature table used by every model.

Every feature is something you would know at the end of the day *before* the hour being
forecast: lags of at least 24 hours, the calendar, scheduled events, and the weather
*forecast*. Actual (observed) weather is included only to measure how much a perfect
weather forecast would help; it is not used by the final model.
"""
import numpy as np
import pandas as pd

from . import events, weather

LAG_FEATURES = [
    "lag_24h", "lag_48h", "lag_168h", "lag_336h", "same_hour_mean_4w", "mean_24h_to_48h_ago",
]
# No "month": with about a year of history it memorized how 2023 went month by month, and the
# backtest was better without it in all 4 months (average WAPE 19.8% vs 20.6%).
BASE_FEATURES = ["zone_cat", "borough", "hour", "dayofweek"] + LAG_FEATURES
EVENT_FEATURES = [
    "event_marathon", "event_pride_march", "event_st_patricks_parade", "event_halloween_parade",
    "custom_event_zone", "custom_event_citywide",
]
_WEATHER_NAMES = ["temp", "precip", "snow", "wind", "precip_3h", "precip_day", "snow_day"]
WEATHER_FORECAST_FEATURES = [f"wx_fc_{n}" for n in _WEATHER_NAMES]
WEATHER_OBSERVED_FEATURES = [f"wx_obs_{n}" for n in _WEATHER_NAMES]

FEATURE_SETS = {
    "Lags + calendar": BASE_FEATURES,
    "+ events": BASE_FEATURES + EVENT_FEATURES,
    "+ weather forecast": BASE_FEATURES + EVENT_FEATURES + WEATHER_FORECAST_FEATURES,
    "+ actual weather (upper bound)": BASE_FEATURES + EVENT_FEATURES + WEATHER_OBSERVED_FEATURES,
}
FINAL_FEATURES = FEATURE_SETS["+ weather forecast"]

MAX_ZONE_CATEGORIES = 254   # the model allows at most 255 categories; the rest share "other"
WARMUP_DAYS = 28            # the first 4 weeks have no lag history


def choose_zones(totals, cutoff, setting="all"):
    """Zones ordered by volume, using only data before `cutoff` (the earliest forecast period)."""
    volume = (totals[totals["ts"] < cutoff].groupby("zone")["pickups"].sum()
              .sort_values(ascending=False))
    zones = volume[volume > 0].index.tolist()
    return zones if setting == "all" else zones[:int(setting)]


def build_feature_table(hourly, zone_lookup, weather_observed, weather_forecast, custom_events,
                        outage_days, start, end, zone_cutoff, zones_setting="all"):
    """zone_cutoff: zones (and which ones get their own category) are picked from data before
    this date. Set it to the start of the earliest period you forecast, backtests included."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    totals = hourly.groupby(["ts", "zone"], as_index=False)["pickups"].sum()   # all trip types combined
    zones = choose_zones(totals, pd.Timestamp(zone_cutoff), zones_setting)

    # Full grid: every zone x every hour, with zero where there were no pickups
    all_hours = pd.date_range(start, end, freq="h", inclusive="left")
    grid = pd.MultiIndex.from_product([zones, all_hours], names=["zone", "ts"])
    d = (totals[totals["zone"].isin(zones)]
         .set_index(["zone", "ts"])["pickups"]
         .reindex(grid, fill_value=0)
         .reset_index())
    d["pickups"] = d["pickups"].astype("float32")
    d["date"] = d["ts"].dt.normalize()

    # Missing-data days are never used as targets. Inside lag features they're replaced by the
    # average of the same hour over the previous 4 weeks. Leaving them blank backfires: blank lags
    # almost never occur in training, so the model handles them badly (in testing, it under-forecast
    # by ~20% exactly one week after an outage).
    d["is_outage"] = d["date"].isin(pd.DatetimeIndex(outage_days))
    known = d["pickups"].where(~d["is_outage"])
    g = known.groupby(d["zone"])
    known = known.fillna(pd.concat([g.shift(168 * k) for k in range(1, 5)], axis=1).mean(axis=1))
    g = known.groupby(d["zone"])
    d["lag_24h"] = g.shift(24)
    d["lag_48h"] = g.shift(48)
    d["lag_168h"] = g.shift(168)
    d["lag_336h"] = g.shift(336)
    d["same_hour_mean_4w"] = pd.concat([g.shift(168 * k) for k in range(1, 5)], axis=1).mean(axis=1)
    d["mean_24h_to_48h_ago"] = g.transform(lambda s: s.shift(24).rolling(24, min_periods=12).mean())

    # Zone and borough as categories (zone 132 isn't "more" than zone 48)
    keep = set(zones[:MAX_ZONE_CATEGORIES])
    d["zone_cat"] = pd.Categorical(np.where(d["zone"].isin(keep), d["zone"].astype(str), "other"))
    d["borough"] = d["zone"].map(zone_lookup.set_index("LocationID")["Borough"]).astype("category")

    # Calendar
    d["hour"] = d["ts"].dt.hour
    d["dayofweek"] = d["ts"].dt.day_of_week
    d["month"] = d["ts"].dt.month

    # Events
    d = d.merge(events.daily_event_features(start, end), left_on="date", right_index=True, how="left")
    d = pd.concat([d, events.custom_event_features(d, custom_events)], axis=1)

    # Weather (both versions) and the "stormy day" label used for evaluation
    wx = pd.concat([weather.weather_features(weather_forecast, "wx_fc_"),
                    weather.weather_features(weather_observed, "wx_obs_")], axis=1)
    d = d.merge(wx, left_on="ts", right_index=True, how="left")
    d["stormy_day"] = d["date"].map(weather.stormy_days(weather_observed)).eq(True)

    d = d[d["ts"] >= start + pd.Timedelta(days=WARMUP_DAYS)]
    floats = d.select_dtypes("float64").columns
    d[floats] = d[floats].astype("float32")
    return d.reset_index(drop=True)


def baseline_predictions(df):
    """Simple rules to beat. Falls back to other lags when a lag lands on a missing-data day."""
    return pd.DataFrame({
        "pred_same_hour_last_week": df["lag_168h"].fillna(df["same_hour_mean_4w"]).fillna(df["lag_24h"]).fillna(0),
        "pred_4_week_average": df["same_hour_mean_4w"].fillna(df["lag_24h"]).fillna(0),
    }, index=df.index)
