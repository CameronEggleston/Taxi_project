"""Hourly Central Park weather from Open-Meteo (free, no API key).

Two versions of the same variables:
  - "observed": what actually happened (reanalysis archive). Useful as an upper bound,
    but a real day-ahead forecast can't know it.
  - "forecast": what weather models predicted at the time (historical forecast archive).
    This is the realistic input for a day-ahead demand forecast.
"""
import json
import urllib.parse
import urllib.request

import pandas as pd

from . import config

SOURCES = {
    "observed": "https://archive-api.open-meteo.com/v1/archive",
    "forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast",
}
VARIABLES = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m"]


def load_weather(kind, start=None, end=None):
    """Hourly weather indexed by local (New York) time. Cached as CSV in the data folder."""
    start, end = pd.Timestamp(start or config.START), pd.Timestamp(end or config.END)
    path = config.DATA_DIR / f"weather_{kind}_{start:%Y-%m-%d}_{end:%Y-%m-%d}.csv"
    if not path.exists():
        print(f"Downloading {kind} weather...")
        params = {
            "latitude": config.CENTRAL_PARK[0],
            "longitude": config.CENTRAL_PARK[1],
            "start_date": f"{start:%Y-%m-%d}",
            "end_date": f"{end - pd.Timedelta(days=1):%Y-%m-%d}",
            "hourly": ",".join(VARIABLES),
            "timezone": config.TIMEZONE,
        }
        url = SOURCES[kind] + "?" + urllib.parse.urlencode(params)
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.load(response)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(payload["hourly"]).rename(columns={"time": "ts"}).to_csv(path, index=False)

    df = pd.read_csv(path, parse_dates=["ts"]).drop_duplicates("ts").set_index("ts")
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    df = df.reindex(hours).interpolate(limit=3)   # fills the hour skipped when clocks spring forward
    df.index.name = "ts"
    return df


def weather_features(df, prefix):
    """Turn raw hourly weather into model features, all known for the whole target day."""
    day = df.index.normalize()
    return pd.DataFrame({
        f"{prefix}temp": df["temperature_2m"],
        f"{prefix}precip": df["precipitation"],
        f"{prefix}snow": df["snowfall"],
        f"{prefix}wind": df["wind_speed_10m"],
        f"{prefix}precip_3h": df["precipitation"].rolling(3, min_periods=1).sum(),
        f"{prefix}precip_day": df["precipitation"].groupby(day).transform("sum"),
        f"{prefix}snow_day": df["snowfall"].groupby(day).transform("sum"),
    }, index=df.index)


def stormy_days(observed):
    """Dates with heavy rain or any meaningful snow, judged from actual weather."""
    daily = observed.groupby(observed.index.normalize()).agg(
        precip=("precipitation", "sum"), snow=("snowfall", "sum"))
    stormy = (daily["precip"] >= config.STORMY_PRECIP_MM) | (daily["snow"] >= config.STORMY_SNOW_CM)
    return stormy.rename("stormy_day")
