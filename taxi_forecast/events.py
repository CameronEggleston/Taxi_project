"""Event features.

Recurring citywide events are computed from rules, so they work for any year.
Holidays are intentionally left out of this analysis.
Venue-specific events (Knicks/Rangers games and concerts at Madison Square Garden,
Yankees games, etc.) go in events_custom.csv. See the README for the format.
"""
import numpy as np
import pandas as pd

from . import config

SUNDAY = 6


def _nth_weekday(year, month, weekday, n):
    first = pd.Timestamp(year=year, month=month, day=1)
    return first + pd.Timedelta(days=(weekday - first.day_of_week) % 7 + 7 * (n - 1))


def _last_weekday(year, month, weekday):
    last = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return last - pd.Timedelta(days=(last.day_of_week - weekday) % 7)


def recurring_events(years):
    """Dates of big recurring NYC events that change travel patterns."""
    events = {name: [] for name in ["marathon", "pride_march", "st_patricks_parade", "halloween_parade"]}
    for y in years:
        events["marathon"].append(_nth_weekday(y, 11, SUNDAY, 1))            # first Sunday of November
        events["pride_march"].append(_last_weekday(y, 6, SUNDAY))            # last Sunday of June
        st_pat = pd.Timestamp(year=y, month=3, day=17)                       # moved to Saturday if the 17th is a Sunday
        events["st_patricks_parade"].append(st_pat - pd.Timedelta(days=1) if st_pat.day_of_week == SUNDAY else st_pat)
        events["halloween_parade"].append(pd.Timestamp(year=y, month=10, day=31))
    return events


def daily_event_features(start, end):
    """One row per date with event flags."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    dates = pd.date_range(start, end, freq="D", inclusive="left")
    out = pd.DataFrame(index=dates)
    for name, event_dates in recurring_events(range(int(start.year), int(end.year) + 1)).items():
        out[f"event_{name}"] = dates.isin(pd.DatetimeIndex(event_dates)).astype(int)
    out.index.name = "date"
    return out


def load_custom_events(path=None):
    """Read events_custom.csv: date, name, zone (blank = citywide), start_hour, end_hour."""
    path = path or config.CUSTOM_EVENTS_FILE
    columns = ["date", "name", "zone", "start_hour", "end_hour"]
    if not path.exists():
        return pd.DataFrame(columns=columns)
    events = pd.read_csv(path, comment="#")
    if events.empty:
        return pd.DataFrame(columns=columns)
    events["date"] = pd.to_datetime(events["date"])
    events["zone"] = pd.to_numeric(events["zone"], errors="coerce")
    events["start_hour"] = events["start_hour"].fillna(0).astype(int)
    events["end_hour"] = events["end_hour"].fillna(23).astype(int)
    return events


def custom_event_features(panel, events):
    """Flag zone-hours near a custom event. Crowds arrive ~1h before and leave up to ~2h after."""
    in_zone = np.zeros(len(panel), dtype=np.int8)
    citywide = np.zeros(len(panel), dtype=np.int8)
    if len(events):
        date = panel["ts"].dt.normalize().to_numpy()
        hour = panel["ts"].dt.hour.to_numpy()
        zone = panel["zone"].to_numpy()
        for e in events.itertuples():
            window = (date == np.datetime64(e.date)) & (hour >= e.start_hour - 1) & (hour <= e.end_hour + 2)
            if pd.isna(e.zone):
                citywide |= window
            else:
                in_zone |= window & (zone == int(e.zone))
    return pd.DataFrame({"custom_event_zone": in_zone, "custom_event_citywide": citywide}, index=panel.index)
