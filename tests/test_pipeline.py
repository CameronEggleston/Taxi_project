"""Tests for the three pieces the results depend on most. Run with: python -m pytest"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from taxi_forecast import data, features, model

START, END = pd.Timestamp("2023-01-01"), pd.Timestamp("2023-03-12")   # 10 weeks
HOURS = pd.date_range(START, END, freq="h", inclusive="left")
ZONES = [1, 2, 3]


def make_hourly(seed=0):
    rng = np.random.default_rng(seed)
    rows = [pd.DataFrame({"ts": HOURS, "zone": z, "service": "yellow",
                          "pickups": rng.poisson(20 + 10 * z, len(HOURS))}) for z in ZONES]
    return pd.concat(rows, ignore_index=True)


def make_weather():
    return pd.DataFrame({"temperature_2m": 10.0, "precipitation": 0.0, "snowfall": 0.0,
                         "wind_speed_10m": 5.0}, index=HOURS)


def build(hourly, outage_days=()):
    lookup = pd.DataFrame({"LocationID": ZONES, "Borough": ["Manhattan", "Queens", "Bronx"]})
    no_events = pd.DataFrame(columns=["date", "name", "zone", "start_hour", "end_hour"])
    return features.build_feature_table(hourly, lookup, make_weather(), make_weather(), no_events,
                                        pd.DatetimeIndex(outage_days), START, END, zone_cutoff=END)


def test_lag_features_only_use_data_at_least_24_hours_old():
    """Changing demand from some moment on must not change any feature for the next 24 hours."""
    change_from = pd.Timestamp("2023-02-20 00:00")
    hourly = make_hourly()
    changed = hourly.copy()
    changed.loc[changed["ts"] >= change_from, "pickups"] += 1000

    before, after = build(hourly), build(changed)
    unaffected = before["ts"] < change_from + pd.Timedelta(hours=24)
    assert unaffected.sum() > 0
    pd.testing.assert_frame_equal(before.loc[unaffected, features.LAG_FEATURES],
                                  after.loc[unaffected, features.LAG_FEATURES])
    # ...and the test can fail: the first row after that window does see the change
    first_affected = before["ts"] == change_from + pd.Timedelta(hours=24)
    assert not before.loc[first_affected, "lag_24h"].equals(after.loc[first_affected, "lag_24h"])


def test_outage_days_are_not_used_inside_lags():
    hourly = make_hourly()
    outage = pd.Timestamp("2023-02-15")
    hourly.loc[hourly["ts"].dt.normalize() == outage, "pickups"] = 0
    table = build(hourly, outage_days=[outage])
    next_day = table[table["ts"].dt.normalize() == outage + pd.Timedelta(days=1)]
    assert (next_day["lag_24h"] > 0).all()          # replaced by the 4-week average, not the zeros
    assert table.loc[table["ts"].dt.normalize() == outage, "is_outage"].all()


def test_find_outage_days_flags_a_collapse_and_its_partial_neighbor():
    hourly = make_hourly()
    day = hourly["ts"].dt.normalize()
    hourly.loc[day == pd.Timestamp("2023-02-15"), "pickups"] = 0           # far below usual
    partial = day == pd.Timestamp("2023-02-16")
    hourly.loc[partial, "pickups"] = (hourly.loc[partial, "pickups"] * 0.5).astype(int)   # half a day's trips
    flagged = data.find_outage_days(hourly, threshold=0.3, neighbor_threshold=0.6, extra_days=[])
    assert list(flagged.index) == [pd.Timestamp("2023-02-15"), pd.Timestamp("2023-02-16")]


def test_find_outage_days_ignores_a_normal_series():
    assert data.find_outage_days(make_hourly(), threshold=0.3, neighbor_threshold=0.6, extra_days=[]).empty


def test_range_scaling_reaches_the_target_and_keeps_the_forecast_inside():
    rng = np.random.default_rng(1)
    pred = rng.uniform(0, 200, 20_000)
    actual = rng.poisson(pred)
    lo, hi = pred - 3 * np.sqrt(pred + 1), pred + 3 * np.sqrt(pred + 1)    # far too wide on purpose

    factors = model.fit_range_scaling(actual, pred, lo, hi, target=0.8)
    out = model.apply_range_scaling(pd.DataFrame({"pred": pred, "lo": lo, "hi": hi}), factors)

    level = np.digitize(pred, model.LEVEL_EDGES)
    for b, name in enumerate(model.LEVEL_NAMES):
        m = level == b
        if m.sum() < 1000:                 # too few rows to fit a factor: left at 1.0
            assert factors[name] == 1.0
            continue
        assert factors[name] < 1                                           # narrowed
        assert ((actual[m] >= out["lo"][m]) & (actual[m] <= out["hi"][m])).mean() >= 0.8
    assert (out["lo"] <= np.round(pred)).all() and (out["hi"] >= np.round(pred)).all()
    assert (out["lo"] >= 0).all()


def test_wape_is_total_absolute_error_over_total_actual():
    assert model.metrics([10, 0, 30], [12, 1, 25])["WAPE"] == 8 / 40
