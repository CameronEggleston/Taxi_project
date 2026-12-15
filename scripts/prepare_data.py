"""Step 1: download everything, check data quality, and build the feature table.

    python scripts/prepare_data.py

Outputs:
    data/processed/hourly_counts.parquet   pickups per zone, hour and trip type
    data/processed/features.parquet        the model-ready zone x hour table
    data/taxi_zones.geojson                zone shapes for the map
    reports/data_quality.md                what was cleaned and why
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from taxi_forecast import config, data, events, features, reports, weather  # noqa: E402


def main():
    t0 = time.time()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Downloading trips for {', '.join(config.SERVICES)}, "
          f"{config.MONTHS[0]} to {config.MONTHS[-1]}...")
    data.download_trips()
    zones = data.load_zones()
    data.build_zone_geojson()

    print("[2/5] Loading weather...")
    observed = weather.load_weather("observed")
    forecast = weather.load_weather("forecast")

    print("[3/5] Checking data quality and counting pickups per hour...")
    quality = data.data_quality()
    hourly = data.hourly_counts()
    hourly.to_parquet(config.PROCESSED_DIR / "hourly_counts.parquet", index=False)
    outages = data.find_outage_days(hourly)
    if len(outages):
        print(f"  Found {len(outages)} day(s) with suspiciously few trips (likely missing data): "
              + ", ".join(f"{d:%Y-%m-%d}" for d in outages.index))
    low_days = data.low_days_not_flagged(hourly, outages)
    if len(low_days):
        print(f"  {len(low_days)} other unusually low day(s), kept as real demand (see reports/data_quality.md): "
              + ", ".join(f"{d:%Y-%m-%d} ({r:.0%})" for d, r in low_days["ratio"].items()))

    print("[4/5] Building features...")
    # Pick zones using only data from before the first forecast (backtest months included)
    zone_cutoff = min(pd.Timestamp(config.TEST_START), *(pd.Timestamp(m) for m in config.BACKTEST_MONTHS))
    table = features.build_feature_table(
        hourly, zones, observed, forecast, events.load_custom_events(), outages.index,
        config.START, config.END, zone_cutoff, config.ZONES)
    table.to_parquet(config.PROCESSED_DIR / "features.parquet", index=False)
    print(f"  {len(table):,} rows = {table['zone'].nunique()} zones x "
          f"{table['ts'].nunique():,} hours, {len(features.FINAL_FEATURES)} features")

    print("[5/5] Writing reports/data_quality.md...")
    kept = hourly.groupby("service")["pickups"].sum().rename("trips_kept")
    quality = quality.merge(kept, left_on="service", right_index=True)
    quality["share_removed"] = 1 - quality["trips_kept"] / quality["trips"]
    count_cols = [c for c in quality.columns if c not in ("service", "share_removed")]
    fmt = {c: "{:,.0f}" for c in count_cols} | {"share_removed": "{:.2%}"}

    shares = quality.set_index("service")[count_cols[1:-1]].div(quality.set_index("service")["trips"], axis=0)
    weather_missing = pd.DataFrame({
        "observed": observed.isna().mean(), "forecast": forecast.isna().mean()}).rename_axis("variable")

    stormy = weather.stormy_days(observed)
    sections = [
        ("Settings", f"- Months: {config.MONTHS[0]} to {config.MONTHS[-1]}\n"
                     f"- Trip types: {', '.join(config.SERVICES)}\n"
                     f"- Zones: {table['zone'].nunique()} ({config.ZONES})"),
        ("Records checked", reports.markdown_table(quality, fmt)),
        ("Share of records with each problem", reports.markdown_table(
            shares, {c: "{:.2%}" for c in shares.columns}, index=True)),
        ("Days with missing data",
         ("These days have far fewer trips than the same weekday in the previous 4 weeks, which "
          "almost always means records are missing rather than demand collapsing. They are "
          "excluded from training and evaluation. Inside lag features they're replaced by the average of the same hour over the previous 4 weeks.\n\n"
          + reports.markdown_table(outages, {"trips": "{:,.0f}", "typical_trips": "{:,.0f}",
                                             "ratio": "{:.1%}"}, index=True))
         if len(outages) else "None found."),
        ("Other unusually low days (kept as real demand)",
         ("Below 60% of the same weekday over the previous 4 weeks, but not flagged above. Storms and "
          "holidays can do this; so can partly missing records (e.g. one meter vendor's trips missing). "
          "If a day here has no obvious real cause, add it to EXTRA_OUTAGE_DAYS in config.py and rerun. "
          "A missing-data day the model trains on as real can make it forecast the same collapse on "
          "similar days later.\n\n"
          + reports.markdown_table(low_days, {"trips": "{:,.0f}", "typical_trips": "{:,.0f}",
                                              "ratio": "{:.1%}"}, index=True))
         if len(low_days) else "None."),
        ("Weather data", f"Stormy days (≥{config.STORMY_PRECIP_MM:g} mm rain or ≥{config.STORMY_SNOW_CM:g} cm snow): "
                         f"{int(stormy.sum())} of {len(stormy)}.\n\nShare of hours with missing weather values:\n\n"
                         + reports.markdown_table(weather_missing, {"observed": "{:.1%}", "forecast": "{:.1%}"},
                                                  index=True)),
    ]
    reports.write_report(config.REPORTS_DIR / "data_quality.md", "Data quality", sections)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Next: python scripts/backtest.py --with-interval")


if __name__ == "__main__":
    main()
