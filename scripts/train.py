"""Step 3: train the final models, forecast the test period, and write reports/results.md.

    python scripts/train.py

Trains on everything before TEST_START and forecasts everything after it, using only
information available the day before (lags >= 24h, calendar, events, weather *forecast*).

Run `python scripts/backtest.py --with-interval` first: its out-of-sample forecasts are used
to calibrate the forecast range, so the test period is never used for that either.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from taxi_forecast import config, model, reports  # noqa: E402
from taxi_forecast.features import FINAL_FEATURES, baseline_predictions  # noqa: E402

MODELS = {
    "Same hour last week": "pred_same_hour_last_week",
    "4-week average": "pred_4_week_average",
    "Gradient boosting": "pred",
}
FMT = {"MAE": "{:.2f}", "RMSE": "{:.2f}", "WAPE": "{:.1%}"}


def score_table(df):
    return pd.DataFrame({name: model.metrics(df["pickups"], df[col]) for name, col in MODELS.items()}).T


def main():
    t0 = time.time()
    df = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    train = model.training_rows(df[df["ts"] < config.TEST_START])
    test = df[df["ts"] >= config.TEST_START]
    print(f"Training on {len(train):,} rows, forecasting {len(test):,} rows...")

    nominal = config.INTERVAL[1] - config.INTERVAL[0]
    models = model.fit_point_and_interval(train, FINAL_FEATURES)
    print("Trees used:", {k: m.n_iter_ for k, m in models.items()})

    # Calibrate the forecast range on the backtest's out-of-sample forecasts (all before the test period)
    factors = None
    bt_path = config.PROCESSED_DIR / "backtest_predictions.parquet"
    if bt_path.exists():
        bt = pd.read_parquet(bt_path)
        if "lo" in bt:
            bt = bt[bt["ts"] < config.TEST_START]
            factors = model.fit_range_scaling(bt["pickups"], bt["pred"], bt["lo"], bt["hi"], nominal)
            print("Range scaling factors by forecast level:", factors)
    if factors is None:
        print("NOTE: forecast ranges not calibrated. Run `python scripts/backtest.py --with-interval` "
              "first, then rerun this script.")

    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"models": models, "features": FINAL_FEATURES, "range_factors": factors},
                config.MODELS_DIR / "models.joblib")

    forecast = model.predict(models, test, FINAL_FEATURES)
    raw_range = forecast[["lo", "hi"]].copy()
    if factors:
        model.apply_range_scaling(forecast, factors)
    preds = pd.concat([
        test[["ts", "zone", "borough", "pickups", "is_outage", "stormy_day"]],
        forecast,
        baseline_predictions(test),
    ], axis=1)
    preds.to_parquet(config.PROCESSED_DIR / "predictions.parquet", index=False)

    # ---- Evaluation (missing-data days excluded) ----
    ev = preds[~preds["is_outage"]]
    overall = score_table(ev).rename_axis("model")

    by_weather = []
    for label, part in [("Stormy days", ev[ev["stormy_day"]]), ("Other days", ev[~ev["stormy_day"]])]:
        if part.empty:
            continue
        row = {"days": part["ts"].dt.normalize().nunique()}
        row |= {f"{name} WAPE": model.metrics(part["pickups"], part[col])["WAPE"] for name, col in MODELS.items()}
        by_weather.append(pd.Series(row, name=label))
    by_weather = pd.DataFrame(by_weather)

    interval = model.interval_metrics(ev["pickups"], ev["lo"], ev["hi"])
    raw = model.interval_metrics(ev["pickups"], raw_range.loc[ev.index, "lo"], raw_range.loc[ev.index, "hi"])
    busy = ev["pred"] >= 20   # 2/3 of zone-hours are near-empty; there any sensible range includes 0
    busy_cov = model.interval_metrics(ev.loc[busy, "pickups"], ev.loc[busy, "lo"], ev.loc[busy, "hi"])["coverage"]
    busy_raw = model.interval_metrics(ev.loc[busy, "pickups"], raw_range.loc[ev[busy].index, "lo"],
                                      raw_range.loc[ev[busy].index, "hi"])["coverage"]
    busy_share = ev.loc[busy, "pickups"].sum() / ev["pickups"].sum()
    if factors:
        range_text = (f"Target: {nominal:.0%} of actual values inside the range.\n\n"
                      f"| | coverage, all zone-hours | coverage, busy zone-hours (forecast 20+) | average width (pickups) |\n"
                      f"|---|---|---|---|\n"
                      f"| Quantile models as trained | {raw['coverage']:.1%} | {busy_raw:.1%} | {raw['avg_width']:.1f} |\n"
                      f"| **Calibrated** (used everywhere) | **{interval['coverage']:.1%}** | **{busy_cov:.1%}** | "
                      f"{interval['avg_width']:.1f} |\n\n"
                      f"Busy zone-hours carry {busy_share:.0%} of trips. Coverage by demand level, and how often the actual "
                      "value falls below or above the range, is in reports/diagnostics.md.\n\n"
                      "The quantile models' ranges were too wide, so each range is scaled around the "
                      "forecast by a factor that depends on the forecast level, fit on the backtest months "
                      "(Oct 2023-Jan 2024), not on this test period. Factors: "
                      + ", ".join(f"{k}: {v:.2f}" for k, v in factors.items()) + ".")
    else:
        range_text = (f"Target: {nominal:.0%} of actual values inside the range.\n\n"
                      f"- Actual coverage: **{interval['coverage']:.1%}** (busy zone-hours, forecast 20+: {busy_cov:.1%})\n"
                      f"- Average width: {interval['avg_width']:.1f} pickups per zone-hour\n\n"
                      "Not calibrated: run `python scripts/backtest.py --with-interval` before this script.")

    ev = ev.assign(abs_err=(ev["pickups"] - ev["pred"]).abs(),
                   covered=ev["pickups"].between(ev["lo"], ev["hi"]))
    borough = ev.groupby("borough", observed=True).agg(
        pickups=("pickups", "sum"), abs_err=("abs_err", "sum"), coverage=("covered", "mean"))
    borough["WAPE"] = borough["abs_err"] / borough["pickups"]
    borough = borough[["pickups", "WAPE", "coverage"]].sort_values("pickups", ascending=False)

    daily = ev.groupby(ev["ts"].dt.normalize()).agg(
        actual=("pickups", "sum"), forecast=("pred", "sum"), abs_err=("abs_err", "sum"),
        stormy=("stormy_day", "first"))
    daily["WAPE"] = daily["abs_err"] / daily["actual"]
    daily = daily.drop(columns="abs_err")
    worst = daily.sort_values("WAPE", ascending=False).head(10).rename_axis("date")

    best_baseline = overall.drop("Gradient boosting")["WAPE"].min()
    improvement = 1 - overall.loc["Gradient boosting", "WAPE"] / best_baseline
    sections = [
        ("Setup", f"- Train: {train['ts'].min():%Y-%m-%d} to {train['ts'].max():%Y-%m-%d}\n"
                  f"- Test: {test['ts'].min():%Y-%m-%d} to {test['ts'].max():%Y-%m-%d}\n"
                  f"- Zones: {test['zone'].nunique()}, trip types: {', '.join(config.SERVICES)}\n"
                  f"- Features: {len(FINAL_FEATURES)} (lags, calendar, events, weather forecast)"),
        ("Overall accuracy (zone-hours)", reports.markdown_table(overall, FMT, index=True)
         + f"\n\nGradient boosting cuts WAPE by **{improvement:.0%}** relative to the best baseline."),
        ("Stormy vs. other days", reports.markdown_table(
            by_weather, {"days": "{:.0f}"} | {c: "{:.1%}" for c in by_weather.columns if "WAPE" in c}, index=True)),
        ("Forecast range", range_text),
        ("By borough", reports.markdown_table(borough, {"pickups": "{:,.0f}", "WAPE": "{:.1%}",
                                                        "coverage": "{:.1%}"}, index=True)),
        ("Hardest days", reports.markdown_table(worst, {"actual": "{:,.0f}", "forecast": "{:,.0f}",
                                                        "WAPE": "{:.1%}"}, index=True)),
    ]
    reports.write_report(config.REPORTS_DIR / "results.md", "Results: final holdout", sections)
    print(overall.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"Forecast range coverage: {interval['coverage']:.1%} overall, {busy_cov:.1%} in busy zone-hours "
          f"(target {nominal:.0%})")
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Next: python scripts/diagnostics.py, or python -m streamlit run app.py")


if __name__ == "__main__":
    main()
