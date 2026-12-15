"""Step 4 (optional): deeper checks on the results, written to reports/diagnostics.md.

    python scripts/diagnostics.py

Run after backtest.py --with-interval and train.py. It answers the questions a headline number hides:
  1. Is the gain over the best simple baseline bigger than day-to-day noise?
  2. Where does the forecast range hold, and on which side does it miss?
  3. Does the model beat the simple baseline in every borough?
  4. Does it beat stronger simple baselines (a level-adjusted average, a linear model)?
  5. What would holiday features add? (An experiment: the shipped model doesn't use them.)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pandas.tseries.holiday import USFederalHolidayCalendar  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

from taxi_forecast import config, model, reports  # noqa: E402
from taxi_forecast.backtest import rolling_backtest  # noqa: E402
from taxi_forecast.features import FINAL_FEATURES, LAG_FEATURES  # noqa: E402

HOLIDAY_FEATURES = ["holiday", "holiday_eve", "holiday_after"]
PCT = "{:.1%}"


def wape(actual, pred):
    return np.abs(np.asarray(actual, float) - np.asarray(pred, float)).sum() / np.asarray(actual, float).sum()


# ---- 1. Is the gain bigger than noise? ----------------------------------------------------------
def paired_day_bootstrap(preds, col_a, col_b, n=5000, seed=42):
    """Resample whole days (errors within a day are correlated) and recompute WAPE(a) - WAPE(b)."""
    day = preds["ts"].dt.normalize()
    daily = pd.DataFrame({
        "actual": preds.groupby(day)["pickups"].sum(),
        "a": (preds[col_a] - preds["pickups"]).abs().groupby(day).sum(),
        "b": (preds[col_b] - preds["pickups"]).abs().groupby(day).sum(),
    })
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(daily), size=(n, len(daily)))
    actual, a, b = (daily[c].to_numpy()[idx].sum(axis=1) for c in ["actual", "a", "b"])
    diff = a / actual - b / actual
    return {
        "days": len(daily),
        "difference": daily["a"].sum() / daily["actual"].sum() - daily["b"].sum() / daily["actual"].sum(),
        "low": np.quantile(diff, 0.025),
        "high": np.quantile(diff, 0.975),
        "days model better": int((daily["a"] < daily["b"]).sum()),
    }


# ---- 2. Where does the range hold? ----------------------------------------------------------------
def range_row(part):
    below = (part["pickups"] < part["lo"]).mean()
    above = (part["pickups"] > part["hi"]).mean()
    return {"zone-hours": len(part), "share of trips": np.nan, "inside": 1 - below - above,
            "actual below range": below, "actual above range": above,
            "zero-width ranges": (part["hi"] == part["lo"]).mean()}


def range_breakdown(ev):
    level = np.digitize(ev["pred"].to_numpy(float), model.LEVEL_EDGES)
    groups = [("All zone-hours", ev), ("Actual count is 0", ev[ev["pickups"] == 0]),
              ("Actual count above 0", ev[ev["pickups"] > 0])]
    groups += [(f"Forecast {name}", ev[level == b]) for b, name in enumerate(model.LEVEL_NAMES)]
    rows = []
    for label, part in groups:
        row = range_row(part)
        row["share of trips"] = part["pickups"].sum() / ev["pickups"].sum()
        rows.append(pd.Series(row, name=label))
    return pd.DataFrame(rows)


# ---- 4. Stronger simple baselines -------------------------------------------------------------------
def level_adjusted_average(df):
    """4-week average scaled by how yesterday's citywide total compared with its own 4-week average.

    Uses only the day before the target day. Missing-data days get no adjustment."""
    day = df["ts"].dt.normalize()
    daily = pd.DataFrame({"actual": df.groupby(day)["pickups"].sum(),
                          "usual": df.groupby(day)["same_hour_mean_4w"].sum(),
                          "outage": df.groupby(day)["is_outage"].first()})
    ratio = (daily["actual"] / daily["usual"]).where(~daily["outage"]).clip(0.5, 1.5)
    ratio = ratio.reindex(pd.date_range(ratio.index.min(), ratio.index.max(), freq="D")).shift(1).fillna(1.0)
    return (df["same_hour_mean_4w"].fillna(df["lag_24h"]).fillna(0) * day.map(ratio).fillna(1.0)).clip(lower=0)


def ridge_matrix(df):
    """The model's own lag features plus hour and weekday as dummies. Missing lags use the 4-week average."""
    lags = df[LAG_FEATURES].apply(lambda s: s.fillna(df["same_hour_mean_4w"])).fillna(0)
    dummies = pd.get_dummies(df["hour"].astype(int), prefix="h").join(
        pd.get_dummies(df["dayofweek"].astype(int), prefix="d"))
    for c in [f"h_{h}" for h in range(24)] + [f"d_{d}" for d in range(7)]:
        if c not in dummies:
            dummies[c] = False
    return np.hstack([lags.to_numpy(np.float32), dummies[sorted(dummies.columns)].to_numpy(np.float32)])


def ridge_forecast(train, test):
    train = train[~train["is_outage"]]
    fit = Ridge(alpha=1.0).fit(ridge_matrix(train), train["pickups"])
    return np.clip(fit.predict(ridge_matrix(test)), 0, None)


def periods(df):
    """(label, train rows, test rows) for each backtest month and the final test period."""
    out = []
    for m in config.BACKTEST_MONTHS:
        start = pd.Timestamp(m)
        end = start + pd.offsets.MonthBegin(1)
        out.append((f"{start:%b %Y}", df[df["ts"] < start], df[(df["ts"] >= start) & (df["ts"] < end) & ~df["is_outage"]]))
    out.append(("Final test", df[df["ts"] < config.TEST_START], df[(df["ts"] >= config.TEST_START) & ~df["is_outage"]]))
    return out


# ---- 5. Holiday experiment --------------------------------------------------------------------------
def add_holiday_features(df):
    """US federal holidays, known years ahead. One shared flag, so a holiday seen once still teaches the next."""
    holidays = USFederalHolidayCalendar().holidays(start=df["ts"].min(), end=df["ts"].max() + pd.Timedelta(days=2))
    day = df["ts"].dt.normalize()
    df = df.copy()
    df["holiday"] = day.isin(holidays).astype("int8")
    df["holiday_eve"] = (day + pd.Timedelta(days=1)).isin(holidays).astype("int8")
    df["holiday_after"] = (day - pd.Timedelta(days=1)).isin(holidays).astype("int8")
    return df


def main():
    t0 = time.time()
    df = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    test = pd.read_parquet(config.PROCESSED_DIR / "predictions.parquet")
    test = test[~test["is_outage"]]
    backtest = pd.read_parquet(config.PROCESSED_DIR / "backtest_predictions.parquet")

    # 1. Noise check
    print("[1/5] Bootstrap of the gain over the 4-week average...")
    boot = pd.DataFrame({
        "Final test (Feb-Mar 2024)": paired_day_bootstrap(test, "pred", "pred_4_week_average"),
        "Backtest (Oct 2023-Jan 2024)": paired_day_bootstrap(backtest, "pred", "pred_4_week_average"),
    }).T
    boot["days"] = boot["days"].astype(int)
    boot["days model better"] = boot["days model better"].astype(int)
    points = "{:+.2%}"

    # 2. Range
    print("[2/5] Forecast range breakdown...")
    ranges = range_breakdown(test)

    # 3. Boroughs
    print("[3/5] By borough...")
    borough = test.groupby("borough", observed=True).apply(lambda g: pd.Series({
        "pickups": g["pickups"].sum(),
        "4-week average": wape(g["pickups"], g["pred_4_week_average"]),
        "Gradient boosting": wape(g["pickups"], g["pred"]),
    }), include_groups=False).sort_values("pickups", ascending=False)
    borough["model better"] = np.where(borough["Gradient boosting"] < borough["4-week average"], "yes", "no")

    # 4. Stronger baselines
    print("[4/5] Stronger simple baselines...")
    df["pred_level_adjusted"] = level_adjusted_average(df)
    gbt = pd.concat([backtest[["ts", "zone", "pred"]], test[["ts", "zone", "pred"]]]).set_index(["ts", "zone"])["pred"]
    rows = []
    for label, train, part in periods(df):
        key = pd.MultiIndex.from_frame(part[["ts", "zone"]])
        rows.append(pd.Series({
            "4-week average": wape(part["pickups"], part["same_hour_mean_4w"].fillna(part["lag_24h"]).fillna(0)),
            "Level-adjusted 4-week average": wape(part["pickups"], part["pred_level_adjusted"]),
            "Ridge regression on the lags": wape(part["pickups"], ridge_forecast(train, part)),
            "Gradient boosting": wape(part["pickups"], gbt.reindex(key).to_numpy()),
        }, name=label))
    baselines = pd.DataFrame(rows)
    baselines.loc["Backtest average"] = baselines.drop(index="Final test").mean()
    baselines = baselines.loc[[i for i in baselines.index if i != "Final test"] + ["Final test"]]

    # 5. Holidays
    print("[5/5] Holiday experiment (retrains the model for each backtest month and the test period)...")
    dfh = add_holiday_features(df)
    features = FINAL_FEATURES + HOLIDAY_FEATURES
    scores, _ = rolling_backtest(dfh, features)
    with_h = scores[scores["model"] == "Gradient boosting"].set_index("month")["WAPE"]
    without_h = backtest.groupby(backtest["ts"].dt.strftime("%Y-%m")).apply(
        lambda g: wape(g["pickups"], g["pred"]), include_groups=False)
    train = model.training_rows(dfh[dfh["ts"] < config.TEST_START])
    part = dfh[(dfh["ts"] >= config.TEST_START) & ~dfh["is_outage"]]
    fit = model.make_model().fit(train[features], train["pickups"])
    holiday = pd.DataFrame({"Shipped model (no holidays)": without_h, "With holiday flags": with_h})
    holiday.loc["Backtest average"] = holiday.mean()
    holiday.loc["Final test"] = [wape(test["pickups"], test["pred"]),
                                 wape(part["pickups"], np.clip(fit.predict(part[features]), 0, None))]

    t, b = boot.iloc[0], boot.iloc[1]
    sections = [
        ("1. Is the gain over the 4-week average bigger than noise?",
         "WAPE of gradient boosting minus WAPE of the 4-week average, in percentage points (below 0: the model "
         "is better). The range is a 95% interval from resampling whole days 5,000 times, because errors "
         "within a day move together.\n\n"
         + reports.markdown_table(boot, {"difference": points, "low": points, "high": points}, index=True)
         + f"\n\nOn the final test the interval runs from {t['low']:+.2%} to {t['high']:+.2%}"
         + (", which includes 0: the gain there is not distinguishable from noise."
            if t["low"] < 0 < t["high"] else ", which excludes 0.")
         + f" In the backtest it runs from {b['low']:+.2%} to {b['high']:+.2%}"
         + (", which includes 0." if b["low"] < 0 < b["high"] else ", which excludes 0.")
         + " The backtest months were also used to make feature decisions, so that figure is optimistic."),
        ("2. Where does the 80% range hold?",
         "Final test period, calibrated range. The target is 80% inside, with 10% of actual values below and "
         "10% above.\n\n"
         + reports.markdown_table(ranges, {"zone-hours": "{:,.0f}", "share of trips": PCT, "inside": PCT,
                                           "actual below range": PCT, "actual above range": PCT,
                                           "zero-width ranges": PCT}, index=True)
         + f"\n\n{ranges.loc['All zone-hours', 'zero-width ranges']:.0%} of the ranges are 0 to 0, almost all "
           "in zone-hours with no pickups, where that is usually right. Where there were pickups, "
           f"{ranges.loc['Actual count above 0', 'inside']:.0%} of actual values fall inside the range, "
           f"{ranges.loc['Actual count above 0', 'actual below range']:.0%} fall below it and "
           f"{ranges.loc['Actual count above 0', 'actual above range']:.0%} above it."),
        ("3. Does the model beat the 4-week average in every borough?",
         "WAPE on the final test period. Above 100% is worse than forecasting zero everywhere.\n\n"
         + reports.markdown_table(borough, {"pickups": "{:,.0f}", "4-week average": PCT,
                                            "Gradient boosting": PCT}, index=True)),
        ("4. Stronger simple baselines",
         "The 4-week average knows nothing about the last few days, while the model has yesterday's demand. "
         "Two fairer comparisons: the 4-week average scaled by how yesterday's citywide total compared with "
         "its own 4-week average, and a ridge regression on the same lag features plus hour and weekday. "
         "WAPE, lower is better.\n\n"
         + reports.markdown_table(baselines, {c: PCT for c in baselines.columns}, index=True)),
        ("5. What would holiday features add?",
         "An experiment, not the shipped model: three flags (US federal holiday, the day before, the day "
         "after) added to the final features and judged on the backtest months. WAPE, lower is better.\n\n"
         + reports.markdown_table(holiday, {c: PCT for c in holiday.columns}, index=True)),
    ]
    reports.write_report(config.REPORTS_DIR / "diagnostics.md", "Diagnostics: checks behind the headline numbers",
                         sections)
    print(f"Done in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
