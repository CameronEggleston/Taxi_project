"""Rolling-origin backtest: retrain before each month, then forecast that month."""
import pandas as pd

from . import config
from .features import baseline_predictions
from .model import fit_point_and_interval, interval_metrics, make_model, metrics, predict

PRED_COLUMNS = {
    "Same hour last week": "pred_same_hour_last_week",
    "4-week average": "pred_4_week_average",
    "Gradient boosting": "pred",
}


def rolling_backtest(df, features, months=None, with_interval=False):
    months = months or config.BACKTEST_MONTHS
    rows, all_preds = [], []
    for m in months:
        start = pd.Timestamp(m)                       # "2023-10" -> 2023-10-01
        end = start + pd.offsets.MonthBegin(1)
        train = df[(df["ts"] < start) & ~df["is_outage"]]
        test = df[(df["ts"] >= start) & (df["ts"] < end) & ~df["is_outage"]]
        if train.empty or test.empty:
            raise ValueError(f"No data for backtest month {m}. Check BACKTEST_MONTHS against MONTHS in config.py.")
        print(f"{m}: training on {train['ts'].min():%Y-%m-%d} to {train['ts'].max():%Y-%m-%d} "
              f"({len(train):,} rows), testing on {len(test):,} rows")

        if with_interval:
            models = fit_point_and_interval(train, features, verbose=False)
        else:
            models = {"point": make_model().fit(train[features], train["pickups"])}
        fold = pd.concat([test[["ts", "zone", "pickups"]], predict(models, test, features),
                          baseline_predictions(test)], axis=1)

        for name, col in PRED_COLUMNS.items():
            row = {"month": f"{start:%Y-%m}", "model": name, **metrics(fold["pickups"], fold[col]),
                   # Above 0: the model forecast more trips in total than happened
                   "bias": fold[col].sum() / fold["pickups"].sum() - 1}
            if name == "Gradient boosting" and with_interval:
                row.update(interval_metrics(fold["pickups"], fold["lo"], fold["hi"]))
            rows.append(row)
        all_preds.append(fold)

    return pd.DataFrame(rows), pd.concat(all_preds, ignore_index=True)


def worst_days(preds, n=10):
    """Days where gradient boosting did worst, with every model's daily WAPE for comparison."""
    day = preds["ts"].dt.normalize().rename("date")
    actual = preds.groupby(day)["pickups"].sum()
    out = pd.DataFrame({name: (preds[col] - preds["pickups"]).abs().groupby(day).sum() / actual
                        for name, col in PRED_COLUMNS.items()})
    out["GBT forecast vs actual"] = preds.groupby(day)["pred"].sum() / actual - 1
    return out.sort_values("Gradient boosting", ascending=False).head(n)
