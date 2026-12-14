"""Step 3: rolling backtest to check the results hold up across several months.

    python scripts/backtest.py                  # point forecasts only (faster)
    python scripts/backtest.py --with-interval  # also checks forecast-range coverage each month
    python scripts/backtest.py --drop month     # try the model without some features

Use these months (not the Feb-Mar 2024 test period) to decide on feature changes, so the
test period stays a fair final check.

For each month in BACKTEST_MONTHS, retrains on all earlier data and forecasts that month.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from taxi_forecast import config, reports  # noqa: E402
from taxi_forecast.backtest import rolling_backtest, worst_days  # noqa: E402
from taxi_forecast.features import FINAL_FEATURES  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-interval", action="store_true")
    parser.add_argument("--drop", nargs="+", default=[], metavar="FEATURE",
                        help="leave these features out, e.g. --drop month")
    args = parser.parse_args()

    unknown = set(args.drop) - set(FINAL_FEATURES)
    if unknown:
        parser.error(f"not in FINAL_FEATURES: {', '.join(sorted(unknown))}")
    features = [f for f in FINAL_FEATURES if f not in args.drop]
    name = "backtest" + "".join(f"_without_{f}" for f in args.drop)   # don't overwrite the main results

    t0 = time.time()
    df = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    scores, preds = rolling_backtest(df, features, with_interval=args.with_interval)
    scores.to_csv(config.REPORTS_DIR / f"{name}.csv", index=False)
    preds.to_parquet(config.PROCESSED_DIR / f"{name}_predictions.parquet", index=False)

    wape = scores.pivot(index="month", columns="model", values="WAPE")
    summary = wape.agg(["mean", "std", "min", "max"]).T
    wins = (wape["Gradient boosting"] < wape.drop(columns="Gradient boosting").min(axis=1)).sum()
    bias = scores.pivot(index="month", columns="model", values="bias")
    worst = worst_days(preds)

    sections = [
        ("Setup", f"Features: {len(features)}" + (f" (left out: {', '.join(args.drop)})" if args.drop else "")),
        ("WAPE by month", reports.markdown_table(wape, {c: "{:.1%}" for c in wape.columns}, index=True)),
        ("Summary", reports.markdown_table(summary, {c: "{:.1%}" for c in summary.columns}, index=True)
         + f"\n\nGradient boosting beat both baselines in **{wins} of {len(wape)}** months."),
        ("Total forecast vs actual by month",
         "Above 0%: more trips forecast than happened. A model that is consistently off in one "
         "direction for a month has learned a level that no longer holds.\n\n"
         + reports.markdown_table(bias, {c: "{:+.1%}" for c in bias.columns}, index=True)),
        ("Gradient boosting's worst days", "Daily WAPE of each model on the days gradient boosting did worst.\n\n"
         + reports.markdown_table(worst, {c: ("{:+.1%}" if "vs" in c else "{:.1%}") for c in worst.columns},
                                  index=True)),
    ]
    if args.with_interval:
        cov = scores[scores["model"] == "Gradient boosting"].set_index("month")[["coverage", "avg_width"]]
        sections.append(("Forecast range by month", reports.markdown_table(
            cov, {"coverage": "{:.1%}", "avg_width": "{:.1f}"}, index=True)))
    reports.write_report(config.REPORTS_DIR / f"{name}.md", "Rolling backtest", sections)
    print(wape.to_string(float_format=lambda x: f"{x:.1%}"))
    print("\nTotal forecast vs actual:")
    print(bias.to_string(float_format=lambda x: f"{x:+.1%}"))
    print(f"\nReport: reports/{name}.md")
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Next: python scripts/train.py")


if __name__ == "__main__":
    main()
