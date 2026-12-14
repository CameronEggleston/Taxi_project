"""Models and metrics."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config


def make_model(quantile=None, **overrides):
    """Squared-error loss for the point forecast, quantile loss for the range.

    Why not Poisson loss, the textbook choice for counts? With all zones included, many
    zone-hours are near zero. scikit-learn's Poisson boosting then becomes numerically
    unstable (tiny curvature values make leaf updates explode, giving predictions like
    1e+95) and it has no max_delta_step guard like XGBoost. Squared error is stable,
    fast, and doesn't bias the citywide total. Poisson worked in the starter notebook
    only because it used the 30 busiest zones.
    """
    params = {**config.GBT_PARAMS, **overrides}
    if quantile is None:
        return HistGradientBoostingRegressor(loss="squared_error", categorical_features="from_dtype", **params)
    return HistGradientBoostingRegressor(loss="quantile", quantile=quantile,
                                         categorical_features="from_dtype", **params)


def training_rows(df):
    return df[~df["is_outage"]]


def fit_point_and_interval(train, features, quantiles=None, verbose=True):
    lo_q, hi_q = quantiles or config.INTERVAL
    models = {}
    for name, q in [("point", None), ("lo", lo_q), ("hi", hi_q)]:
        if verbose:
            print(f"  training {name} model..." + ("" if q is None else f" (quantile {q})"))
        models[name] = make_model(q).fit(train[features], train["pickups"])
    return models


def predict(models, df, features):
    point = np.clip(models["point"].predict(df[features]), 0, None)
    out = pd.DataFrame({"pred": point}, index=df.index)
    if "lo" in models:
        lo = np.clip(models["lo"].predict(df[features]), 0, None)
        hi = models["hi"].predict(df[features])
        # Separate quantile models can cross; keep lo <= point <= hi
        out["lo"] = np.minimum(lo, point)
        out["hi"] = np.maximum(hi, point)
    return out


def metrics(actual, pred):
    actual, pred = np.asarray(actual, dtype=float), np.asarray(pred, dtype=float)
    err = actual - pred
    return {
        "MAE": np.abs(err).mean(),
        "RMSE": np.sqrt((err ** 2).mean()),
        "WAPE": np.abs(err).sum() / actual.sum(),
    }


def interval_metrics(actual, lo, hi):
    actual, lo, hi = (np.asarray(x, dtype=float) for x in (actual, lo, hi))
    return {
        "coverage": ((actual >= lo) & (actual <= hi)).mean(),
        "avg_width": (hi - lo).mean(),
    }


# ---- Calibrating the forecast range --------------------------------------------
# The quantile models' ranges turned out too wide (about 89% of actuals inside an "80%" range).
# Each range is stretched or shrunk around the point forecast by a factor chosen so the target share
# of actual values falls inside. The factor depends on the forecast level, because quiet and busy
# zone-hours behave differently. The factors are fit on out-of-sample backtest forecasts, never on
# the test period.
LEVEL_EDGES = [1, 5, 20, 100]   # forecast levels: <1, 1-5, 5-20, 20-100, 100+ pickups
LEVEL_NAMES = ["under 1", "1 to 5", "5 to 20", "20 to 100", "100+"]


def _scaled_range(pred, lo, hi, factor):
    """Pickups are whole numbers, so the calibrated range is too (it's what the app shows)."""
    return np.round(np.clip(pred - factor * (pred - lo), 0, None)), np.round(pred + factor * (hi - pred))


def fit_range_scaling(actual, pred, lo, hi, target, min_rows=1000):
    """One factor per forecast level: the smallest that puts at least `target` of actuals inside."""
    actual, pred, lo, hi = (np.asarray(x, dtype=float) for x in (actual, pred, lo, hi))
    level = np.digitize(pred, LEVEL_EDGES)
    grid = np.round(np.arange(0.1, 5.0001, 0.01), 2)
    factors = {}
    for b, name in enumerate(LEVEL_NAMES):
        m = level == b
        factors[name] = 1.0
        if m.sum() < min_rows:
            continue
        for f in grid:   # coverage only grows with the factor, so the first one that's enough is the tightest
            l, h = _scaled_range(pred[m], lo[m], hi[m], f)
            if ((actual[m] >= l) & (actual[m] <= h)).mean() >= target:
                factors[name] = float(f)
                break
        else:
            factors[name] = float(grid[-1])
    return factors


def apply_range_scaling(out, factors):
    """Rescale the lo/hi columns of predict()'s output in place."""
    pred = out["pred"].to_numpy(float)
    f = np.array([factors[LEVEL_NAMES[b]] for b in np.digitize(pred, LEVEL_EDGES)])
    out["lo"], out["hi"] = _scaled_range(pred, out["lo"].to_numpy(float), out["hi"].to_numpy(float), f)
    return out
