# Results: final holdout

_Generated automatically; rerun the scripts to update._

## Setup

- Train: 2023-01-29 to 2024-01-31
- Test: 2024-02-01 to 2024-03-31
- Zones: 260, trip types: yellow, green
- Features: 23 (lags, calendar, events, weather forecast)

## Overall accuracy (zone-hours)

| model | MAE | RMSE | WAPE |
|---|---|---|---|
| Same hour last week | 3.73 | 12.81 | 21.7% |
| 4-week average | 3.15 | 10.83 | 18.4% |
| Gradient boosting | 3.09 | 10.65 | 18.0% |

Gradient boosting cuts WAPE by **2%** relative to the best baseline.

## Stormy vs. other days

|  | days | Same hour last week WAPE | 4-week average WAPE | Gradient boosting WAPE |
|---|---|---|---|---|
| Stormy days | 9 | 25.5% | 21.8% | 22.2% |
| Other days | 51 | 21.0% | 17.7% | 17.2% |

## Forecast range

Target: 80% of actual values inside the range.

| | coverage, all zone-hours | coverage, busy zone-hours (forecast 20+) | average width (pickups) |
|---|---|---|---|
| Quantile models as trained | 89.1% | 86.1% | 19.9 |
| **Calibrated** (used everywhere) | **81.9%** | **85.9%** | 18.9 |

Busy zone-hours carry 93% of trips. In near-empty ones the actual count is usually 0 and any sensible range includes 0, so their coverage stays above the target.

The quantile models' ranges were too wide, so each range is scaled around the forecast by a factor that depends on the forecast level, fit on the backtest months (Oct 2023-Jan 2024), not on this test period. Factors: under 1: 0.10, 1 to 5: 0.70, 5 to 20: 0.77, 20 to 100: 0.91, 100+: 1.03.

## By borough

| borough | pickups | WAPE | coverage |
|---|---|---|---|
| Manhattan | 5,770,791 | 16.3% | 82.5% |
| Queens | 559,667 | 24.4% | 81.3% |
| Brooklyn | 79,013 | 74.0% | 76.2% |
| Bronx | 16,430 | 119.5% | 82.1% |
| EWR | 134 | 182.1% | 91.5% |
| Staten Island | 133 | 626.2% | 99.5% |

## Hardest days

| date | actual | forecast | stormy | WAPE |
|---|---|---|---|---|
| 2024-02-13 | 67,932 | 99,737 | True | 51.3% |
| 2024-02-19 | 74,669 | 86,564 | False | 36.4% |
| 2024-02-27 | 114,109 | 93,971 | False | 25.5% |
| 2024-02-14 | 119,627 | 97,235 | False | 24.3% |
| 2024-03-23 | 119,091 | 116,282 | True | 23.9% |
| 2024-03-09 | 131,905 | 107,347 | True | 23.8% |
| 2024-03-10 | 99,279 | 100,027 | False | 23.3% |
| 2024-02-11 | 93,815 | 88,220 | False | 22.4% |
| 2024-03-06 | 127,344 | 106,593 | True | 22.0% |
| 2024-03-30 | 110,177 | 120,851 | False | 21.8% |
