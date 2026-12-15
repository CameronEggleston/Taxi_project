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
| Gradient boosting | 3.09 | 10.67 | 18.0% |

Gradient boosting cuts WAPE by **2%** relative to the best baseline.

## Stormy vs. other days

|  | days | Same hour last week WAPE | 4-week average WAPE | Gradient boosting WAPE |
|---|---|---|---|---|
| Stormy days | 9 | 25.5% | 21.8% | 22.4% |
| Other days | 51 | 21.0% | 17.7% | 17.1% |

## Forecast range

Target: 80% of actual values inside the range.

| | coverage, all zone-hours | coverage, busy zone-hours (forecast 20+) | average width (pickups) |
|---|---|---|---|
| Quantile models as trained | 88.5% | 85.1% | 18.6 |
| **Calibrated** (used everywhere) | **81.6%** | **84.3%** | 17.4 |

Busy zone-hours carry 93% of trips. Coverage by demand level, and how often the actual value falls below or above the range, is in reports/diagnostics.md.

The quantile models' ranges were too wide, so each range is scaled around the forecast by a factor that depends on the forecast level, fit on the backtest months (Oct 2023-Jan 2024), not on this test period. Factors: under 1: 0.10, 1 to 5: 0.70, 5 to 20: 0.77, 20 to 100: 0.90, 100+: 1.00.

## By borough

| borough | pickups | WAPE | coverage |
|---|---|---|---|
| Manhattan | 5,770,791 | 16.3% | 81.2% |
| Queens | 559,667 | 24.5% | 81.2% |
| Brooklyn | 79,013 | 74.1% | 76.2% |
| Bronx | 16,430 | 120.0% | 82.2% |
| EWR | 134 | 180.6% | 91.5% |
| Staten Island | 133 | 692.2% | 99.5% |

## Hardest days

| date | actual | forecast | stormy | WAPE |
|---|---|---|---|---|
| 2024-02-13 | 67,932 | 101,431 | True | 53.5% |
| 2024-02-19 | 74,669 | 87,150 | False | 36.7% |
| 2024-02-27 | 114,109 | 94,253 | False | 25.6% |
| 2024-02-14 | 119,627 | 97,628 | False | 24.2% |
| 2024-03-09 | 131,905 | 106,724 | True | 24.2% |
| 2024-03-23 | 119,091 | 116,499 | True | 23.9% |
| 2024-03-10 | 99,279 | 98,582 | False | 23.4% |
| 2024-03-06 | 127,344 | 105,594 | True | 22.7% |
| 2024-02-11 | 93,815 | 88,360 | False | 22.3% |
| 2024-03-30 | 110,177 | 121,185 | False | 21.8% |
