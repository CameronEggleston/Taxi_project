# Diagnostics: checks behind the headline numbers

_Generated automatically; rerun the scripts to update._

## 1. Is the gain over the 4-week average bigger than noise?

WAPE of gradient boosting minus WAPE of the 4-week average, in percentage points (below 0: the model is better). The range is a 95% interval from resampling whole days 5,000 times, because errors within a day move together.

|  | days | difference | low | high | days model better |
|---|---|---|---|---|---|
| Final test (Feb-Mar 2024) | 60 | -0.40% | -0.84% | +0.05% | 39 |
| Backtest (Oct 2023-Jan 2024) | 123 | -3.79% | -4.96% | -2.77% | 104 |

On the final test the interval runs from -0.84% to +0.05%, which includes 0: the gain there is not distinguishable from noise. In the backtest it runs from -4.96% to -2.77%, which excludes 0. The backtest months were also used to make feature decisions, so that figure is optimistic.

## 2. Where does the 80% range hold?

Final test period, calibrated range. The target is 80% inside, with 10% of actual values below and 10% above.

|  | zone-hours | share of trips | inside | actual below range | actual above range | zero-width ranges |
|---|---|---|---|---|---|---|
| All zone-hours | 374,400 | 100.0% | 81.6% | 4.4% | 14.0% | 62.9% |
| Actual count is 0 | 212,305 | 0.0% | 93.1% | 6.9% | 0.0% | 92.0% |
| Actual count above 0 | 162,095 | 100.0% | 66.5% | 1.1% | 32.4% | 24.9% |
| Forecast under 1 | 252,264 | 1.0% | 81.6% | 4.7% | 13.7% | 93.4% |
| Forecast 1 to 5 | 45,961 | 1.8% | 78.7% | 6.4% | 14.8% | 0.0% |
| Forecast 5 to 20 | 22,781 | 3.9% | 80.2% | 3.1% | 16.6% | 0.0% |
| Forecast 20 to 100 | 30,522 | 25.5% | 83.3% | 2.7% | 14.0% | 0.0% |
| Forecast 100+ | 22,872 | 67.7% | 85.6% | 1.0% | 13.4% | 0.0% |

63% of the ranges are 0 to 0, almost all in zone-hours with no pickups, where that is usually right. Where there were pickups, 66% of actual values fall inside the range, 1% fall below it and 32% above it.

## 3. Does the model beat the 4-week average in every borough?

WAPE on the final test period. Above 100% is worse than forecasting zero everywhere.

| borough | pickups | 4-week average | Gradient boosting | model better |
|---|---|---|---|---|
| Manhattan | 5,770,791 | 16.6% | 16.3% | yes |
| Queens | 559,667 | 25.6% | 24.5% | yes |
| Brooklyn | 79,013 | 72.7% | 74.1% | no |
| Bronx | 16,430 | 115.9% | 120.0% | no |
| EWR | 134 | 151.3% | 180.6% | no |
| Staten Island | 133 | 179.1% | 692.2% | no |

## 4. Stronger simple baselines

The 4-week average knows nothing about the last few days, while the model has yesterday's demand. Two fairer comparisons: the 4-week average scaled by how yesterday's citywide total compared with its own 4-week average, and a ridge regression on the same lag features plus hour and weekday. WAPE, lower is better.

|  | 4-week average | Level-adjusted 4-week average | Ridge regression on the lags | Gradient boosting |
|---|---|---|---|---|
| Oct 2023 | 16.5% | 16.4% | 16.8% | 15.6% |
| Nov 2023 | 20.8% | 19.0% | 20.4% | 18.6% |
| Dec 2023 | 28.9% | 21.8% | 26.5% | 21.7% |
| Jan 2024 | 28.3% | 26.0% | 25.5% | 23.3% |
| Backtest average | 23.6% | 20.8% | 22.3% | 19.8% |
| Final test | 18.4% | 19.3% | 19.3% | 18.0% |

## 5. What would holiday features add?

An experiment, not the shipped model: three flags (US federal holiday, the day before, the day after) added to the final features and judged on the backtest months. WAPE, lower is better.

|  | Shipped model (no holidays) | With holiday flags |
|---|---|---|
| 2023-10 | 15.6% | 15.5% |
| 2023-11 | 18.6% | 18.2% |
| 2023-12 | 21.7% | 21.5% |
| 2024-01 | 23.3% | 22.5% |
| Backtest average | 19.8% | 19.4% |
| Final test | 18.0% | 17.8% |
