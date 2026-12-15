# Rolling backtest

_Generated automatically; rerun the scripts to update._

## Setup

Features: 23

## WAPE by month

| month | 4-week average | Gradient boosting | Same hour last week |
|---|---|---|---|
| 2023-10 | 16.5% | 15.6% | 18.6% |
| 2023-11 | 20.8% | 18.6% | 26.2% |
| 2023-12 | 28.9% | 21.7% | 30.3% |
| 2024-01 | 28.3% | 23.3% | 27.3% |

## Summary

| model | mean | std | min | max |
|---|---|---|---|---|
| 4-week average | 23.6% | 6.0% | 16.5% | 28.9% |
| Gradient boosting | 19.8% | 3.4% | 15.6% | 23.3% |
| Same hour last week | 25.6% | 5.0% | 18.6% | 30.3% |

Gradient boosting beat both baselines in **4 of 4** months.

## Total forecast vs actual by month

Above 0%: more trips forecast than happened. A model that is consistently off in one direction for a month has learned a level that no longer holds.

| month | 4-week average | Gradient boosting | Same hour last week |
|---|---|---|---|
| 2023-10 | -3.8% | -2.5% | -1.5% |
| 2023-11 | +4.3% | +3.0% | +2.9% |
| 2023-12 | +3.6% | +1.8% | +5.4% |
| 2024-01 | -0.1% | -0.2% | -6.3% |

## Gradient boosting's worst days

Daily WAPE of each model on the days gradient boosting did worst.

| date | Same hour last week | 4-week average | Gradient boosting | GBT forecast vs actual |
|---|---|---|---|---|
| 2023-12-25 | 136.9% | 139.8% | 108.9% | +98.7% |
| 2023-11-23 | 121.8% | 118.7% | 99.2% | +88.1% |
| 2024-01-01 | 54.2% | 86.7% | 75.0% | +1.4% |
| 2023-12-24 | 71.8% | 64.9% | 52.9% | +43.6% |
| 2023-12-26 | 87.5% | 85.3% | 48.4% | +38.9% |
| 2023-11-24 | 63.0% | 63.8% | 43.8% | +33.0% |
| 2024-01-02 | 28.7% | 55.6% | 42.8% | +30.5% |
| 2023-12-23 | 67.5% | 48.7% | 41.9% | +38.3% |
| 2023-12-31 | 37.7% | 55.1% | 41.3% | +10.5% |
| 2023-11-22 | 45.6% | 43.7% | 38.4% | +30.7% |

## Forecast range by month

| month | coverage | avg_width |
|---|---|---|
| 2023-10 | 91.9% | 21.5 |
| 2023-11 | 89.4% | 8.8 |
| 2023-12 | 87.9% | 19.9 |
| 2024-01 | 90.9% | 18.5 |
