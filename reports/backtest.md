# Rolling backtest

_Generated automatically; rerun the scripts to update._

## Setup

Features: 23

## WAPE by month

| month | 4-week average | Gradient boosting | Same hour last week |
|---|---|---|---|
| 2023-10 | 16.5% | 15.6% | 18.6% |
| 2023-11 | 20.8% | 18.7% | 26.2% |
| 2023-12 | 28.9% | 21.8% | 30.3% |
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
| 2023-10 | -3.8% | -2.6% | -1.5% |
| 2023-11 | +4.3% | +2.9% | +2.9% |
| 2023-12 | +3.6% | +1.8% | +5.4% |
| 2024-01 | -0.1% | +0.1% | -6.3% |

## Gradient boosting's worst days

Daily WAPE of each model on the days gradient boosting did worst.

| date | Same hour last week | 4-week average | Gradient boosting | GBT forecast vs actual |
|---|---|---|---|---|
| 2023-12-25 | 136.9% | 139.8% | 109.6% | +99.3% |
| 2023-11-23 | 121.8% | 118.7% | 98.6% | +87.7% |
| 2024-01-01 | 54.2% | 86.7% | 75.0% | +1.4% |
| 2023-12-24 | 71.8% | 64.9% | 54.0% | +44.9% |
| 2023-12-26 | 87.5% | 85.3% | 48.2% | +39.5% |
| 2023-11-24 | 63.0% | 63.8% | 43.6% | +32.1% |
| 2024-01-02 | 28.7% | 55.6% | 43.2% | +30.8% |
| 2023-12-23 | 67.5% | 48.7% | 42.3% | +38.6% |
| 2023-12-31 | 37.7% | 55.1% | 41.7% | +10.7% |
| 2023-11-22 | 45.6% | 43.7% | 39.0% | +31.3% |

## Forecast range by month

| month | coverage | avg_width |
|---|---|---|
| 2023-10 | 91.8% | 20.5 |
| 2023-11 | 89.2% | 8.7 |
| 2023-12 | 87.9% | 19.9 |
| 2024-01 | 90.8% | 17.4 |
