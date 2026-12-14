# Data quality

_Generated automatically; rerun the scripts to update._

## Settings

- Months: 2023-01 to 2024-03
- Trip types: yellow, green
- Zones: 260 (all)

## Records checked

| service | trips | pickup_outside_date_range | dropoff_not_after_pickup | zero_or_negative_distance | negative_fare | unknown_pickup_zone | trips_kept | share_removed |
|---|---|---|---|---|---|---|---|---|
| yellow | 47,865,004 | 109 | 18,370 | 989,221 | 518,217 | 423,977 | 46,039,785 | 3.81% |
| green | 954,645 | 10 | 1,191 | 48,231 | 2,767 | 2,728 | 903,497 | 5.36% |

## Share of records with each problem

| service | pickup_outside_date_range | dropoff_not_after_pickup | zero_or_negative_distance | negative_fare | unknown_pickup_zone |
|---|---|---|---|---|---|
| yellow | 0.00% | 0.04% | 2.07% | 1.08% | 0.89% |
| green | 0.00% | 0.12% | 5.05% | 0.29% | 0.29% |

## Days with missing data

These days have far fewer trips than the same weekday in the previous 4 weeks, which almost always means records are missing rather than demand collapsing. They are excluded from training and evaluation. Inside lag features they're replaced by the average of the same hour over the previous 4 weeks.

|  | trips | typical_trips | ratio | reason |
|---|---|---|---|---|
| 2023-09-21 | 40,670 | 108,104 | 37.6% | low, next to a missing-data day |
| 2023-09-22 | 4,704 | 100,256 | 4.7% | far below usual |
| 2023-09-23 | 5,040 | 97,597 | 5.2% | far below usual |
| 2023-09-24 | 4,441 | 84,571 | 5.3% | far below usual |

## Other unusually low days (kept as real demand)

Below 60% of the same weekday over the previous 4 weeks, but not flagged above. Storms and holidays can do this; so can partly missing records (e.g. one meter vendor's trips missing). If a day here has no obvious real cause, add it to EXTRA_OUTAGE_DAYS in config.py and rerun. A missing-data day the model trains on as real can make it forecast the same collapse on similar days later.

|  | trips | typical_trips | ratio |
|---|---|---|---|
| 2023-07-04 | 56,814 | 112,094 | 50.7% |
| 2023-11-23 | 60,897 | 126,062 | 48.3% |
| 2023-12-25 | 44,204 | 100,776 | 43.9% |
| 2023-12-26 | 67,236 | 119,894 | 56.1% |

## Weather data

Stormy days (≥10 mm rain or ≥1 cm snow): 75 of 456.

Share of hours with missing weather values:

| variable | observed | forecast |
|---|---|---|
| temperature_2m | 0.0% | 0.0% |
| precipitation | 0.0% | 0.0% |
| snowfall | 0.0% | 0.0% |
| wind_speed_10m | 0.0% | 0.0% |
