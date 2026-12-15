# Forecasting NYC Taxi Demand, One Day Ahead

**How many taxi pickups will each NYC zone have in each hour of tomorrow, and how sure can we be?**

A fleet operator could use a forecast like this to position drivers before demand appears instead of reacting after customers are already waiting. This project builds that forecast from 15 months of public trip records (46.9 million trips), tests whether weather and event data improve it, gives a range rather than a single number, and checks that the results hold up across several months.

> 📊 **Results:** [`reports/results.md`](reports/results.md) · [`reports/diagnostics.md`](reports/diagnostics.md) · [`reports/ablation.md`](reports/ablation.md) · [`reports/backtest.md`](reports/backtest.md) · [`reports/data_quality.md`](reports/data_quality.md)
> These reports are regenerated each time you run the pipeline.

▶ **Try it:** an [interactive version of the forecast](https://cameroneggleston.github.io/projects/taxi/) runs in the browser, no install needed.

---

## The data

| Source | What it provides |
|---|---|
| [NYC TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | Every yellow and green taxi trip (optionally Uber/Lyft), one Parquet file per month |
| [TLC taxi zones](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | The 263 pickup zones: names, boroughs and map shapes |
| [Open-Meteo](https://open-meteo.com/) | Hourly Central Park weather: an archived **forecast** and what **actually** happened |
| Rules in [`events.py`](taxi_forecast/events.py) + [`events_custom.csv`](events_custom.csv) | NYC Marathon, Pride March, St. Patrick's and Halloween parades, plus optional venue events listed in the CSV |

Holidays are deliberately left out of this analysis (see [Limitations](#limitations)).

## Data quality: what I found

From the first run (yellow taxis, Jan 2023–Mar 2024, 47.9 million trips):

| Problem | Trips | Share |
|---|---:|---:|
| Zero or negative trip distance | 989,221 | 2.1% |
| Negative fare | 518,217 | 1.1% |
| Pickup zone unknown or outside NYC | 423,977 | 0.9% |
| Drop-off at or before pickup | 18,370 | 0.04% |
| Pickup date outside the file's month range | 109 | <0.01% |

After cleaning, **46.0 million trips** remained. Two issues mattered more than the per-trip errors:

1. **Days with missing records.** In late September 2023, daily pickups fall from about 100,000 to about 3,000 for several days. That's not real demand, it's missing data, and it quietly corrupts every "same hour last week" feature for the following weeks. The pipeline now detects days like this automatically (fewer than 30% of the trips of the same weekday over the previous 4 weeks) and excludes them from training and scoring. Inside lag features, they're replaced by the average of the same hour over the previous 4 weeks. Leaving them blank backfired: the model almost never saw blank lags in training, so a week after an outage it under-forecast badly. Outages also start and end partway through a day: Thursday Sep 21 had only a third of its usual trips, just above the first cutoff, so the model trained on it as a real demand collapse and then forecast the same collapse on two later Thursdays (Oct 12 and 26), losing October in the backtest. Days next to an outage now use a looser cutoff, and the report lists remaining low days for review. The exact days are listed in [`reports/data_quality.md`](reports/data_quality.md).
2. **A download that failed partway** produced a corrupt monthly file that a simple "skip if the file exists" check never retried. Downloads now go to a temporary file and are verified before use.

## Approach

**Forecast setup.** At midnight, forecast every zone for every hour of the day that is starting. So every feature must be known by the end of the previous day (the last hours of that day feed the "same hour yesterday" lag, so the forecast can't be made earlier in the evening without dropping them):

- demand lags of at least 24 hours (same hour yesterday, same hour last week, 4-week average for that hour, …)
- calendar (hour, day of week) and zone/borough. A `month` feature was tested and dropped: with only about a year of history it memorized 2023's month-by-month pattern, and the backtest was better without it in every month
- scheduled events
- an archived weather **forecast**, not the actual weather (the archive is somewhat better than a true day-ahead forecast; see [Limitations](#limitations))

Using shorter lags or actual weather would make test scores look better while being impossible in production. That's data leakage, and avoiding it was the main design constraint.

**Models.** Two simple baselines (same hour last week; 4-week average for the same hour) and gradient-boosted trees (scikit-learn's `HistGradientBoostingRegressor`). Two more quantile models (10th and 90th percentile) give an 80% range for each forecast. Their ranges came out slightly too wide, so they're rescaled by forecast level using the backtest months (never the test period), and rounded to whole pickups.

**Evaluation.**
- Time-based split: train through Jan 2024, test on Feb–Mar 2024, never touched during development.
- Metrics: MAE, RMSE and **WAPE** (total absolute error ÷ total trips), the easiest to explain: "the forecast is off by X% of trips."
- **Ablation** ([notebook 02](notebooks/02_weather_and_events.ipynb)): retrain with and without each feature group to measure what weather and events actually add, separately on stormy days.
- **Rolling backtest**: retrain before each of Oct 2023–Jan 2024 and forecast that month, to show the results aren't a lucky test period. The two feature changes described under [What changed the results most](#what-changed-the-results-most) were judged on these months (`python scripts/backtest.py --drop <feature>`), not on the test period. The ablation above is the exception: it is reported on the test period, after the feature set was fixed, and it wasn't used to change the model.
- **No look-ahead in the features:** every lag is at least 24 hours old, which a test checks ([`tests/test_pipeline.py`](tests/test_pipeline.py)), and the set of zones is picked from data before the first backtest month. The missing-data check compares each day with past weeks only; a day next to a flagged day gets a looser cutoff, which does look one day ahead, but no flagged day falls in the backtest or test months.

### A modeling decision worth explaining

My first version used **Poisson loss**, the textbook choice for count data, and it worked well on the 30 busiest zones. When I extended the model to **all zones**, it broke: predictions like 10⁹⁵ pickups. Many quiet zones have near-zero counts, which makes scikit-learn's Poisson boosting numerically unstable (the per-leaf update divides by a curvature term that approaches zero). XGBoost guards against this with `max_delta_step`; scikit-learn doesn't. I compared alternatives and switched to **squared-error loss**: it's stable, trains several times faster than a heavily regularized Poisson model, scored as well, and doesn't bias the citywide total (a log-transformed target scored well per zone but under-forecast total demand by about 10%).

## Results

### Starting point: 30 busiest zones, yellow taxis only ([notebook 01](notebooks/01_explore_and_baselines.ipynb))

Test period Feb–Mar 2024. Lower is better.

| Model | MAE (pickups) | RMSE | WAPE |
|---|---:|---:|---:|
| Same hour last week | 21.5 | 35.4 | 18.2% |
| 4-week average | 18.2 | 30.0 | 15.5% |
| **Gradient boosting** | **17.0** | **28.2** | **14.4%** |

Gradient boosting cut error by about **7%** relative to the best baseline. These 30 zones carry **82% of all pickups**, led by JFK Airport, Upper East Side South and Midtown Center. The most useful features were the 4-week average for the same hour and the same hour yesterday. The single worst day for every model was **Feb 13, 2024**, when a snowstorm hit the city, which motivated adding weather.

### Full model: all zones, yellow + green, weather and events

260 zones, 46.9 million trips. These numbers aren't comparable with the first version's 14.4%: quiet zones are much harder to forecast in percentage terms.

**Rolling backtest** (Oct 2023–Jan 2024, retrained before each month; [details](reports/backtest.md)):

| Month | Same hour last week | 4-week average | **Gradient boosting** |
|---|---:|---:|---:|
| Oct 2023 | 18.6% | 16.5% | **15.6%** |
| Nov 2023 | 26.2% | 20.8% | **18.6%** |
| Dec 2023 | 30.3% | 28.9% | **21.7%** |
| Jan 2024 | 27.3% | 28.3% | **23.3%** |
| **Average** | 25.6% | 23.6% | **19.8%** |

Gradient boosting beat both baselines in **all 4 months**, cutting error by about 16% on average, and its monthly total stayed within 3% of actual demand (the baselines were off by up to 6%). The gain is largest in disrupted months: 25% in December, 5% in October. These are also the months I used to make feature decisions, so read the 16% as an optimistic figure; the untouched test below is the stricter check.

**Final test** (Feb–Mar 2024, untouched until the end; [details](reports/results.md)): WAPE **18.0%** vs 18.4% for the 4-week average and 21.7% for same hour last week. A small gain (2%), and consistent with the backtest: Feb–Mar 2024 is a calm stretch where "copy the last four weeks" is hard to beat.

- **Weather did not help.** In the [ablation](reports/ablation.md), stormy-day WAPE was 21.6% without weather features, 22.4% with the weather forecast and 21.6% with actual weather, against 21.8% for the 4-week average. Across all test days the weather features cost about 0.2 points (17.8% → 18.0%). The worst day was the Feb 13 snowstorm: 101,400 trips forecast, 67,900 actual. The likely reason: the winter of 2022–23 was one of NYC's least snowy on record, so the training data has almost no snow days to learn from.
- **Events can't be judged yet.** The test period has a single event day (the St. Patrick's Day parade), which is too little to conclude anything, and overall WAPE moves by 0.1 point with event features.
- **Forecast range:** after calibration, 81.6% of actual values fall inside the "80%" range across all zone-hours, but that figure is carried by empty zone-hours: 63% of the ranges are 0 to 0. Where there were pickups, 66% of actual values fall inside and nearly all the misses are above the range (32% above, 1% below). The range should be read as too low on the upside, not as a balanced 80% band.
- **Holidays** (deliberately excluded) are visible: the backtest's worst days are Christmas and Thanksgiving, forecast roughly double what happened, and the test period's second-worst day is Presidents' Day.

### Checks behind the headline numbers

[`reports/diagnostics.md`](reports/diagnostics.md) (from `scripts/diagnostics.py`) tests the claims above:

- **The test-period gain is within noise.** Resampling whole days, the model's WAPE is 0.40 points below the 4-week average on the final test, with a 95% interval of −0.84 to +0.05. The model was better on 39 of 60 days. In the backtest the gap is 3.8 points (interval −5.0 to −2.8), but those months were also used for feature decisions.
- **The model only wins where the trips are.** It beats the 4-week average in Manhattan (16.3% vs 16.6%) and Queens (24.5% vs 25.6%), which carry 98.5% of pickups. In Brooklyn, the Bronx, Staten Island and at Newark Airport it is worse than the 4-week average, and in the last three worse than forecasting zero. "All 260 zones" describes coverage, not where the model adds value.
- **Much of the holiday-month gain is a level adjustment.** Scaling the 4-week average by how yesterday's citywide total compared with its own average gets December to 21.8%, next to the model's 21.7%. That simple rule averages 20.8% over the backtest (model 19.8%) but does worse than the plain average in the calm test period (19.3% vs 18.4%). A ridge regression on the same lags scores 22.3% in the backtest and 19.3% on the test.
- **Holiday flags would help a little.** Adding three flags (US federal holiday, day before, day after) as an experiment moves the backtest average from 19.8% to 19.4% and the test from 18.0% to 17.8%. The shipped model doesn't use them.

### What changed the results most

1. **Catching missing data.** One partly missing day (Sep 21, 2023: a third of the usual trips) sat just above the first detection cutoff. The model learned it as a real collapse in demand and predicted the same collapse on two later Thursdays, losing October to the simple baseline (19.8% vs 17.5%). Flagging it moved October to 16.9%.
2. **Dropping the `month` feature.** With only about a year of history, the model used it to memorize 2023's month-by-month pattern. Without it, the backtest improved in every month (average 20.6% → 19.8%). Both changes were judged on the backtest months only, never on the test period.

## Business takeaway

A simple rule, "expect what happened at this hour on average over the last four weeks", gets most of the way on ordinary days. The model's value is on the days that rule breaks: around holidays and other disruptions it was up to a quarter more accurate in the backtest, and it kept the citywide total within 3%. For a fleet, the practical outputs are:

1. **Where to send drivers:** the map ranks zones by expected demand for each hour of the next day. Manhattan, which carries 9 in 10 trips, is forecast to within about 16%.
2. **How many to plan for:** the range turns "about 150 pickups" into a planning band for each zone and hour. Plan to the upper end where running out of drivers is costly, such as the airports in the evening.
3. **When not to trust the forecast:** snowstorms and holidays remain the largest errors. The model has seen almost no snow and doesn't know about holidays, so on those days a dispatcher's judgment should override it. Adding holiday features and a second winter of data are the clearest next steps.

## The app

```bash
python -m streamlit run app.py
```

Pick a day in the test period and see the forecast the model would have made the night before, on a map of NYC zones next to what actually happened. You can switch to a single hour, color the zones by forecast, actual or error, and filter boroughs. Click a zone on the map to see its hourly forecast with its 80% range. The filters are saved in the page's URL, so you can share a link to any view.

TLC publishes trip data about two months late, so there's no "yesterday" to forecast a live "tomorrow" from. The app replays the test period instead.

## How to run it

```bash
pip install -r requirements.txt             # versions are pinned; tested on Python 3.13
```

```bash
python scripts/prepare_data.py              # download data, check quality, build features (~5–15 min the first time)
```

```bash
python scripts/backtest.py --with-interval  # rolling backtest, reports/backtest.md
```

```bash
python scripts/train.py                     # final models, test-period forecasts, reports/results.md
```

```bash
python scripts/diagnostics.py               # optional: noise check, range breakdown, stronger baselines (retrains several times)
```

```bash
python -m pytest                            # tests for the lag features, missing-data detection and range calibration
```

Run the backtest first: `train.py` uses its out-of-sample forecasts to calibrate the forecast range.

```bash
python -m streamlit run app.py
```

Then open the notebooks in `notebooks/` for the analysis. Notebook 01 is self-contained. Notebooks 02 and 03 need `prepare_data.py` and `train.py` to have run first.

All settings live in [`taxi_forecast/config.py`](taxi_forecast/config.py): months, trip types, zones, test period, backtest months and model parameters. After changing them, rerun the scripts from `prepare_data.py`.

**Adding Uber/Lyft trips:** add `"fhvhv"` to `SERVICES`. That's about 20 million trips and 500 MB per month, so expect a much longer first download; DuckDB handles the volume without loading trips into memory.

### Adding your own events

Add rows to [`events_custom.csv`](events_custom.csv), one per event:

```csv
date,name,zone,start_hour,end_hour
2024-02-10,Knicks home game,186,19,22
2024-03-02,Citywide street festival,,10,18
```

- `zone` is the TLC `LocationID` (Madison Square Garden is in zone 186, "Penn Station/Madison Sq West"). Leave it blank for a citywide event.
- The model flags the hour before the start through two hours after the end, when crowds arrive and leave.
- Use real schedules, for example from the teams' or venue's published calendars. Then rerun `prepare_data.py`.

## Project structure

```
├── app.py                         Streamlit app (map, charts, filters)
├── events_custom.csv              your own events (games, concerts, …)
├── notebooks/
│   ├── 01_explore_and_baselines   exploration and first model (yellow taxis, top 30 zones)
│   ├── 02_weather_and_events      ablation: what do weather and events add?
│   └── 03_uncertainty_and_backtesting
├── reports/                       generated results (Markdown + CSV)
├── scripts/
│   ├── prepare_data.py            download → quality checks → feature table
│   ├── train.py                   final models + test-period forecasts
│   ├── backtest.py                rolling backtest
│   └── diagnostics.py             checks behind the headline numbers
├── tests/                         tests for lags, missing-data detection, range calibration
└── taxi_forecast/                 reusable code
    ├── config.py                  all settings
    ├── data.py                    downloads + DuckDB aggregation + missing-data detection
    ├── weather.py                 Open-Meteo weather (forecast and actual)
    ├── events.py                  event calendar
    ├── features.py                feature table, feature sets, baselines
    ├── model.py                   models and metrics
    └── backtest.py                rolling-origin backtest
```

## Limitations

- **No holidays.** Holiday effects are deliberately excluded from this analysis, so expect larger errors around Thanksgiving, the late-December weeks and other holidays. In an experiment, three simple holiday flags improved the backtest average from 19.8% to 19.4% ([diagnostics](reports/diagnostics.md)); a model that knows which holiday it is would likely do better.
- **Weather is for one point.** All zones use Central Park weather. Weather differs across the city, especially at the airports.
- **Weather forecasts are approximate.** The historical forecast archive is stitched from recent model runs, so it's somewhat more accurate than a true 24-hour-ahead forecast. Real-world gains from weather may be a little smaller than measured here.
- **Events are partial.** Only rule-based events and whatever you add to `events_custom.csv` are included. Sports, concerts and conventions have large local effects that a full event feed would capture.
- **Pickups ≠ demand.** Trip records show rides that happened, not people who wanted a taxi and couldn't find one. In busy hours, true demand is higher than what's measured.

## How this was built

I built this project in a single day, working with Claude (AI) as my coding partner.
