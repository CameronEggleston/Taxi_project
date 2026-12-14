"""Project settings. Change things here, then rerun scripts/prepare_data.py."""
from pathlib import Path

import pandas as pd

# ---- Paths -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"              # raw downloads (same folder the starter notebook used)
PROCESSED_DIR = DATA_DIR / "processed"        # hourly counts, feature table, predictions
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
CUSTOM_EVENTS_FILE = PROJECT_ROOT / "events_custom.csv"

# ---- Data --------------------------------------------------------------------
MONTHS = pd.period_range("2023-01", "2024-03", freq="M")

# Which trip types to count as demand:
#   "yellow" - yellow taxis (~3M trips/month, ~50 MB/month)
#   "green"  - green "boro" taxis (~65k trips/month, small)
#   "fhvhv"  - Uber, Lyft and other app-based rides (~20M trips/month, ~500 MB/month)
SERVICES = ["yellow", "green"]

# "all" = every zone with at least one pickup before TEST_START, or an integer N = the N busiest zones
ZONES = "all"

# ---- Evaluation --------------------------------------------------------------
TEST_START = "2024-02-01"     # final holdout: never used for training or tuning

# Rolling backtest: each month is predicted by a model trained only on data before it.
# These are all before TEST_START, so the final holdout stays untouched.
BACKTEST_MONTHS = ["2023-10", "2023-11", "2023-12", "2024-01"]

INTERVAL = (0.1, 0.9)         # quantiles for the forecast range (an 80% interval)

# ---- Missing-data days ---------------------------------------------------------
# A day is treated as missing data (excluded from training and scoring) when its trips are below
# OUTAGE_THRESHOLD x the same weekday over the previous 4 weeks. Outages often start or end partway
# through a day, so days next to one only need to be below OUTAGE_NEIGHBOR_THRESHOLD.
OUTAGE_THRESHOLD = 0.3
OUTAGE_NEIGHBOR_THRESHOLD = 0.6
# Days you've checked yourself and judged to be missing data, e.g. ["2023-09-21"].
# reports/data_quality.md lists unusually low days that weren't flagged, to help you decide.
EXTRA_OUTAGE_DAYS = []

# ---- Weather -----------------------------------------------------------------
CENTRAL_PARK = (40.7829, -73.9654)
TIMEZONE = "America/New_York"

# A day counts as "stormy" if actual precipitation or snowfall reached these totals
STORMY_PRECIP_MM = 10.0
STORMY_SNOW_CM = 1.0

# ---- Model -------------------------------------------------------------------
GBT_PARAMS = dict(
    max_iter=1000,   # the starter notebook hit its 1,000-tree cap at learning_rate 0.05
    learning_rate=0.1,
    max_leaf_nodes=63,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=42,
)

# ---- Derived (don't edit) ----------------------------------------------------
START = MONTHS[0].start_time.normalize()
END = (MONTHS[-1] + 1).start_time.normalize()
