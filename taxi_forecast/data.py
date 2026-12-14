"""Downloading TLC trip files and turning them into hourly pickup counts with DuckDB."""
import shutil
import urllib.request
import zipfile

import duckdb
import pandas as pd

from . import config

BASE_URL = "https://d37ci6vzurychx.cloudfront.net"

# Column names differ between trip types
SERVICE_COLUMNS = {
    "yellow": dict(pickup="tpep_pickup_datetime", dropoff="tpep_dropoff_datetime",
                   distance="trip_distance", fare="fare_amount"),
    "green": dict(pickup="lpep_pickup_datetime", dropoff="lpep_dropoff_datetime",
                  distance="trip_distance", fare="fare_amount"),
    "fhvhv": dict(pickup="pickup_datetime", dropoff="dropoff_datetime",
                  distance="trip_miles", fare="base_passenger_fare"),
}
UNKNOWN_ZONES = (264, 265)   # "Unknown" and "Outside of NYC"


# ---- Downloads ---------------------------------------------------------------

def is_valid_parquet(path):
    """A complete Parquet file starts and ends with the bytes 'PAR1'."""
    if path.stat().st_size < 12:
        return False
    with open(path, "rb") as f:
        head = f.read(4)
        f.seek(-4, 2)
        tail = f.read(4)
    return head == b"PAR1" and tail == b"PAR1"


def is_complete(path):
    if not path.exists():
        return False
    if path.suffix == ".parquet":
        return is_valid_parquet(path)
    if path.suffix == ".zip":
        return zipfile.is_zipfile(path)
    return path.stat().st_size > 0


def download(url, path):
    if is_complete(path):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(f"{path.name} is incomplete or corrupted, downloading it again...")
        path.unlink()
    else:
        print(f"Downloading {path.name}...")

    # Download to a temporary file and rename it only when finished
    tmp = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=300) as response, open(tmp, "wb") as f:
        shutil.copyfileobj(response, f)
    tmp.replace(path)

    if not is_complete(path):
        path.unlink()
        raise RuntimeError(f"{path.name} downloaded but isn't a valid file. "
                           f"Check that this URL works in a browser: {url}")


def trip_files(service, months=None):
    months = config.MONTHS if months is None else months
    return [config.DATA_DIR / f"{service}_tripdata_{m}.parquet" for m in months]


def download_trips(services=None, months=None):
    for service in services or config.SERVICES:
        for path in trip_files(service, months):
            download(f"{BASE_URL}/trip-data/{path.name}", path)


def load_zones():
    path = config.DATA_DIR / "taxi_zone_lookup.csv"
    download(f"{BASE_URL}/misc/taxi_zone_lookup.csv", path)
    return pd.read_csv(path)


def build_zone_geojson():
    """Download the taxi zone shapefile and save a simplified GeoJSON in lat/lon for the map."""
    out = config.DATA_DIR / "taxi_zones.geojson"
    if out.exists():
        return out
    zip_path = config.DATA_DIR / "taxi_zones.zip"
    download(f"{BASE_URL}/misc/taxi_zones.zip", zip_path)
    extract_dir = config.DATA_DIR / "taxi_zones"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(extract_dir)
    shapefile = next(extract_dir.rglob("*.shp"))

    import geopandas as gpd   # only needed for this one-time conversion
    gdf = gpd.read_file(shapefile).to_crs(4326)
    gdf["LocationID"] = gdf["LocationID"].astype(int)
    gdf = gdf.dissolve(by="LocationID", as_index=False)[["LocationID", "geometry"]]
    gdf["geometry"] = gdf.geometry.simplify(0.0001, preserve_topology=True)
    gdf.to_file(out, driver="GeoJSON")
    return out


# ---- DuckDB queries ----------------------------------------------------------

def _sql_list(paths):
    return "[" + ", ".join("'" + p.as_posix().replace("'", "''") + "'" for p in paths) + "]"


def _source(service, months=None):
    return f"read_parquet({_sql_list(trip_files(service, months))}, union_by_name=true)"


def data_quality(services=None, months=None, start=None, end=None):
    """Count suspicious records for each trip type."""
    start, end = start or config.START, end or config.END
    rows = []
    for service in services or config.SERVICES:
        c = SERVICE_COLUMNS[service]
        row = duckdb.execute(f"""
            SELECT
                COUNT(*)                                                 AS trips,
                COUNT_IF({c['pickup']} < TIMESTAMP '{start}'
                         OR {c['pickup']} >= TIMESTAMP '{end}')          AS pickup_outside_date_range,
                COUNT_IF({c['dropoff']} <= {c['pickup']})                AS dropoff_not_after_pickup,
                COUNT_IF({c['distance']} <= 0)                           AS zero_or_negative_distance,
                COUNT_IF({c['fare']} < 0)                                AS negative_fare,
                COUNT_IF(PULocationID IN {UNKNOWN_ZONES})                AS unknown_pickup_zone
            FROM {_source(service, months)}
        """).df()
        row.insert(0, "service", service)
        rows.append(row)
    return pd.concat(rows, ignore_index=True)


def hourly_counts(services=None, months=None, start=None, end=None):
    """Clean trips and count pickups per zone, hour and trip type."""
    start, end = start or config.START, end or config.END
    parts = []
    for service in services or config.SERVICES:
        c = SERVICE_COLUMNS[service]
        part = duckdb.execute(f"""
            SELECT
                date_trunc('hour', {c['pickup']}) AS ts,
                CAST(PULocationID AS INTEGER)    AS zone,
                COUNT(*)                         AS pickups
            FROM {_source(service, months)}
            WHERE {c['pickup']} >= TIMESTAMP '{start}'
              AND {c['pickup']} <  TIMESTAMP '{end}'
              AND {c['dropoff']} > {c['pickup']}
              AND {c['distance']} > 0
              AND {c['fare']} >= 0
              AND PULocationID NOT IN {UNKNOWN_ZONES}
            GROUP BY ALL
        """).df()
        part["service"] = service
        parts.append(part)
    hourly = pd.concat(parts, ignore_index=True)
    hourly["ts"] = pd.to_datetime(hourly["ts"])
    return hourly


def daily_trip_ratios(hourly):
    """Each day's trips vs. the median of the same weekday over the previous 4 weeks (past only)."""
    daily = hourly.groupby(hourly["ts"].dt.normalize())["pickups"].sum()
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"), fill_value=0)
    typical = pd.concat([daily.shift(7 * k) for k in [1, 2, 3, 4]], axis=1).median(axis=1)
    return pd.DataFrame({"trips": daily, "typical_trips": typical.round(), "ratio": (daily / typical).round(3)})


def find_outage_days(hourly, threshold=None, neighbor_threshold=None, extra_days=None):
    """Days with far fewer trips than usual, which almost always means missing data.

    Three rules (settings in config.py):
      1. trips below `threshold` x the same weekday over the previous 4 weeks;
      2. days next to a flagged day, below the looser `neighbor_threshold`, because outages often
         start or end partway through a day (repeated, so a run of partial days is caught);
      3. days listed by hand in `extra_days`.
    Only past weeks are used, so the check never relies on data from after the day itself.
    """
    threshold = config.OUTAGE_THRESHOLD if threshold is None else threshold
    neighbor_threshold = config.OUTAGE_NEIGHBOR_THRESHOLD if neighbor_threshold is None else neighbor_threshold
    extra_days = config.EXTRA_OUTAGE_DAYS if extra_days is None else extra_days

    r = daily_trip_ratios(hourly)
    reason = pd.Series(pd.NA, index=r.index, dtype="object")
    reason[r["ratio"] < threshold] = "far below usual"
    while True:
        flagged = reason.notna()
        near = flagged.shift(1, fill_value=False) | flagged.shift(-1, fill_value=False)
        new = near & ~flagged & (r["ratio"] < neighbor_threshold)
        if not new.any():
            break
        reason[new] = "low, next to a missing-data day"
    reason[r.index.isin(pd.DatetimeIndex(pd.to_datetime(extra_days))) & reason.isna()] = "listed in config.py"
    return r[reason.notna()].assign(reason=reason[reason.notna()])


def low_days_not_flagged(hourly, outages, below=0.6):
    """Unusually low days that weren't flagged: real (storms, holidays) or partial missing data. Worth a look."""
    r = daily_trip_ratios(hourly)
    return r[(r["ratio"] < below) & ~r.index.isin(outages.index)]
