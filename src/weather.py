"""
weather.py - attach historical weather to each ride from the Open-Meteo archive API

"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Open-Meteo hourly variable names
WEATHER_VARS = {
    "temperature_2m":       "w_temp",        # air temperature (C)
    "relative_humidity_2m": "w_humidity",    # %
    "dew_point_2m":         "w_dewpoint",     # C
    "wind_speed_10m":       "w_windspeed",    # km/h
    "wind_direction_10m":   "w_winddir",      # degrees
    "shortwave_radiation":  "w_solar",        # solar irradiation, W/m2
    "cloud_cover":          "w_cloudcover",   # %
    "precipitation":        "w_precip",       # mm
    "surface_pressure":     "w_pressure",     # hPa
    "wind_gusts_10m":       "w_windgust",     # km/h
}


def fetch_weather(lat, lon, start_date, end_date) -> pd.DataFrame:
    """Hourly weather for one location over a date range"""
    q = urllib.parse.urlencode({
        "latitude": round(float(lat), 4),
        "longitude": round(float(lon), 4),
        "start_date": str(start_date),
        "end_date": str(end_date),
        "hourly": ",".join(WEATHER_VARS),
        "timezone": "UTC",
    })
    url = f"{ARCHIVE_URL}?{q}"
    for attempt in range(3):                       # simple retry
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                hourly = json.load(r)["hourly"]
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)
    wx = pd.DataFrame(hourly).rename(columns=WEATHER_VARS)
    wx["timestamp"] = pd.to_datetime(wx.pop("time"))
    return wx.sort_values("timestamp").reset_index(drop=True)


def add_weather(df, cache_dir, lat_col="lat", lon_col="lon") -> pd.DataFrame:
    """Add w_* weather columns by joining each session to its hourly weather"""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    out = []
    for sid, g in df.groupby("session_id", sort=False):
        g = g.sort_values("timestamp")
        cache = cache_dir / f"session_{sid}.parquet"
        source = "cache"

        has_gps = lat_col in g.columns and g[lat_col].notna().any()
        if cache.exists():
            wx = pd.read_parquet(cache)
        elif has_gps:
            lat, lon = g[lat_col].median(), g[lon_col].median()
            d0, d1 = g["timestamp"].min().date(), g["timestamp"].max().date()
            wx = fetch_weather(lat, lon, d0, d1)
            wx.to_parquet(cache, index=False)
            source = "fetched"
        else:
            wx = None                               # no GPS (indoor) -> weather stays NaN

        if wx is not None and len(wx):
            g = pd.merge_asof(g, wx, on="timestamp", direction="nearest")
        else:
            for c in WEATHER_VARS.values():
                g[c] = np.nan
            source = "no gps"

        out.append(g)
        print(f"  session {sid}: weather {source}")

    return pd.concat(out, ignore_index=True)