"""
features.py: engineered features added on top of the PHR preprocessing.

All computed per session so nothing leaks across days
"""
import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["session_id", "timestamp"]).reset_index(drop=True)
    g = df.groupby("session_id", sort=False)

    # raw altitude
    df["elevation"] = df["altitude"]

    # rolling AVERAGE power (watts) over several minute windows
    for m in (10, 20, 30, 40, 50, 60):
        df[f"avg_power_{m}min"] = g["power"].transform(
            lambda x: x.rolling(m * 60, min_periods=1).mean())

    # accumulated power = rolling SUM of power over several second windows
    # (power at 1 Hz summed = work done, in joules, over that window)
    for s in (600, 1200, 1800, 2400, 3000, 3600):
        df[f"accumulated_power_{s}"] = g["power"].transform(
            lambda x: x.rolling(s, min_periods=1).sum())

    # running totals since the start of the session
    df["cumulative_power"] = g["power"].cumsum()            # total work proxy
    df["cumulative_hr"]    = g["heart_rate"].cumsum()       # accumulated cardiac load
    df["cumulative_gain"]  = g["altitude"].transform(       # metres climbed so far
        lambda a: a.diff().clip(lower=0).fillna(0).cumsum())
    df["duration_s"]       = g["timestamp"].transform(      # seconds since session start
        lambda t: (t - t.iloc[0]).dt.total_seconds())

    # terrain, from altitude and distance deltas (per second)
    da = g["altitude"].diff()
    dd = g["distance"].diff()
    df["altitude_change"] = da.fillna(0)                    # vertical change per second
    df["grade"] = (100 * da / dd.replace(0, np.nan)).clip(-25, 25).fillna(0)  # slope %

    # rolling / change versions (re-group so the new 'grade' column is visible)
    g2 = df.groupby("session_id", sort=False)
    df["altitude_rolling"] = g2["altitude"].transform(
        lambda x: x.rolling(60, min_periods=1).mean())      # smoothed elevation
    df["slope_rolling"] = g2["grade"].transform(
        lambda x: x.rolling(60, min_periods=1).mean())      # smoothed grade
    df["slope_change"] = g2["grade"].diff().fillna(0)       # change in grade per second

    return df