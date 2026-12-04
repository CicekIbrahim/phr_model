"""
load_fit.py: read FIT files into one DataFrame

One row per recorded second, one session_id per file. Loads the standard signals
(power, heart rate, cadence, altitude, speed, distance, temperature) plus GPS.
Device-specific fields (e.g. a breathing sensor) are added with extra_fields.
"""
from pathlib import Path
import pandas as pd
from fitparse import FitFile


FIELD_MAP = {
    "timestamp":         "timestamp",
    "power":             "power",
    "heart_rate":        "heart_rate",
    "cadence":           "cadence",
    "enhanced_altitude": "altitude",
    "enhanced_speed":    "speed",
    "distance":          "distance",
    "temperature":       "temperature",
}

SEMICIRCLE_TO_DEG = 180 / 2**31      # FIT stores GPS as "semicircles"


def read_fit(path, extra_fields=None) -> pd.DataFrame:
    """Read one .fit file's record messages into a DataFrame with our columns + GPS.

    extra_fields: {fit_field_name: column_name} on top of FIELD_MAP.
    """
    rows = [{d.name: d.value for d in m} for m in FitFile(str(path)).get_messages("record")]
    raw = pd.DataFrame(rows)

    field_map = {**FIELD_MAP, **(extra_fields or {})}
    keep = {src: dst for src, dst in field_map.items() if src in raw.columns}
    df = raw[list(keep)].rename(columns=keep)
    for c in df.columns:
        if c != "timestamp":
            df[c] = pd.to_numeric(df[c], errors="coerce")   # force numeric, bad -> NaN
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # GPS: convert semicircles to degrees (needed for the weather lookup)
    if "position_lat" in raw.columns:
        df["lat"] = pd.to_numeric(raw["position_lat"], errors="coerce") * SEMICIRCLE_TO_DEG
    if "position_long" in raw.columns:
        df["lon"] = pd.to_numeric(raw["position_long"], errors="coerce") * SEMICIRCLE_TO_DEG
    return df


def load_dir(directory, extra_fields=None) -> pd.DataFrame:
    """Read every .fit file in a folder, tag each with a session_id, stack them."""
    files = sorted(Path(directory).glob("*.fit"))
    if not files:
        raise FileNotFoundError(f"No .fit files in {directory}")
    frames = []
    for sid, f in enumerate(files):
        df = read_fit(f, extra_fields)
        df["session_id"] = sid           # 0,1,2,... one per file, in date order
        df["session_file"] = f.name
        frames.append(df)
        print(f"  [{sid:2d}] {f.name}: {len(df)} rows")
    out = pd.concat(frames, ignore_index=True)
    print(f"Loaded {len(files)} sessions, {len(out)} rows total")
    return out