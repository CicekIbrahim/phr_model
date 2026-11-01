"""
run.py: the orchestrator. Wires the pieces together in order and prints results.

"""
import sys
import json
import pandas as pd

import config
from src import load_fit, method, features, model, plots, weather


def get_raw(reload=False):
    """Load the FIT files, or reuse the cached parquet if we already did."""
    cache = config.PROCESSED / "raw_all.parquet"
    if cache.exists() and not reload:
        print(f"1. using cached {cache.name}")
        return pd.read_parquet(cache)
    print("1. reading FIT files ...")
    raw = load_fit.load_dir(config.RAW_DIR)
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(cache, index=False)
    return raw


def main(reload=False):
    # make sure output folders exist
    for d in (config.PROCESSED, config.FIG_DIR, config.TAB_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. load raw sessions
    raw = get_raw(reload)

    # 1b. drop whole sessions shorter than MIN_ROWS rows.
    counts = raw.groupby("session_id").size()
    short = counts[counts < config.MIN_ROWS]
    if len(short):
        print(f"1b. dropping {len(short)} short session(s) (< {config.MIN_ROWS} rows): "
              + ", ".join(f"{sid}:{n}" for sid, n in short.items()))
        raw = raw[~raw["session_id"].isin(short.index)].copy()
    print(f"   {raw['session_id'].nunique()} sessions kept, {len(raw)} raw rows")

    # drop sensor error HR spikes
    raw = raw[~(raw["heart_rate"] > config.HR_MAX)]

    # 2. PHR methodology: trim, interpolate, convolve per session
    print("2. PHR preprocessing (trim / interpolate / convolve) ...")
    df = method.preprocess_sessions(
        raw, "session_id",
        power_col="power", heart_rate_col="heart_rate",
        max_gap=config.MAX_GAP, window_size=config.WINDOW,
    )

    # 3. engineered features then drop rows that never got a convolved value
    print("3. engineered features ...")
    df = features.add_features(df).dropna(subset=["convolved_pedal_power"])

    # 3b. weather from Open-Meteo joined by GPS + time (needs internet)
    print("3b. weather (Open-Meteo) ...")
    cache = getattr(config, "WEATHER_CACHE", config.PROCESSED / "weather_cache")
    df = weather.add_weather(df, cache)

    df.to_parquet(config.PROCESSED / "phr_features.parquet", index=False)
    print(f"   {len(df)} rows -> {config.PROCESSED/'phr_features.parquet'}")

    # 4. kernel figure
    print("4. kernel ...")
    raw_k, smooth_k = method.extract_kernel(
        df, "power", "heart_rate", config.WINDOW, config.POLY_DEG)
    plots.plot_kernel(raw_k, smooth_k, config.FIG_DIR / "kernel.png", config.POLY_DEG)

    # 5. XGBoost: train on everything (for importance), score honestly on a time split
    print("5. XGBoost + feature importance ...")
    feats = [f for f in config.FEATURES if f in df.columns]
    missing = [f for f in config.FEATURES if f not in df.columns]
    print(f"   features: {len(config.FEATURES)} listed, {len(feats)} used"
          + (f", MISSING {missing}" if missing else ""))
    m, r2_full = model.train_full(df, feats, config.TARGET, config.XGB_PARAMS)
    imp = model.feature_importance(m, feats)
    plots.plot_importance(imp, config.FIG_DIR / "feature_importance.png")
    imp.sort_values(ascending=False).to_csv(config.TAB_DIR / "feature_importance.csv")

    # SHAP importance
    print("5b. SHAP importance ...")
    shp = model.shap_importance(m, df[feats])
    plots.plot_shap(shp, config.FIG_DIR / "shap_importance.png")
    shp.sort_values(ascending=False).to_csv(config.TAB_DIR / "shap_importance.csv")

    r2_test, mae_test, n_test = model.time_split_eval(
        df, feats, config.TARGET, config.XGB_PARAMS)

    # 6. report + save metrics
    metrics = {"rows": len(df), "r2_full": r2_full,
               "r2_time_split": r2_test, "mae_time_split": mae_test,
               "n_test_sessions": n_test}
    with open(config.TAB_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== RESULTS ===")
    print(f"rows used:                 {len(df)}")
    print(f"R2 full-fit (in-sample):   {r2_full:.3f}")
    print(f"R2 time-split ({n_test} out):     {r2_test:.3f}   MAE {mae_test:.1f} bpm")
    print("top features:")
    print(imp.sort_values(ascending=False).head(6).round(3).to_string())
    print(f"\nfigures -> {config.FIG_DIR}")


if __name__ == "__main__":
    main(reload="--reload" in sys.argv)