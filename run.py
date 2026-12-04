"""
run.py: the orchestrator. Wires the pieces together in order and prints results.

"""
import sys
import json
import pandas as pd

import config
from src import load_fit, method, features, model, plots, weather
from src.kernel import TrainKernel


def get_raw(reload=False):
    """Load the FIT files, or reuse the cached parquet if we already did."""
    cache = config.PROCESSED / "raw_all.parquet"
    if cache.exists() and not reload:
        print(f"1. using cached {cache.name}")
        return pd.read_parquet(cache)
    print("1. reading FIT files ...")
    raw = load_fit.load_dir(config.RAW_DIR, extra_fields=config.EXTRA_FIT_FIELDS)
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

    # drop sensor errors in the target (outside the plausible range)
    raw = config.drop_bad_target(raw)

    # 2. PHR methodology: trim, interpolate, convolve per session
    print(f"2. {config.MODEL_NAME} preprocessing (trim / interpolate / convolve) ...")
    df = method.preprocess_sessions(
        raw, "session_id",
        power_col="power", heart_rate_col=config.TARGET,
        max_gap=config.MAX_GAP, window_size=config.WINDOW,
    )
    # every second of every ride, before the first WINDOW-1 rows are dropped:
    # what kernel.py needs to fit a kernel on some rides and apply it to others
    df["row_in_session"] = df.groupby("session_id").cumcount()
    df[["session_id", "row_in_session", "power", config.TARGET]].to_parquet(
        config.PROCESSED / config.HISTORY_FILE, index=False)

    # 3. engineered features then drop rows that never got a convolved value
    print("3. engineered features ...")
    df = features.add_features(df).dropna(subset=["convolved_pedal_power"])

    # 3b. weather from Open-Meteo joined by GPS + time (needs internet)
    print("3b. weather (Open-Meteo) ...")
    df = weather.add_weather(df, config.WEATHER_CACHE)

    feat_path = config.PROCESSED / config.FEATURES_FILE
    df.to_parquet(feat_path, index=False)
    print(f"   {len(df)} rows -> {feat_path}")

    # 4. kernel figure
    print("4. kernel ...")
    raw_k, smooth_k = method.extract_kernel(
        df, "power", config.TARGET, config.WINDOW, config.POLY_DEG)
    plots.plot_kernel(raw_k, smooth_k, config.FIG_DIR / "kernel.png", config.POLY_DEG,
                      target_label=config.TARGET_LABEL, model_name=config.MODEL_NAME)

    # 5. XGBoost: train on everything (for importance), score honestly on a time split
    print("5. XGBoost + feature importance ...")
    feats = [f for f in config.FEATURES if f in df.columns]
    missing = [f for f in config.FEATURES if f not in df.columns]
    print(f"   features: {len(config.FEATURES)} listed, {len(feats)} used"
          + (f", MISSING {missing}" if missing else ""))

    # kernel fit: "own" keeps the frozen method's CPP; "train" fits the kernel on
    # training rides only (all rides for the importance model, earliest rides for the time split)
    kernel = None
    if config.KERNEL_FIT == "train":
        history = pd.read_parquet(config.PROCESSED / config.HISTORY_FILE)
        kernel = TrainKernel(history, df, "power", config.TARGET, config.WINDOW, config.POLY_DEG)
        df_all = df.assign(convolved_pedal_power=kernel.cpp_for(kernel.sessions))
    else:
        df_all = df
    print(f"   kernel fit: {config.KERNEL_FIT}")
    m, r2_full = model.train_full(df_all, feats, config.TARGET, config.XGB_PARAMS)
    imp = model.feature_importance(m, feats)
    plots.plot_importance(imp, config.FIG_DIR / "feature_importance.png", config.TARGET_LABEL)
    imp.sort_values(ascending=False).to_csv(config.TAB_DIR / "feature_importance.csv")

    # SHAP importance
    print("5b. SHAP importance ...")
    shp = model.shap_importance(m, df_all[feats])
    plots.plot_shap(shp, config.FIG_DIR / "shap_importance.png", config.TARGET_LABEL, config.UNIT)
    shp.sort_values(ascending=False).to_csv(config.TAB_DIR / "shap_importance.csv")

    r2_test, mae_test, n_test = model.time_split_eval(
        df, feats, config.TARGET, config.XGB_PARAMS, kernel=kernel)

    # 6. report + save metrics
    metrics = {"rows": len(df), "r2_full": r2_full,
               "r2_time_split": r2_test, "mae_time_split": mae_test,
               "n_test_sessions": n_test, "kernel_fit": config.KERNEL_FIT}
    with open(config.TAB_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== RESULTS ===")
    print(f"rows used:                 {len(df)}")
    print(f"R2 full-fit (in-sample):   {r2_full:.3f}")
    print(f"R2 time-split ({n_test} out):     {r2_test:.3f}   MAE {mae_test:.1f} {config.UNIT}")
    print("top features:")
    print(imp.sort_values(ascending=False).head(6).round(3).to_string())
    print(f"\nfigures -> {config.FIG_DIR}")


if __name__ == "__main__":
    main(reload="--reload" in sys.argv)