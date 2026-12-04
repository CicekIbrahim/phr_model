"""
run_experiment.py:  the feature-group experiment 

Four setups each run LODO (add --fresh to rerun setups that are already saved):
    A       sensor data + CPP
    A+B     + all computed features 
    A+C     + weather
    A+B+C   everything

"""
import sys
import pandas as pd

import config
from src import experiment
from src.kernel import TrainKernel

# feature groups live in config.py
SETUPS = {
    "A":     config.GROUP_A,
    "A+B":   config.GROUP_A + config.GROUP_B,
    "A+C":   config.GROUP_A + config.GROUP_C,
    "A+B+C": config.GROUP_A + config.GROUP_B + config.GROUP_C,
}


def main():
    feat_path = config.PROCESSED / config.FEATURES_FILE
    if not feat_path.exists():
        sys.exit(f"Missing {feat_path}. Run `python run.py` first to build the features.")

    df = pd.read_parquet(feat_path)
    print(f"Loaded {len(df)} rows, {df['session_id'].nunique()} days, kernel fit '{config.KERNEL_FIT}'\n")

    kernel = None
    if config.KERNEL_FIT == "train":
        hist_path = config.PROCESSED / config.HISTORY_FILE
        if not hist_path.exists() or "row_in_session" not in df.columns:
            sys.exit(f"Missing {hist_path.name} or row_in_session. Run `python run.py` again first.")
        kernel = TrainKernel(pd.read_parquet(hist_path), df, "power", config.TARGET,
                             config.WINDOW, config.POLY_DEG)

    out_dir = config.ROOT / "outputs" / "experiment"
    summ, _ = experiment.run_setups(df, SETUPS, config.TARGET, config.XGB_PARAMS, out_dir,
                                    unit=config.UNIT, title=f"{config.MODEL_NAME} model",
                                    kernel=kernel, kernel_fit=config.KERNEL_FIT,
                                    resume="--fresh" not in sys.argv)

    print("\n=== SUMMARY ===")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
