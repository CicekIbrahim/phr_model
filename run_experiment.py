"""
run_experiment.py:  the feature-group experiment 

Four setups each run LODO:
    A       sensor data + CPP
    A+B     + all computed features 
    A+C     + weather
    A+B+C   everything

"""
import sys
import pandas as pd

import config
from src import experiment

#  feature groups 
GROUP_A = [  # sensor data + CPP
    "convolved_pedal_power", "elevation", "distance", "speed", "cadence", "temperature",
]
GROUP_B = [  # everything computed
    "grade", "slope_rolling", "slope_change", "altitude_change", "altitude_rolling",
    "cumulative_power", "cumulative_hr", "cumulative_gain", "duration_s",
    "avg_power_10min", "avg_power_20min", "avg_power_30min",
    "avg_power_40min", "avg_power_50min", "avg_power_60min",
    "accumulated_power_600", "accumulated_power_1200", "accumulated_power_1800",
    "accumulated_power_2400", "accumulated_power_3000", "accumulated_power_3600",
]
GROUP_C = [  # weather
    "w_temp", "w_humidity", "w_dewpoint", "w_windspeed", "w_winddir",
    "w_solar", "w_cloudcover", "w_precip", "w_pressure", "w_windgust",
]

SETUPS = {
    "A":     GROUP_A,
    "A+B":   GROUP_A + GROUP_B,
    "A+C":   GROUP_A + GROUP_C,
    "A+B+C": GROUP_A + GROUP_B + GROUP_C,
}


def main():
    feat_path = config.PROCESSED / "phr_features.parquet"
    if not feat_path.exists():
        sys.exit(f"Missing {feat_path}. Run `python run.py` first to build the features.")

    df = pd.read_parquet(feat_path)
    print(f"Loaded {len(df)} rows, {df['session_id'].nunique()} days\n")

    out_dir = config.ROOT / "outputs" / "experiment"
    summ, _ = experiment.run_setups(df, SETUPS, config.TARGET, config.XGB_PARAMS, out_dir)

    print("\n=== SUMMARY ===")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
