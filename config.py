"""
config.py: every path and tunable number in one place.

"""
from pathlib import Path

#folders
ROOT      = Path(__file__).parent
RAW_DIR   = ROOT / "data" / "raw"           # .fit files here
PROCESSED = ROOT / "data" / "processed"     # generated parquet tables 
FIG_DIR   = ROOT / "outputs" / "figures"    # generated plots
TAB_DIR   = ROOT / "outputs" / "tables"     # generated csv / json
WEATHER_CACHE = ROOT / "data" / "weather_cache"   # cached Open-Meteo responses

#preprocessing 
MAX_GAP  = 10      # interpolate NaN gaps up to this many seconds; longer gaps are cut
WINDOW   = 180     # convolution window: 180 s = 3 min of past power influences current HR
POLY_DEG = 10      # degree of the polynomial used to smooth the raw kernel
KERNEL_FIT = "train"   # "train": kernel fitted on the training rides only (src/kernel.py)
                       # "own":   frozen method, each ride's CPP from a kernel fitted on that ride's own target
HR_MAX   = 186     # this rider's true max HR; samples above this are sensor errors dropped
MIN_ROWS = 1800    # drop whole sessions shorter than this many rows (~30 min @1Hz)

# model 
MODEL_NAME = "PHR"                           # used in titles and printouts
TARGET = "heart_rate"                        # PHR predicts heart rate
TARGET_LABEL = "heart rate"                  # used in plot titles and printouts
UNIT = "bpm"                                 # unit of the target
FEATURES_FILE = "phr_features.parquet"       # feature table written by run.py, read by run_experiment.py
HISTORY_FILE = "kernel_history.parquet"      # every second of every ride before trimming the first WINDOW-1 rows
EXTRA_FIT_FIELDS = {}                        # extra FIT record fields to load, e.g. {"tyme_minute_volume": "ventilation"}

# XGBoost settings copied verbatim from the reference PHR.prediction()
XGB_PARAMS = dict(
    n_estimators=500, max_depth=5, learning_rate=0.03,
    subsample=0.7, colsample_bytree=0.7, min_child_weight=20,
    reg_lambda=2.0, random_state=42, n_jobs=-1, tree_method="hist",
)

# feature groups for the experiment (run_experiment.py); FEATURES is all of them
GROUP_A = [  # sensor data + CPP (convolved_pedal_power is the headline feature)
    "convolved_pedal_power", "elevation", "distance", "speed", "cadence", "temperature",
]
GROUP_B = [  # everything computed
    "grade", "slope_rolling", "slope_change", "altitude_change", "altitude_rolling",
    "cumulative_power", "cumulative_gain", "duration_s",
    # no cumulative_hr: it is a running sum of the target (heart rate), so it leaks the answer
    "avg_power_10min", "avg_power_20min", "avg_power_30min",
    "avg_power_40min", "avg_power_50min", "avg_power_60min",
    "accumulated_power_600", "accumulated_power_1200", "accumulated_power_1800",
    "accumulated_power_2400", "accumulated_power_3000", "accumulated_power_3600",
]
GROUP_C = [  # weather
    "w_temp", "w_humidity", "w_dewpoint", "w_windspeed", "w_winddir",
    "w_solar", "w_cloudcover", "w_precip", "w_pressure", "w_windgust",
]
FEATURES = GROUP_A + GROUP_B + GROUP_C


def drop_bad_target(raw):
    """Drop sensor-error samples of the target. PHR: heart rate above the rider's max."""
    return raw[~(raw[TARGET] > HR_MAX)]
