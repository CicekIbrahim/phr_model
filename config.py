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
HR_MAX   = 186     # this rider's true max HR; samples above this are sensor errors dropped
MIN_ROWS = 1800    # drop whole sessions shorter than this many rows (~30 min @1Hz)

# model 
TARGET = "heart_rate"                        # PHR predicts heart rate

# XGBoost settings copied verbatim from the reference PHR.prediction()
XGB_PARAMS = dict(
    n_estimators=500, max_depth=5, learning_rate=0.03,
    subsample=0.7, colsample_bytree=0.7, min_child_weight=20,
    reg_lambda=2.0, random_state=42, n_jobs=-1, tree_method="hist",
)

# columns fed to XGBoost. convolved_pedal_power is the headline feature
FEATURES = [
    "convolved_pedal_power",
    "elevation", "distance", "speed", "cadence", "temperature",

    "grade", "slope_rolling", "slope_change", "altitude_change", "altitude_rolling",
    "cumulative_power", "cumulative_hr", "cumulative_gain", "duration_s",

    "avg_power_10min", 
    "avg_power_20min", "avg_power_30min","avg_power_40min", "avg_power_50min", "avg_power_60min",

    "accumulated_power_600", "accumulated_power_1200", "accumulated_power_1800",
    "accumulated_power_2400", "accumulated_power_3000", "accumulated_power_3600",

    "w_temp", "w_humidity", "w_dewpoint", "w_windspeed", "w_winddir",
    "w_solar", "w_cloudcover", "w_precip", "w_pressure", "w_windgust",
]