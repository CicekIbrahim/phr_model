# PHR model (power -> heart rate)

Replication of the Leiden Power-Heart-Rate model. Learns a convolution kernel
(how recent power drives current heart rate), builds convolved pedal power, and
fits an XGBoost model with heart rate as the target. Produces the kernel plot
and the feature importance plots.

## Layout

    config.py          all paths, parameters, feature groups and labels (edit here)
    run.py             builds the features, kernel plot, importance, time-split score
    run_experiment.py  leave-one-day-out experiment over the feature groups A, A+B, A+C, A+B+C
    src/
      method.py        FROZEN: the PHR methodology (trim, interpolate, convolve, kernel)
      kernel.py        kernel fitted on training rides only, applied to any ride (KERNEL_FIT = "train")
      load_fit.py      read .fit files into a DataFrame (extra device fields via config)
      features.py      engineered features (rolling/cumulative/terrain)
      weather.py       hourly weather from the Open-Meteo archive (needs GPS + internet)
      model.py         XGBoost train + feature importance + SHAP + time-split score
      experiment.py    leave-one-day-out, summary, distribution plots, LaTeX tracker
      plots.py         kernel + importance figures
    data/
      raw/             put the .fit files here
      processed/       generated parquet tables
    outputs/
      figures/         kernel.png, feature_importance.png, shap_importance.png
      tables/          feature_importance.csv, shap_importance.csv, metrics.json
      experiment/      lodo_*.csv, summary.csv, plots, results.tex

## Run

    pip install -r requirements.txt
    # copy the .fit files into data/raw/
    python run.py
    python run_experiment.py

Re-read the FIT files from scratch (after changing data/raw):

    python run.py --reload

run_experiment.py reuses outputs/experiment/lodo_<setup>.csv when they were
made with the same KERNEL_FIT and number of features. To rerun everything:

    python run_experiment.py --fresh

## Kernel fit (config.KERNEL_FIT)

    "train"  default. The kernel is fitted on the training rides only and then
             applied to the test ride, which only needs its power. In
             leave-one-day-out this happens in every fold; the time split fits
             on the earliest rides.
    "own"    the frozen method: every ride's convolved_pedal_power comes from a
             kernel fitted on that ride's own heart rate. Reproduces the original
             numbers, but the test ride helps build its own feature.

cumulative_hr is not a feature: with heart rate as the target it is a running
sum of the answer.

## Using it for another target

Everything target-specific is in config.py: TARGET, TARGET_LABEL, UNIT,
MODEL_NAME, FEATURES_FILE, EXTRA_FIT_FIELDS (device fields to read from the FIT
files) and drop_bad_target() (which samples count as sensor errors).
