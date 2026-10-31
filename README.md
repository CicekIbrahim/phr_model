# PHR model (power -> heart rate)

Replication of the Leiden Power-Heart-Rate model. Learns a convolution kernel
(how recent power drives current heart rate), builds convolved pedal power, and
fits an XGBoost model with heart rate as the target. Produces the kernel plot
and the feature importance plot.

## Layout

    config.py          all paths + parameters (edit here)
    run.py             runs the whole thing
    src/
      method.py        FROZEN: the PHR methodology (trim, interpolate, convolve, kernel)
      load_fit.py      read .fit files into a DataFrame
      features.py      engineered features (rolling/cumulative/terrain)
      model.py         XGBoost train + feature importance + time-split score
      plots.py         kernel + importance figures
    data/
      raw/             put the .fit files here
      processed/       generated parquet tables
    outputs/
      figures/         kernel.png, feature_importance.png
      tables/          feature_importance.csv, metrics.json

## Run

    pip install -r requirements.txt
    # copy the .fit files into data/raw/
    python run.py

Re-read the FIT files from scratch (after changing data/raw):

    python run.py --reload
