"""
model.py : the XGBoost model on top of PHR: train, score, feature importance.

"""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error


def train_full(df, features, target, params):
    """Fit one model on all rows. Used for feature importance"""
    model = XGBRegressor(**params).fit(df[features], df[target])
    r2 = model.score(df[features], df[target])
    return model, r2


def feature_importance(model, features) -> pd.Series:
    """Return each feature's importance as a sorted Series (biggest last)"""
    return pd.Series(model.feature_importances_, index=features).sort_values()


def shap_importance(model, X, sample=100000, seed=42):
    """Mean absolute SHAP value per feature
    """
    import xgboost as xgb
    if len(X) > sample:                           # subsample for speed on big data
        X = X.sample(sample, random_state=seed)
    booster = model.get_booster()
    dm = xgb.DMatrix(X, feature_names=list(X.columns))
    contribs = booster.predict(dm, pred_contribs=True)   # last column is the bias term
    mean_abs = pd.Series(np.abs(contribs[:, :-1]).mean(axis=0), index=X.columns)
    return mean_abs.sort_values()


def time_split_eval(df, features, target, params, test_frac=0.2, kernel=None):
    """Honest score: train on the earliest sessions test on the latest ones.

    kernel: None uses the convolved_pedal_power in df; a kernel.TrainKernel
    rebuilds it from a kernel fitted on the earliest (training) sessions only.
    """
    order = df.groupby("session_id")["timestamp"].min().sort_values().index.tolist()
    n_test = max(1, round(len(order) * test_frac))
    test_ids = set(order[-n_test:])                       # the latest sessions
    if kernel is not None:
        df = df.assign(convolved_pedal_power=kernel.cpp_for(order[:-n_test]))

    train = df[~df["session_id"].isin(test_ids)]
    test = df[df["session_id"].isin(test_ids)]

    model = XGBRegressor(**params).fit(train[features], train[target])
    pred = model.predict(test[features])
    r2 = r2_score(test[target], pred)
    mae = mean_absolute_error(test[target], pred)
    return r2, mae, n_test