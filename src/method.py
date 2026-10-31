"""
method.py: THE PHR METHODOLOGY

"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def preprocess_sessions(df, session_col, **kwargs):
    """Apply individual_preprocess() to each session separately then stack them """
    processed = [
        individual_preprocess(group, **kwargs)
        for _, group in df.groupby(session_col, sort=False)
    ]
    return pd.concat(processed, ignore_index=True)


def individual_preprocess(df, power_col, heart_rate_col, max_gap, window_size):
    """Run the full preprocessing chain on one session: trim, interpolate, convolve."""
    df = trim_edges(df, power_col, heart_rate_col)
    df = interpolate(df, power_col, heart_rate_col, max_gap, window_size)
    df = convolve_power(df, power_col, heart_rate_col, window_size)
    pd.set_option("mode.chained_assignment", None)
    return df


def trim_edges(df, power_col, heart_rate_col):
    """Cut leading and trailing rows where power or HR is missing or zero """
    mask = df[[power_col, heart_rate_col]].isnull().any(axis=1) | (df[[power_col, heart_rate_col]] == 0).any(axis=1)
    valid = ~mask
    if not valid.any():
        return df.iloc[0:0]        
    first = valid.idxmax()        
    last = valid[::-1].idxmax()    
    return df.loc[first:last]


def interpolate(df, power_col, heart_rate_col, max_gap, window_size):
    """Fill short gaps by linear interpolation; cut long gaps out entirely"""
    df[power_col] = pd.to_numeric(df[power_col], errors="coerce")
    df[heart_rate_col] = pd.to_numeric(df[heart_rate_col], errors="coerce")

    for col in [power_col, heart_rate_col]:
        is_nan = df[col].isna()
        # label each run of consecutive NaNs, then measure each run's length
        nan_groups = is_nan.ne(is_nan.shift()).cumsum()
        nan_group_sizes = is_nan.groupby(nan_groups).transform("sum")
        exceeds_max = is_nan & (nan_group_sizes > max_gap)

        if exceeds_max.any():
            # also drop the window_size rows that follow each too-long gap
            drop_mask = exceeds_max.copy()
            for i in range(1, window_size + 1):
                drop_mask = drop_mask | exceeds_max.shift(i, fill_value=False)
            df = df[~drop_mask]

        df[col] = df[col].interpolate(method="linear")
    return df


def convolve_power(df, power_col, heart_rate_col, window_size=180, poly_degree=10):
    """
    Build convolved_pedal_power: power weighted by how much each recent second affects current heart rate.
    """
    df = df.reset_index(drop=True)   # positional index so numpy and pandas line up

    # feature_matrix[row, i] = power i seconds before this row
    feature_matrix = np.column_stack([
        df[power_col].shift(i).values for i in range(window_size)
    ])

    # the first window_size rows have NaNs (no full history) exclude them
    valid_mask = ~np.isnan(feature_matrix).any(axis=1)
    X = feature_matrix[valid_mask]
    if X.shape[0] == 0:
        return df.iloc[0:0]

    # regress past-power window onto HR; the 180 coefficients are the raw kernel
    y = df[heart_rate_col].values[valid_mask]
    reg = LinearRegression().fit(X, y)
    raw_coefficients = reg.coef_

    # smooth the raw coefficients with a polynomial so the kernel is a clean curve
    x_coef = np.arange(len(raw_coefficients))
    polymod = np.poly1d(np.polyfit(x_coef, raw_coefficients, poly_degree))
    convolution_coefficients = polymod(x_coef)

    # normalise so the weights sum to 1 (convolved power stays in watt units)
    convolution_coefficients = convolution_coefficients / convolution_coefficients.sum()

    # apply the kernel: weighted sum of the past window = convolved pedal power
    df["convolved_pedal_power"] = np.nan
    df.loc[valid_mask, "convolved_pedal_power"] = (
        feature_matrix[valid_mask] * convolution_coefficients
    ).sum(axis=1)
    return df


def extract_kernel(df, power_col, heart_rate_col, window_size, poly_degree, session_col="session_id"):
    """Return the kernel (raw coefficients + smoothed curve) for plotting.

    convolve_power computes a kernel per session and discards it. This pools the valid windows from every session and fits one global kernel
    """
    Xs, ys = [], []
    for _, grp in df.groupby(session_col, sort=False):
        fm = np.column_stack([grp[power_col].shift(i).values for i in range(window_size)])
        mask = ~np.isnan(fm).any(axis=1) & ~grp[heart_rate_col].isna().values
        if mask.any():
            Xs.append(fm[mask])
            ys.append(grp[heart_rate_col].values[mask])

    X = np.vstack(Xs)
    y = np.concatenate(ys)
    raw = LinearRegression().fit(X, y).coef_
    x = np.arange(window_size)
    smooth = np.poly1d(np.polyfit(x, raw, poly_degree))(x)
    return raw, smooth
