"""
kernel.py : fit the PHR kernel on training rides only, and apply it to any ride.

The method (method.convolve_power) fits a kernel on each ride's own
target and uses it to build that same ride's convolved_pedal_power.

Here the kernel is fitted on the training rides only, with the same steps as the
 method (least squares of the target on the last WINDOW seconds of power,
degree-POLY_DEG polynomial over the coefficients, scaled to sum to 1), and then
applied to any ride, which only needs its power.

config.KERNEL_FIT picks the version:
    "own"    the method: each ride's CPP from a kernel fitted on that ride
    "train"  this file: CPP from a kernel fitted on the training rides only

Usage:
    k = TrainKernel(history, df, ...)      # history = run.py's kernel history file
    df["convolved_pedal_power"] = k.cpp_for(train_sessions)
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def lag_matrix(power, window):
    """Row t = power at t, t-1, ..., t-window+1 (column i = power i seconds ago,
    like the method's shift(i)). Rows without full history are NaN."""
    pad = np.concatenate([np.full(window - 1, np.nan), np.asarray(power, float)])
    return sliding_window_view(pad, window)[:, ::-1]


def smooth_kernel(raw, poly_degree):
    """Polynomial over the raw coefficients, scaled to sum to 1 (as in the method)."""
    x = np.arange(len(raw))
    k = np.poly1d(np.polyfit(x, raw, poly_degree))(x)
    return k / k.sum()


class TrainKernel:
    """Kernel fitted on a chosen set of rides, applied to every ride.

    history: one row per second of every ride AFTER preprocessing and BEFORE the
             first window-1 rows are dropped (run.py saves it), with columns
             session_col, "row_in_session", power_col, target_col.
    df:      the feature table the model uses (has session_col and "row_in_session");
             cpp_for() returns values in its row order.
    """

    def __init__(self, history, df, power_col, target_col, window, poly_degree, session_col="session_id"):
        self.window, self.poly_degree = window, poly_degree
        self.sums, self.power, offsets, start = {}, [], {}, 0
        for sid, g in history.groupby(session_col, sort=True):
            g = g.sort_values("row_in_session")
            p = g[power_col].to_numpy(float)
            y = g[target_col].to_numpy(float)
            L = lag_matrix(p, window)
            ok = ~np.isnan(L).any(axis=1) & ~np.isnan(y)
            X, yy = L[ok], y[ok]
            # least-squares pieces per ride, so a fold's kernel is a sum, not a refit
            self.sums[sid] = (X.T @ X, X.sum(axis=0), X.T @ yy, yy.sum(), len(yy))
            self.power.append(p)
            offsets[sid] = start
            start += len(p)
        # position of every df row inside the stacked ride histories
        sids = df[session_col].to_numpy()
        self.index = np.array([offsets[s] for s in sids]) + df["row_in_session"].to_numpy()
        self.sessions = list(self.sums)
        self._cache = {}

    def fit(self, train_sessions):
        """Kernel (length window, sums to 1) from least squares on the given rides, with intercept."""
        G, sx, h, sy, n = (sum(parts) for parts in zip(*(self.sums[s] for s in train_sessions)))
        Gc = G - np.outer(sx, sx) / n           # centring = fitting an intercept
        hc = h - sx * sy / n
        raw = np.linalg.solve(Gc, hc)
        return smooth_kernel(raw, self.poly_degree)

    def apply(self, kernel):
        """CPP for every df row with the given kernel (NaN without full history)."""
        cpp = np.concatenate([lag_matrix(p, self.window) @ kernel for p in self.power])
        return cpp[self.index]

    def cpp_for(self, train_sessions):
        """CPP for every df row, from a kernel fitted on train_sessions only."""
        key = frozenset(s for s in train_sessions if s in self.sums)
        if key not in self._cache:
            self._cache = {key: self.apply(self.fit(sorted(key)))}   # keep only the latest fold
        return self._cache[key]
