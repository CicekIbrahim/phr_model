"""
plots.py: the two figures: the convolution kernel and the feature importance
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")                 # render to file, no screen needed
import matplotlib.pyplot as plt


def plot_kernel(raw, smooth, path, poly_degree, target_label="heart rate", model_name="PHR"):
    """Kernel curve: raw 180 coefficients + smoothed polynomial"""
    x = np.arange(len(raw))           # seconds into the past (0 = now)
    plt.figure(figsize=(7, 4))
    plt.plot(x, raw,    color="#3b6fb6", lw=0.8, alpha=0.7, label="empirical (180-coef LR)")
    plt.plot(x, smooth, color="#e08214", lw=2.2, label=f"{poly_degree}-deg polynomial")
    plt.axhline(0, color="k", lw=0.5)
    plt.gca().invert_xaxis()          
    plt.xlabel("seconds into the past")
    plt.ylabel(f"weight on current {target_label}")
    plt.title(f"{model_name} convolution kernel")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def _barh(importance, path, xlabel, title):
    """Shared horizontal bar chart. Height scales with the number of features."""
    n = len(importance)
    height = max(4.5, 0.32 * n)                 # ~0.32 inch per bar
    plt.figure(figsize=(9, height))
    plt.barh(importance.index, importance.values, color="#3b6fb6")
    plt.xlabel(xlabel)
    plt.title(title)
    plt.yticks(fontsize=9)
    plt.margins(y=0.01)                          # trim the empty space top/bottom
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_importance(importance, path, target_label="heart rate"):
    """XGBoost built-in importance."""
    _barh(importance, path, "XGBoost importance", f"Feature importance (target: {target_label})")


def plot_shap(importance, path, target_label="heart rate", unit="bpm"):
    """SHAP importance: mean absolute effect on the predicted target, in its unit."""
    _barh(importance, path, f"mean |SHAP value|  ({unit})",
          f"Feature importance (SHAP, target: {target_label})")
