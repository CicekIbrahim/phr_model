"""
experiment.py : leave-one-day-out (LODO) feature group experiment.

"""
from pathlib import Path
import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error


def leave_one_day_out(df, features, target, params, day_col="session_id", kernel=None):
    """One row per day: train on every other day, test on the held out day.

    kernel: None uses the convolved_pedal_power already in df (the frozen method,
    each ride's own kernel). A kernel.TrainKernel rebuilds it in every fold from a
    kernel fitted on that fold's training days only.
    """
    rows = []
    days = sorted(df[day_col].unique())
    if kernel is not None:
        df = df.copy()
    for i, d in enumerate(days, 1):
        if kernel is not None:
            df["convolved_pedal_power"] = kernel.cpp_for([x for x in days if x != d])
        train = df[df[day_col] != d]
        test = df[df[day_col] == d]
        if len(train) == 0 or len(test) == 0:
            continue
        model = XGBRegressor(**params).fit(train[features], train[target])
        pred = model.predict(test[features])
        rows.append({
            "day": d,
            "r2": r2_score(test[target], pred),
            "mae": mean_absolute_error(test[target], pred),
            "n_test": len(test),
        })
        print(f"    day {i:2d}/{len(days)} (id {d}): "
              f"R2 {rows[-1]['r2']:.3f}  MAE {rows[-1]['mae']:.2f}")
    return pd.DataFrame(rows)


def run_setups(df, setups, target, params, out_dir, run_label=None, resume=True,
               unit="bpm", title="PHR model", kernel=None, kernel_fit="own"):
    """Run LODO for each setup. Saves per-day CSVs, a summary, and PDF plots.

    unit and title only change labels (bpm for heart rate, L/min for ventilation).
    kernel / kernel_fit: see leave_one_day_out; kernel_fit is "own" or "train".
    resume=True reuses lodo_<setup>.csv if it was made with the same kernel_fit
    and the same number of features; otherwise the setup is run again.
    """
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    run_label = run_label or datetime.date.today().isoformat()

    per_day, summary = {}, []
    for name, feats in setups.items():
        feats = [f for f in feats if f in df.columns]
        csv = out_dir / f"lodo_{name.replace('+', '')}.csv"

        res = pd.read_csv(csv) if (resume and csv.exists()) else None
        if res is not None and _matches(res, kernel_fit, len(feats)):   # skip finished setups on a rerun
            print(f"[{name}] loaded cached {csv.name}")
        else:
            print(f"[{name}] {len(feats)} features, kernel fit '{kernel_fit}', "
                  f"running {df['session_id'].nunique()} folds ...")
            res = leave_one_day_out(df, feats, target, params, kernel=kernel)
            res["kernel_fit"], res["n_features"] = kernel_fit, len(feats)
            res.to_csv(csv, index=False)

        per_day[name] = res
        for metric in ("r2", "mae"):
            s = res[metric].dropna()
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            summary.append({"setup": name, "metric": metric,
                            "mean": s.mean(), "std": s.std(),
                            "median": s.median(), "iqr": q3 - q1,
                            "mad": (s - s.median()).abs().median(),
                            "n_days": len(res), "n_features": len(feats)})
        r2s, maes = res["r2"].dropna(), res["mae"].dropna()
        print(f"[{name}] R2 median {r2s.median():.3f} (IQR {r2s.quantile(0.75)-r2s.quantile(0.25):.3f})   "
              f"MAE median {maes.median():.2f} (IQR {maes.quantile(0.75)-maes.quantile(0.25):.2f}) {unit}\n")

    summ = pd.DataFrame(summary)
    summ.to_csv(out_dir / "summary.csv", index=False)
    _plot_pdf(per_day, "mae", out_dir / f"pdf_mae_{run_label}.png", f"MAE ({unit})")
    _plot_pdf(per_day, "r2", out_dir / f"pdf_r2_{run_label}.png", "R2", xlim=(-0.5, 1.02))
    _plot_vs_duration(per_day, out_dir / f"metric_vs_duration_{run_label}.png", unit)
    write_latex(summ, out_dir / "results.tex", run_label, unit, title)
    return summ, per_day


def _matches(res, kernel_fit, n_features):
    """Was a cached LODO file made with these settings? (Files from before this
    check have no kernel_fit column: they were made with the frozen method.)"""
    made_with = res["kernel_fit"].iloc[0] if "kernel_fit" in res else "own"
    same_n = res["n_features"].iloc[0] == n_features if "n_features" in res else True
    return made_with == kernel_fit and same_n


def _plot_pdf(per_day, metric, path, xlabel, xlim=None):
    """Overlay the per-day distribution (KDE) of a metric for every setup.

    Labels use median and IQR, which the negative-R2 outlier days don't distort.
    xlim crops the view (e.g. R2's long negative tail) without changing the KDE.
    """
    from scipy.stats import gaussian_kde
    plt.figure(figsize=(8, 5))
    for name, res in per_day.items():
        v = res[metric].dropna().values
        if len(v) < 2:
            continue
        med = np.median(v)
        iqr = np.subtract(*np.percentile(v, [75, 25]))
        label = f"{name}  (median {med:.2f}, IQR {iqr:.2f})"
        try:                                        # smooth PDF via KDE
            xs = np.linspace(v.min(), v.max(), 200)
            plt.plot(xs, gaussian_kde(v)(xs), lw=2, label=label)
        except Exception:                           # fallback if KDE fails
            plt.hist(v, bins=12, density=True, alpha=0.35, label=label)
    if xlim:
        plt.xlim(*xlim)
    plt.xlabel(xlabel); plt.ylabel("density")
    plt.title("Per-day distribution, leave-one-day-out")
    plt.legend(fontsize=9); plt.tight_layout()
    plt.savefig(path, dpi=140); plt.close()


def _plot_vs_duration(per_day, path, unit="bpm"):
    """Scatter per-day R2 and MAE against test-ride duration (minutes).

    Answers 'do shorter stages score worse?'. Spearman rho per setup is in the
    legend; it is rank-based so the anomalous days do not dominate it.
    """
    from scipy.stats import spearmanr
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, res in per_day.items():
        mins = res["n_test"] / 60.0
        rho_r2 = spearmanr(mins, res["r2"]).correlation
        rho_mae = spearmanr(mins, res["mae"]).correlation
        ax[0].scatter(mins, res["r2"], s=30, alpha=0.7, label=f"{name}  (rho {rho_r2:+.2f})")
        ax[1].scatter(mins, res["mae"], s=30, alpha=0.7, label=f"{name}  (rho {rho_mae:+.2f})")
    ax[0].axhline(0, color="#aaaaaa", lw=1, ls="--")
    ax[0].set_xlabel("test-ride duration (min)"); ax[0].set_ylabel("R2")
    ax[0].set_title("R2 vs duration")
    ax[1].set_xlabel("test-ride duration (min)"); ax[1].set_ylabel(f"MAE ({unit})")
    ax[1].set_title("MAE vs duration")
    for a in ax:
        a.grid(alpha=0.25); a.legend(fontsize=8)
    fig.suptitle("Per-day performance vs test-ride length, leave-one-day-out", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------------------
# LaTeX tracker: appends a dated section to outputs/experiment/results.tex,
# so results accumulate run over run.
# ---------------------------------------------------------------------------
_PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\title{@TITLE@: experiment tracker}
\author{Ibrahim \c{C}i\c{c}ek}
\begin{document}
\maketitle
"""


def write_latex(summ, tex_path, run_label, unit="bpm", title="PHR model"):
    tex_path = Path(tex_path)

    piv = {}
    for _, r in summ.iterrows():
        piv.setdefault(r["setup"], {})[r["metric"]] = r

    n_days = int(next(iter(piv.values()))["r2"]["n_days"])
    lines = [f"\\section*{{Run {run_label}: {title}, leave-one-day-out "
             f"({n_days-1} train, 1 test, {n_days} folds)}}",
             "\\begin{tabular}{lrrr}", "\\toprule",
             f"Setup & \\#feat & $R^2$ median (IQR) & MAE {unit} median (IQR) \\\\",
             "\\midrule"]
    for setup in piv:
        r2, mae = piv[setup]["r2"], piv[setup]["mae"]
        lines.append(f"{setup} & {int(r2['n_features'])} & "
                     f"${r2['median']:.3f}$ ({r2['iqr']:.3f}) & "
                     f"${mae['median']:.2f}$ ({mae['iqr']:.2f}) \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "",
              f"\\begin{{figure}}[h]\\centering",
              f"\\includegraphics[width=0.49\\textwidth]{{pdf_mae_{run_label}.png}}",
              f"\\includegraphics[width=0.49\\textwidth]{{pdf_r2_{run_label}.png}}",
              f"\\caption{{Per-day MAE and $R^2$ distributions, {run_label}. "
              f"R$^2$ axis clipped at -0.5.}}",
              f"\\end{{figure}}", "",
              f"\\begin{{figure}}[h]\\centering",
              f"\\includegraphics[width=0.9\\textwidth]{{metric_vs_duration_{run_label}.png}}",
              f"\\caption{{Per-day R$^2$ and MAE vs test-ride duration, {run_label}.}}",
              f"\\end{{figure}}", "\\clearpage", ""]
    block = "\n".join(lines) + "\n"

    if tex_path.exists():                            # append before \end{document}
        txt = tex_path.read_text().replace("\\end{document}", block + "\\end{document}")
    else:
        txt = _PREAMBLE.replace("@TITLE@", title) + block + "\\end{document}\n"
    tex_path.write_text(txt)
    print(f"LaTeX tracker updated: {tex_path}")
