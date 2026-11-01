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


def leave_one_day_out(df, features, target, params, day_col="session_id"):
    """One row per day: train on every other day, test on the held out day."""
    rows = []
    days = sorted(df[day_col].unique())
    for i, d in enumerate(days, 1):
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


def run_setups(df, setups, target, params, out_dir, run_label=None, resume=True):
    """Run LODO for each setup. Saves per-day CSVs, a summary, and PDF plots."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    run_label = run_label or datetime.date.today().isoformat()

    per_day, summary = {}, []
    for name, feats in setups.items():
        feats = [f for f in feats if f in df.columns]
        csv = out_dir / f"lodo_{name.replace('+', '')}.csv"

        if resume and csv.exists():                 # skip finished setups on a rerun
            res = pd.read_csv(csv)
            print(f"[{name}] loaded cached {csv.name}")
        else:
            print(f"[{name}] {len(feats)} features, running 42 folds ...")
            res = leave_one_day_out(df, feats, target, params)
            res.to_csv(csv, index=False)

        per_day[name] = res
        for metric in ("r2", "mae"):
            summary.append({"setup": name, "metric": metric,
                            "mean": res[metric].mean(), "std": res[metric].std(),
                            "n_days": len(res), "n_features": len(feats)})
        print(f"[{name}] R2 {res['r2'].mean():.3f} +/- {res['r2'].std():.3f}   "
              f"MAE {res['mae'].mean():.2f} +/- {res['mae'].std():.2f} bpm\n")

    summ = pd.DataFrame(summary)
    summ.to_csv(out_dir / "summary.csv", index=False)
    _plot_pdf(per_day, "mae", out_dir / f"pdf_mae_{run_label}.png", "MAE (bpm)")
    _plot_pdf(per_day, "r2", out_dir / f"pdf_r2_{run_label}.png", "R2")
    write_latex(summ, out_dir / "results.tex", run_label)
    return summ, per_day


def _plot_pdf(per_day, metric, path, xlabel):
    """Overlay the per-day distribution of a metric for every setup."""
    from scipy.stats import gaussian_kde
    plt.figure(figsize=(8, 5))
    for name, res in per_day.items():
        v = res[metric].dropna().values
        if len(v) < 2:
            continue
        label = f"{name}  (mean {v.mean():.2f}, std {v.std():.2f})"
        try:                                        # smooth PDF via KDE
            xs = np.linspace(v.min(), v.max(), 200)
            plt.plot(xs, gaussian_kde(v)(xs), lw=2, label=label)
        except Exception:                           # fallback if KDE fails
            plt.hist(v, bins=12, density=True, alpha=0.35, label=label)
    plt.xlabel(xlabel); plt.ylabel("density")
    plt.title("Per-day distribution, leave-one-day-out")
    plt.legend(fontsize=9); plt.tight_layout()
    plt.savefig(path, dpi=140); plt.close()


# ---------------------------------------------------------------------------
# LaTeX tracker: appends a dated section to outputs/experiment/results.tex,
# so results accumulate run over run (power/HR now, ventilation later).
# ---------------------------------------------------------------------------
_PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\title{PHR model: experiment tracker}
\author{Ibrahim \c{C}i\c{c}ek}
\begin{document}
\maketitle
"""


def write_latex(summ, tex_path, run_label):
    tex_path = Path(tex_path)

    piv = {}
    for _, r in summ.iterrows():
        piv.setdefault(r["setup"], {})[r["metric"]] = r

    lines = [f"\\section*{{Run {run_label}: power/HR, leave-one-day-out (41 train, 1 test, 42 folds)}}",
             "\\begin{tabular}{lrrr}", "\\toprule",
             "Setup & \\#feat & $R^2$ (mean$\\pm$std) & MAE bpm (mean$\\pm$std) \\\\",
             "\\midrule"]
    for setup in ("A", "A+B", "A+C", "A+B+C"):
        if setup not in piv:
            continue
        r2, mae = piv[setup]["r2"], piv[setup]["mae"]
        lines.append(f"{setup} & {int(r2['n_features'])} & "
                     f"${r2['mean']:.3f}\\pm{r2['std']:.3f}$ & "
                     f"${mae['mean']:.2f}\\pm{mae['std']:.2f}$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "",
              f"\\begin{{figure}}[h]\\centering",
              f"\\includegraphics[width=0.49\\textwidth]{{pdf_mae_{run_label}.png}}",
              f"\\includegraphics[width=0.49\\textwidth]{{pdf_r2_{run_label}.png}}",
              f"\\caption{{Per-day MAE and $R^2$ distributions, {run_label}.}}",
              f"\\end{{figure}}", "\\clearpage", ""]
    block = "\n".join(lines) + "\n"

    if tex_path.exists():                            # append before \end{document}
        txt = tex_path.read_text().replace("\\end{document}", block + "\\end{document}")
    else:
        txt = _PREAMBLE + block + "\\end{document}\n"
    tex_path.write_text(txt)
    print(f"LaTeX tracker updated: {tex_path}")
