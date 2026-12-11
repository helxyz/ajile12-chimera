"""
Lock-level sensitivity analysis: does the sleep vs quiet-wake conclusion depend on the exact
"locked" cutoff (0.5)?

Relabels every window at lock levels 0.40-0.60 straight from the saved window statistics
(no recomputation needed), applies the same sleep confirmation and spike removal as
analyze_results.py, and compares block-level shares of chimera-like and incoherent windows.

Usage:  python sensitivity.py                 # every results/<subject>_windows.csv present
        python sensitivity.py sub-01 sub-02
Writes: results/sensitivity.csv, results/fig_sensitivity.png
"""
import glob
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (DEVELOPMENT, HELD_OUT, LOCK_LEVEL, LOCK_LEVELS_SENSITIVITY,
                    MIN_WINDOWS_PER_BLOCK, SLEEP_CONFIRM_Q)
from pipeline import classify

ROLE_COLOR = {"development": "#888888", "seen test": "#2a78d6", "held-out": "#eb6834"}
# figures: one colour for every participant except the development (tuning) participant
FIG_COLOR = {"development (sub-01, settings tuned)": "#888888", "test participants": "#1a6b45"}


def fig_color(s):
    return list(FIG_COLOR.values())[0] if s in DEVELOPMENT else list(FIG_COLOR.values())[1]


def role(s):
    return "development" if s in DEVELOPMENT else "held-out" if s in HELD_OUT else "seen test"


def clean(df):
    """Same sleep confirmation and spike removal as analyze_results.py."""
    blocks = df.drop_duplicates(["session", "block_start_s"])
    cut = blocks.loc[blocks.state == "quiet_wake", "delta_ratio"].quantile(SLEEP_CONFIRM_Q)
    df = df[~((df.state == "sleep") & (df.delta_ratio <= cut))]
    df = df[~df.spike.astype(bool)]
    return df[df.state.isin(["sleep", "quiet_wake"])]


def boot_diff_ci(a, b, n=2000, seed=0):
    """95% bootstrap interval for mean(a) - mean(b), resampling blocks within each state."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    d = (a[rng.integers(0, len(a), (n, len(a)))].mean(1)
         - b[rng.integers(0, len(b), (n, len(b)))].mean(1))
    return tuple(np.percentile(d, [2.5, 97.5]))


def analyze(subject):
    df = clean(pd.read_csv(f"results/{subject}_windows.csv"))
    df = df.assign(block=df.session.astype(str) + "_" + df.block_start_s.round().astype(int).astype(str))
    rows = []
    for lock in LOCK_LEVELS_SENSITIVITY:
        lab = df.apply(lambda r: classify(r, lock_level=lock), axis=1)
        d = df.assign(chimera=(lab == "chimera-like"), incoherent=(lab == "incoherent"))
        b = d.groupby(["block", "state"]).agg(n=("window", "size"), chimera_like=("chimera", "mean"),
                                              incoherent=("incoherent", "mean")).reset_index()
        b = b[b.n >= MIN_WINDOWS_PER_BLOCK]
        for m in ["chimera_like", "incoherent"]:
            s, w = b.loc[b.state == "sleep", m], b.loc[b.state == "quiet_wake", m]
            lo, hi = boot_diff_ci(s, w)
            rows.append(dict(subject=subject, role=role(subject), lock_level=lock, metric=m,
                             sleep_median=s.median(), wake_median=w.median(),
                             sleep_mean=s.mean(), wake_mean=w.mean(),
                             diff_mean=s.mean() - w.mean(), diff_ci_lo=lo, diff_ci_hi=hi,
                             p=mannwhitneyu(s, w).pvalue,
                             n_sleep=len(s), n_wake=len(w)))
    return rows


def main(subjects):
    rows = [r for s in subjects for r in analyze(s)]
    out = pd.DataFrame(rows)
    out.to_csv("results/sensitivity.csv", index=False)
    print(out.round(3).to_string(index=False))

    # excluded participants (from group_analysis.py) are left out of the figure, not the CSV
    excl = set()
    if os.path.exists("results/group_participants.csv"):
        g = pd.read_csv("results/group_participants.csv").fillna({"excluded": ""})
        excl = set(g.loc[g.excluded != "", "subject"])
    shown = [s for s in subjects if s not in excl]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    titles = {"chimera_like": "Chimera-like windows", "incoherent": "Incoherent windows"}
    for ax, m in zip(axes, ["chimera_like", "incoherent"]):
        dm = out[(out.metric == m) & out.subject.isin(shown)]
        ends = []
        for s in shown:
            d = dm[dm.subject == s].sort_values("lock_level")
            ax.plot(d.lock_level, d.diff_mean, marker="o", markersize=6, linewidth=2,
                    color=fig_color(s), alpha=0.9)
            sig = d[d.p < 0.05]
            ax.scatter(sig.lock_level, sig.diff_mean, s=95, facecolors="none",
                       edgecolors="#333333", linewidths=1.1, zorder=3)
            ends.append((d.diff_mean.iloc[-1], s))
        # direct labels at the right end, spread apart so they never overlap
        ends.sort()
        span = dm.diff_mean.max() - dm.diff_mean.min()
        gap = 0.075 * span
        ys, last = [], -np.inf
        for y, _ in ends:
            last = max(y, last + gap)
            ys.append(last)
        shift = (ys[-1] - ends[-1][0]) / 2 if ys else 0          # centre the label stack
        x_end = max(LOCK_LEVELS_SENSITIVITY)
        for (y, s), y_lab in zip(ends, ys):
            ax.annotate(s, (x_end, y), xytext=(x_end + 0.015, y_lab - shift), fontsize=8.5,
                        va="center", color="#333333",
                        arrowprops=dict(arrowstyle="-", color="#bbbbbb", linewidth=0.8))
        ax.axhline(0, color="#999999", linewidth=1)
        ax.axvline(LOCK_LEVEL, color="#999999", linestyle="--", linewidth=1)
        ax.text(LOCK_LEVEL + 0.003, ax.get_ylim()[1], "frozen", fontsize=8.5, color="#666666", va="top")
        ax.set_xlabel('Lock level ("locked" cutoff)')
        ax.set_ylabel("Sleep − quiet wake\n(mean share per block)")
        ax.set_title(titles[m], fontsize=11)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5")
        ax.set_axisbelow(True)
        ax.set_xlim(min(LOCK_LEVELS_SENSITIVITY) - 0.02, max(LOCK_LEVELS_SENSITIVITY) + 0.075)
        ax.set_xticks(LOCK_LEVELS_SENSITIVITY)   # no tick in the label margin
    for r, c in FIG_COLOR.items():
        axes[0].plot([], [], color=c, linewidth=2, label=r)
    axes[0].scatter([], [], s=95, facecolors="none", edgecolors="#333333", label="p < 0.05")
    fig.legend(frameon=False, fontsize=9, loc="outside lower center", ncol=3)
    note = f" (excluded: {', '.join(sorted(excl))})" if excl else ""
    fig.suptitle("Sensitivity of the sleep vs quiet-wake difference to the lock level" + note, fontsize=11)
    plt.savefig("results/fig_sensitivity.png", dpi=150)


if __name__ == "__main__":
    subs = sys.argv[1:] or sorted(os.path.basename(f).split("_")[0]
                                  for f in glob.glob("results/*_windows.csv"))
    main(subs)
