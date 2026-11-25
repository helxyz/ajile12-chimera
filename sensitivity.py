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


def role(s):
    return "development" if s in DEVELOPMENT else "held-out" if s in HELD_OUT else "seen test"


def clean(df):
    """Same sleep confirmation and spike removal as analyze_results.py."""
    blocks = df.drop_duplicates(["session", "block_start_s"])
    cut = blocks.loc[blocks.state == "quiet_wake", "delta_ratio"].quantile(SLEEP_CONFIRM_Q)
    df = df[~((df.state == "sleep") & (df.delta_ratio <= cut))]
    df = df[~df.spike.astype(bool)]
    return df[df.state.isin(["sleep", "quiet_wake"])]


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
            rows.append(dict(subject=subject, role=role(subject), lock_level=lock, metric=m,
                             sleep_median=s.median(), wake_median=w.median(),
                             sleep_mean=s.mean(), wake_mean=w.mean(),
                             diff_mean=s.mean() - w.mean(), p=mannwhitneyu(s, w).pvalue,
                             n_sleep=len(s), n_wake=len(w)))
    return rows


def main(subjects):
    rows = [r for s in subjects for r in analyze(s)]
    out = pd.DataFrame(rows)
    out.to_csv("results/sensitivity.csv", index=False)
    print(out.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    titles = {"chimera_like": "Chimera-like windows", "incoherent": "Incoherent windows"}
    for ax, m in zip(axes, ["chimera_like", "incoherent"]):
        for s in subjects:
            d = out[(out.subject == s) & (out.metric == m)]
            ax.plot(d.lock_level, d.diff_mean, marker="o", markersize=8, linewidth=2,
                    color=ROLE_COLOR[role(s)], alpha=0.9)
            sig = d[d.p < 0.05]
            ax.scatter(sig.lock_level, sig.diff_mean, s=110, facecolors="none",
                       edgecolors="#333333", linewidths=1.2, zorder=3)
            ax.annotate(s, (d.lock_level.iloc[-1], d.diff_mean.iloc[-1]), xytext=(6, 0),
                        textcoords="offset points", fontsize=8, va="center", color="#333333")
        ax.axhline(0, color="#999999", linewidth=1)
        ax.axvline(LOCK_LEVEL, color="#999999", linestyle="--", linewidth=1)
        ax.text(LOCK_LEVEL, ax.get_ylim()[1], " frozen", fontsize=8, color="#666666", va="top")
        ax.set_xlabel("Lock level (\"locked\" cutoff)")
        ax.set_ylabel("Sleep − quiet wake\n(mean share per block)")
        ax.set_title(titles[m], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5")
        ax.set_xlim(min(LOCK_LEVELS_SENSITIVITY) - 0.02, max(LOCK_LEVELS_SENSITIVITY) + 0.06)
    for r, c in ROLE_COLOR.items():
        axes[0].plot([], [], color=c, linewidth=2, label=r)
    axes[0].scatter([], [], s=110, facecolors="none", edgecolors="#333333", label="p < 0.05")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Sensitivity of the sleep vs quiet-wake difference to the lock level", fontsize=11)
    plt.savefig("results/fig_sensitivity.png", dpi=150)


if __name__ == "__main__":
    subs = sys.argv[1:] or sorted(os.path.basename(f).split("_")[0]
                                  for f in glob.glob("results/*_windows.csv"))
    main(subs)
