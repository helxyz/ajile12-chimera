"""
Slide-ready figures from saved results (no raw data needed; runs in seconds).

  results/talk_h1.png           H1: share of chimera-like windows, real vs time-shift surrogate
  results/talk_coupling.png     sleep - quiet wake: PLV vs wPLI, per participant (95% bootstrap CI)
  results/talk_sensitivity.png  chimera-like sleep - wake difference across lock levels

Colors: grey = development participant (settings tuned on it), blue = all other participants. Hollow markers = excluded by the a priori rules.
Usage:  python make_talk_figures.py
"""
import glob
import os

import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import LOCK_LEVEL
from robustness_summary import per_block, sleep_cutoff
from sensitivity import FIG_COLOR, fig_color

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def excluded_set():
    f = "results/group_participants.csv"
    if not os.path.exists(f):
        return set()
    g = pd.read_csv(f).fillna({"excluded": ""})
    return set(g.loc[g.excluded != "", "subject"])


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def boot_diff_ci(a, b, n=2000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return np.percentile(d, [2.5, 97.5])


def marker(ax, x, y, c, hollow, s=70):
    ax.scatter([x], [y], s=s, color="white" if hollow else c, edgecolors=c, linewidths=1.8, zorder=3)


def load_robustness():
    out = {}
    for f in sorted(glob.glob("results/*_robustness.csv")):
        s = os.path.basename(f).split("_")[0]
        rob = pd.read_csv(f)
        cut, _ = sleep_cutoff(s, rob)
        rob = rob[~((rob.state == "sleep") & (rob.delta_ratio <= cut)) & ~rob.spike.astype(bool)]
        out[s] = per_block(rob)
    return out


def fig_h1(tables, excl):
    subs = list(tables)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for i, s in enumerate(subs):
        t = tables[s]
        real, surr = t[("chimera", "real_plv")].to_numpy(), t[("chimera", "surrogate_plv")].to_numpy()
        c, h = fig_color(s), s in excl
        lo, hi = boot_ci(real)
        ax.plot([i, i], [lo, hi], color=c, linewidth=2)
        marker(ax, i, real.mean(), c, h)
        ax.scatter([i + 0.25], [surr.mean()], s=40, marker="x", color="#555555", zorder=3)
    ax.set_xticks(range(len(subs)), [f"{s}\n(excl.)" if s in excl else s for s in subs])
    ax.set_ylabel("Share of windows labeled\nchimera-like (mean, 95% CI)")
    ax.set_ylim(bottom=-0.01)
    ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
    for r, c in FIG_COLOR.items():
        ax.scatter([], [], s=70, color=c, label=r)
    ax.scatter([], [], s=70, color="white", edgecolors="#888888", linewidths=1.8, label="excluded")
    ax.scatter([], [], s=40, marker="x", color="#555555", label="time-shift surrogate")
    fig.legend(frameon=False, fontsize=9, loc="outside lower center", ncol=5)
    ax.set_title("H1: chimera-like patterns need real coordination between channels", fontsize=11)
    plt.savefig("results/talk_h1.png", dpi=200)


def fig_coupling(tables, excl):
    subs = list(tables)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
    for ax, kind, title in [(axes[0], "real_plv", "PLV (includes zero-lag coupling)"),
                            (axes[1], "real_wpli", "wPLI (zero-lag coupling removed)")]:
        for i, s in enumerate(subs):
            t = tables[s]
            sv = t.loc[t.state == "sleep", ("coherence", kind)]
            wv = t.loc[t.state == "quiet_wake", ("coherence", kind)]
            c, h = fig_color(s), s in excl
            lo, hi = boot_diff_ci(sv, wv)
            ax.plot([lo, hi], [i, i], color=c, linewidth=2)
            marker(ax, sv.mean() - wv.mean(), i, c, h)
        ax.axvline(0, color="#999999", linewidth=1)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Sleep − quiet wake (mean, 95% CI)")
        ax.grid(axis="x", color="#e5e5e5"); ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(subs)), [f"{s} (excl.)" if s in excl else s for s in subs])
    axes[0].invert_yaxis()
    for r, c in FIG_COLOR.items():
        axes[1].plot([], [], color=c, linewidth=2, label=r)
    axes[1].scatter([], [], s=70, color="white", edgecolors="#888888", linewidths=1.8, label="excluded")
    fig.legend(frameon=False, fontsize=9, loc="outside lower center", ncol=4)
    fig.suptitle("Local delta coupling is higher in sleep once zero-lag coupling is removed", fontsize=12)
    plt.savefig("results/talk_coupling.png", dpi=200)


def fig_sensitivity(excl):
    d = pd.read_csv("results/sensitivity.csv")
    d = d[(d.metric == "chimera_like") & ~d.subject.isin(excl)]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    ends = []
    for s, g in d.groupby("subject"):
        g = g.sort_values("lock_level")
        c = fig_color(s)
        ax.plot(g.lock_level, g.diff_mean, marker="o", markersize=7, linewidth=2, color=c)
        sig = g[g.p < 0.05]
        ax.scatter(sig.lock_level, sig.diff_mean, s=120, facecolors="none", edgecolors="#333333",
                   linewidths=1.2, zorder=3)
        ends.append([g.diff_mean.iloc[-1], s])
    # direct labels, nudged apart so they don't overlap
    ends.sort()
    span = d.diff_mean.max() - d.diff_mean.min()
    gap = 0.07 * span
    labs = []
    last = -np.inf
    for y, s in ends:
        last = max(y, last + gap)
        labs.append(last)
    shift = max(0, labs[-1] - d.diff_mean.max()) / 2 if labs else 0
    last = -np.inf
    for (y, s), y0 in zip(ends, labs):
        y_lab = y0 - shift
        ax.annotate(s, (d.lock_level.max(), y), xytext=(d.lock_level.max() + 0.012, y_lab),
                    fontsize=9, va="center", color="#333333",
                    arrowprops=dict(arrowstyle="-", color="#bbbbbb", linewidth=0.8))
    ax.axhline(0, color="#999999", linewidth=1)
    ax.axvline(LOCK_LEVEL, color="#999999", linestyle="--", linewidth=1)
    ax.text(LOCK_LEVEL + 0.003, ax.get_ylim()[1], "frozen", fontsize=9, color="#666666", va="top")
    ax.set_xlim(d.lock_level.min() - 0.02, d.lock_level.max() + 0.07)
    ax.set_xticks(sorted(d.lock_level.unique()))
    ax.set_xlabel('Lock level ("locked" cutoff)')
    ax.set_ylabel("Chimera-like share, sleep − quiet wake")
    ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
    for r, c in FIG_COLOR.items():
        ax.plot([], [], color=c, linewidth=2, label=r)
    ax.scatter([], [], s=120, facecolors="none", edgecolors="#333333", label="p < 0.05")
    fig.legend(frameon=False, fontsize=9, loc="outside lower center", ncol=4)
    ax.set_title("No participant changes direction across lock levels (excluded participants omitted)",
                 fontsize=10)
    plt.savefig("results/talk_sensitivity.png", dpi=200)


if __name__ == "__main__":
    excl = excluded_set()
    tables = load_robustness()
    if tables:
        fig_h1(tables, excl)
        fig_coupling(tables, excl)
    if os.path.exists("results/sensitivity.csv"):
        fig_sensitivity(excl)
    print("wrote results/talk_h1.png, results/talk_coupling.png, results/talk_sensitivity.png")
