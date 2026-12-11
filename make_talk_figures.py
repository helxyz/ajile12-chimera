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
import matplotlib.ticker
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import DEVELOPMENT, LOCK_LEVEL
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
    pvals = {}
    if os.path.exists("results/robustness_summary.csv"):
        rs = pd.read_csv("results/robustness_summary.csv")
        pvals = dict(zip(rs.subject, rs.p_real_gt_surrogate))
    fig, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
    for i, s in enumerate(subs):
        t = tables[s]
        real, surr = t[("chimera", "real_plv")].to_numpy(), t[("chimera", "surrogate_plv")].to_numpy()
        c, h = fig_color(s), s in excl
        lo, hi = boot_ci(real)
        ax.plot([i, i], [max(lo, 0), hi], color=c, linewidth=2)
        marker(ax, i, real.mean(), c, h)
        ax.scatter([i + 0.25], [surr.mean()], s=40, marker="x", color="#555555", zorder=3)
        p = pvals.get(s, np.nan)
        ptxt = "" if not np.isfinite(p) or real.mean() == 0 else (
            "p < 0.001" if p < 0.001 else f"p = {p:.2g}")
        ax.annotate(f"{real.mean():.1%}" + (f"\n{ptxt}" if ptxt else ""), (i, max(hi, real.mean())),
                    xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=9,
                    color="#333333")
    # symlog: linear below 0.1%, logarithmic above, so 0.2% and 14% are both visible and 0 still exists
    ax.set_yscale("symlog", linthresh=0.001, linscale=0.4)
    ax.set_ylim(-0.0002, 0.6)
    ax.set_yticks([0, 0.001, 0.01, 0.1], ["0", "0.1%", "1%", "10%"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks(range(len(subs)), [f"{s}\n(excl.)" if s in excl else s for s in subs])
    ax.set_ylabel("Windows labeled chimera-like\n(mean, 95% CI; log scale)")
    ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
    for r, c in FIG_COLOR.items():
        ax.scatter([], [], s=70, color=c, label=r)
    ax.scatter([], [], s=70, color="white", edgecolors="#888888", linewidths=1.8, label="excluded")
    ax.scatter([], [], s=40, marker="x", color="#555555", label="time-shift surrogate")
    fig.legend(frameon=False, fontsize=9, loc="outside lower center", ncol=5)
    ax.set_title("H1: chimera-like patterns need real coordination between channels\n"
                 "(labels: real share, one-sided p vs surrogate)", fontsize=11)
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
    """One small panel per participant (shared y-axis): sleep - wake difference in chimera-like
    share at each lock level, with 95% bootstrap intervals over blocks.
    Filled marker = Mann-Whitney p < 0.05 (rank test); the interval is for the mean difference."""
    d = pd.read_csv("results/sensitivity.csv")
    d = d[(d.metric == "chimera_like") & ~d.subject.isin(excl)]
    if "diff_ci_lo" not in d:
        raise SystemExit("results/sensitivity.csv has no intervals: rerun `python sensitivity.py` first")
    subs = sorted(d.subject.unique(), key=lambda s: (s not in DEVELOPMENT, s))   # sub-01 first
    ncol = 3
    nrow = int(np.ceil(len(subs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 2.6 * nrow + 0.6), sharex=True, sharey=True,
                             constrained_layout=True, squeeze=False)
    levels = sorted(d.lock_level.unique())
    for ax, s in zip(axes.flat, subs):
        g = d[d.subject == s].sort_values("lock_level")
        c = fig_color(s)
        ax.axhline(0, color="#999999", linewidth=1)
        ax.axvline(LOCK_LEVEL, color="#bbbbbb", linestyle="--", linewidth=1)
        ax.vlines(g.lock_level, g.diff_ci_lo, g.diff_ci_hi, color=c, linewidth=1.6, alpha=0.45)
        ax.plot(g.lock_level, g.diff_mean, color=c, linewidth=2)
        sig = (g.p < 0.05).to_numpy()
        ax.scatter(g.lock_level[sig], g.diff_mean[sig], s=46, color=c, zorder=3)
        ax.scatter(g.lock_level[~sig], g.diff_mean[~sig], s=46, color="white", edgecolors=c,
                   linewidths=1.6, zorder=3)
        ax.set_title(s + (" (development)" if s in DEVELOPMENT else ""), fontsize=10, color="#333333")
        ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
        ax.set_xticks(levels, [f"{v:.2f}" for v in levels], fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
    for ax in axes.flat[len(subs):]:
        ax.set_visible(False)
    axes[0, 0].text(LOCK_LEVEL + 0.004, axes[0, 0].get_ylim()[1], "frozen", fontsize=8,
                    color="#888888", va="top")
    for ax in axes[-1]:
        ax.set_xlabel('Lock level ("locked" cutoff)', fontsize=9)
    fig.supylabel("Chimera-like share, sleep − quiet wake\n(mean, 95% CI over blocks)", fontsize=10)
    g = "#1a6b45"
    handles = [plt.Line2D([], [], marker="o", color=g, linestyle="", markersize=7, label="p < 0.05"),
               plt.Line2D([], [], marker="o", color=g, markerfacecolor="white", linestyle="",
                          markersize=7, label="p ≥ 0.05"),
               plt.Line2D([], [], color=g, alpha=0.45, linewidth=1.6, label="95% CI"),
               plt.Line2D([], [], color="#888888", linewidth=2, label="grey = development participant")]
    fig.legend(handles=handles, frameon=False, fontsize=9, loc="outside lower center", ncol=4)
    fig.suptitle("Each participant keeps the same direction at every lock level "
                 "(excluded participants omitted)", fontsize=11)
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
