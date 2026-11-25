"""
Summarise robustness checks across participants.

Reads results/<subject>_robustness.csv for every participant present. For each:
  1. Confirm sleep blocks with the same delta-ratio rule as the main analysis (cutoff taken from
     results/<subject>_windows.csv when available, so it matches the main run exactly).
  2. Drop spike-flagged windows.
  3. H1, time-shift null: per block, share of windows labeled chimera-like in the real data vs in
     its time-shift surrogates. One-sided Wilcoxon signed-rank test across blocks (real > surrogate).
  4. wPLI: does the sleep vs quiet-wake difference in local coherence (and patch size beyond its
     spatial-permutation cutoff) point the same way as with PLV? Mann-Whitney on block means.

Usage:  python robustness_summary.py
Writes: results/robustness_summary.csv, results/robustness_summary.txt, results/fig_robustness.png
"""
import glob
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MIN_WINDOWS_PER_BLOCK, SLEEP_CONFIRM_Q

COLORS = {"sleep": "#2a78d6", "quiet_wake": "#eb6834"}


def sleep_cutoff(subject, rob):
    f = f"results/{subject}_windows.csv"
    if os.path.exists(f):
        w = pd.read_csv(f, usecols=["state", "block_start_s", "session", "delta_ratio"])
        b = w.drop_duplicates(["session", "block_start_s"])
        return b.loc[b.state == "quiet_wake", "delta_ratio"].quantile(SLEEP_CONFIRM_Q), "main run"
    b = rob.drop_duplicates(["session", "block_start_s"])
    return b.loc[b.state == "quiet_wake", "delta_ratio"].quantile(SLEEP_CONFIRM_Q), "this run"


def per_block(rob):
    rob = rob.assign(block=rob.session.astype(str) + "_" + rob.block_start_s.round().astype(int).astype(str))
    g = rob.groupby(["block", "state", "kind"]).agg(
        n=("window", "size"), chimera=("label", lambda s: (s == "chimera-like").mean()),
        coherence=("mean", "mean"), cluster_excess=("cluster_excess", "mean")).reset_index()
    real_n = g[g.kind == "real_plv"].set_index("block").n
    g = g[g.block.map(real_n) >= MIN_WINDOWS_PER_BLOCK]
    return g.pivot_table(index=["block", "state"], columns="kind",
                         values=["chimera", "coherence", "cluster_excess"]).reset_index()


def main():
    files = sorted(glob.glob("results/*_robustness.csv"))
    rows, lines, tables = [], [], {}
    for f in files:
        subject = os.path.basename(f).split("_")[0]
        rob = pd.read_csv(f)
        cut, src = sleep_cutoff(subject, rob)
        bad = (rob.state == "sleep") & (rob.delta_ratio <= cut)
        rob = rob[~bad & ~rob.spike.astype(bool)]
        t = per_block(rob)
        tables[subject] = t
        real, surr = t[("chimera", "real_plv")], t[("chimera", "surrogate_plv")]
        p_h1 = wilcoxon(real, surr, alternative="greater").pvalue if np.any(real != surr) else 1.0
        r = dict(subject=subject, sleep_cutoff=round(cut, 3), cutoff_from=src,
                 n_sleep=int((t.state == "sleep").sum()), n_wake=int((t.state == "quiet_wake").sum()),
                 chimera_real=real.mean(), chimera_surrogate=surr.mean(), p_real_gt_surrogate=p_h1)
        for meas, kind in [("coherence", "real_plv"), ("coherence", "real_wpli"),
                           ("cluster_excess", "real_plv"), ("cluster_excess", "real_wpli")]:
            s = t.loc[t.state == "sleep", (meas, kind)]; w = t.loc[t.state == "quiet_wake", (meas, kind)]
            r[f"{meas}_{kind}_sleep_minus_wake"] = s.median() - w.median()
            r[f"{meas}_{kind}_p"] = mannwhitneyu(s, w).pvalue if len(s) > 1 and len(w) > 1 else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv("results/robustness_summary.csv", index=False)
    for r in rows:
        lines.append(
            f"{r['subject']}: {r['n_sleep']} sleep / {r['n_wake']} quiet-wake blocks "
            f"(sleep cutoff {r['sleep_cutoff']} from {r['cutoff_from']})\n"
            f"  H1 time-shift null: chimera-like {r['chimera_real']:.3f} real vs {r['chimera_surrogate']:.3f} "
            f"surrogate, one-sided p = {r['p_real_gt_surrogate']:.3g}\n"
            f"  sleep - wake coherence: PLV {r['coherence_real_plv_sleep_minus_wake']:+.3f} "
            f"(p={r['coherence_real_plv_p']:.3g}) | wPLI {r['coherence_real_wpli_sleep_minus_wake']:+.3f} "
            f"(p={r['coherence_real_wpli_p']:.3g})\n"
            f"  sleep - wake patch size beyond cutoff: PLV {r['cluster_excess_real_plv_sleep_minus_wake']:+.2f} "
            f"| wPLI {r['cluster_excess_real_wpli_sleep_minus_wake']:+.2f}")
    open("results/robustness_summary.txt", "w").write("\n".join(lines))
    print("\n".join(lines))

    # figure: left = real vs surrogate chimera share per participant; right = wPLI coherence by state
    if not tables:
        return
    subs = list(tables)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    ax = axes[0]
    for i, s in enumerate(subs):
        t = tables[s]
        for st, dx in [("sleep", -0.12), ("quiet_wake", 0.12)]:
            d = t[t.state == st]
            for a, b in zip(d[("chimera", "surrogate_plv")], d[("chimera", "real_plv")]):
                ax.plot([i + dx - 0.05, i + dx + 0.05], [a, b], color=COLORS[st], alpha=0.35, linewidth=1)
            ax.scatter([i + dx + 0.05] * len(d), d[("chimera", "real_plv")], s=12, color=COLORS[st])
    ax.set_xticks(range(len(subs)), subs)
    ax.set_ylabel("Share of windows labeled chimera-like")
    ax.set_title("H1: each line = one block, surrogate (left end) → real (dot)", fontsize=10)
    ax.scatter([], [], color=COLORS["sleep"], label="Sleep"); ax.scatter([], [], color=COLORS["quiet_wake"], label="Quiet wake")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    for i, s in enumerate(subs):
        t = tables[s]
        for st, dx in [("sleep", -0.15), ("quiet_wake", 0.15)]:
            v = t.loc[t.state == st, ("coherence", "real_wpli")].to_numpy()
            ax.scatter(i + dx + np.random.default_rng(0).uniform(-0.05, 0.05, len(v)), v, s=12,
                       color=COLORS[st], alpha=0.7)
            ax.hlines(np.median(v), i + dx - 0.1, i + dx + 0.1, color="#333333", linewidth=2)
    ax.set_xticks(range(len(subs)), subs)
    ax.set_ylabel("Mean local wPLI (block)")
    ax.set_title("wPLI: local coherence without zero-lag coupling", fontsize=10)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#e5e5e5"); a.set_axisbelow(True)
    plt.savefig("results/fig_robustness.png", dpi=150)


if __name__ == "__main__":
    main()
