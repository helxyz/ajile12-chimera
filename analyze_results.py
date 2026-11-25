"""
Summarise one participant's results: confirmed sleep vs quiet wake, at the level of blocks.

Steps
  1. Confirm sleep: keep "sleep" blocks whose delta-power ratio is above the 95th percentile
     of quiet-wake blocks (the label "Sleep/rest" also covers resting while awake).
  2. Drop windows flagged for interictal spikes.
  3. Fixed-pattern control: some electrodes are always more coherent than others (anatomy,
     contact quality). Subtract each electrode's average coherence for that day, then ask
     whether the *residual* map still has a contiguous patch (dynamic patch).
  4. Compare states block by block (windows in one 2-min block are not independent):
     Mann-Whitney U test on per-block fractions.

Usage:  python analyze_results.py sub-01
Reads results/<subject>_windows.csv and results/<subject>_maps.npz,
writes results/<subject>_blocks.csv, results/<subject>_summary.txt, results/<subject>_fig_states.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from config import K_NEIGHBORS, MIN_WINDOWS_PER_BLOCK, SLEEP_CONFIRM_Q
from pipeline import knn_neighbors, largest_cluster, otsu_threshold

COLORS = {"sleep": "#2a78d6", "quiet_wake": "#eb6834", "talk_wake": "#1baf7a"}
NAMES = {"sleep": "Sleep (confirmed)", "quiet_wake": "Quiet wake", "talk_wake": "Talking / eating"}


def dynamic_patch_p(resid, nb, rng, n_perm=100):
    """p-value: is the largest above-split cluster of the residual map bigger than by chance?"""
    thr = otsu_threshold(resid)
    obs = largest_cluster(resid, nb, thr)
    null = np.array([largest_cluster(rng.permutation(resid), nb, thr) for _ in range(n_perm)])
    return (1 + np.sum(null >= obs)) / (1 + n_perm)


def main(subject):
    df = pd.read_csv(f"results/{subject}_windows.csv")
    maps = np.load(f"results/{subject}_maps.npz")
    df["key"] = [f"ses{s}_{int(b)}_{st}" for s, b, st in zip(df.session, df.block_start_s, df.state)]

    # 1. confirm sleep with delta power
    blocks = df.groupby("key").agg(state=("state", "first"), session=("session", "first"),
                                   delta=("delta_ratio", "first")).reset_index()
    cut = blocks.loc[blocks.state == "quiet_wake", "delta"].quantile(SLEEP_CONFIRM_Q)
    unconfirmed = blocks.loc[(blocks.state == "sleep") & (blocks.delta <= cut), "key"]
    df = df[~df.key.isin(unconfirmed)]

    # 2. drop spike windows
    n_before = len(df)
    df = df[~df.spike]

    # 3. fixed-pattern control: residual maps relative to each day's electrode average
    rng = np.random.default_rng(0)
    df = df.copy()
    df["dyn_p"] = np.nan
    for ses in sorted(df.session.unique()):
        nb = knn_neighbors(maps[f"ses{ses}_xyz"], k=K_NEIGHBORS)
        d = df[df.session == ses]
        stack = {k: maps[k] for k in d.key.unique()}
        baseline = np.nanmean(np.concatenate([stack[k][d.loc[d.key == k, "window"]] for k in stack]), axis=0)
        for idx, row in d.iterrows():
            resid = stack[row.key][row.window] - baseline
            df.at[idx, "dyn_p"] = dynamic_patch_p(np.nan_to_num(resid), nb, rng)
        print(f"  session {ses}: residual maps done")
    df["dyn_patch"] = df.dyn_p < 0.05

    # 4. block-level summary and tests
    per_block = df.groupby("key").agg(
        state=("state", "first"), session=("session", "first"), delta=("delta_ratio", "first"),
        n_windows=("window", "size"), mean_coherence=("mean", "mean"),
        chimera_like=("label", lambda s: (s == "chimera-like").mean()),
        incoherent=("label", lambda s: (s == "incoherent").mean()),
        dynamic_patch=("dyn_patch", "mean")).reset_index()
    per_block = per_block[per_block.n_windows >= MIN_WINDOWS_PER_BLOCK]
    per_block.to_csv(f"results/{subject}_blocks.csv", index=False)

    lines = [f"{subject}: {len(unconfirmed)} sleep blocks dropped (delta ratio <= {cut:.2f}); "
             f"{n_before - len(df)} of {n_before} windows dropped for spikes",
             "blocks per state: " + str(per_block.state.value_counts().to_dict()), ""]
    metrics = ["mean_coherence", "chimera_like", "incoherent", "dynamic_patch"]
    for m in metrics:
        s = per_block.loc[per_block.state == "sleep", m]
        w = per_block.loc[per_block.state == "quiet_wake", m]
        u, p = mannwhitneyu(s, w)
        lines.append(f"{m:15s} sleep median {s.median():.3f} | quiet wake median {w.median():.3f} | "
                     f"Mann-Whitney p = {p:.3g}")
    lines.append("\n(dynamic_patch = share of windows whose residual map has a contiguous patch, p<0.05; "
                 "about 0.05 expected by chance)")
    open(f"results/{subject}_summary.txt", "w").write("\n".join(lines))
    print("\n".join(lines))

    # figure: one panel per metric, blocks as dots
    titles = {"mean_coherence": "Mean local coherence", "chimera_like": "Chimera-like windows (share)",
              "incoherent": "Incoherent windows (share)", "dynamic_patch": "Dynamic patch beyond fixed pattern (share)"}
    states = [s for s in ["sleep", "quiet_wake", "talk_wake"] if s in per_block.state.values]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), constrained_layout=True)
    for ax, m in zip(axes, metrics):
        for i, st in enumerate(states):
            v = per_block.loc[per_block.state == st, m].to_numpy()
            x = i + rng.uniform(-0.15, 0.15, len(v))
            ax.scatter(x, v, s=14, color=COLORS[st], alpha=0.7, linewidths=0)
            ax.hlines(np.median(v), i - 0.3, i + 0.3, color="#333333", linewidth=2)
        if m == "dynamic_patch":
            ax.axhline(0.05, color="#999999", linestyle="--", linewidth=1)
            ax.text(len(states) - 0.5, 0.055, "chance", color="#666666", fontsize=8, ha="right")
        ax.set_xticks(range(len(states)), [NAMES[s] for s in states], fontsize=8)
        ax.set_title(titles[m], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"{subject}: each dot is one 2-min block, line = median", fontsize=11)
    plt.savefig(f"results/{subject}_fig_states.png", dpi=150)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sub-01")
