"""
Example coherence maps from real data: what chimera-like, mixed and incoherent windows look like.

Reads results/<subject>_windows.csv and results/<subject>_maps.npz (no raw data needed).
Each panel is one 4-s window from quiet wake, drawn on the grid's real electrode layout
(3-D positions flattened onto the grid's own plane). Colour = local phase-locking value with the
4 nearest neighbours, on the same 0-1 scale as positive_control.png. Electrodes in the largest
coherent patch are ringed in black. The last panel shows the spatial-permutation test for the
chimera-like example: how big the largest patch is when the same values are shuffled across
electrodes.

Windows are chosen by a fixed rule, not by eye: among spike-free quiet-wake windows with a given
label, the one closest to that label's median on mean coherence, share of coherent electrodes and
patch size.

Usage:  python make_example_maps.py            (default sub-01)
        python make_example_maps.py sub-02
Writes: results/fig_example_maps.png
"""
import sys
from collections import deque

import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import K_NEIGHBORS, LOCK_LEVEL, N_PERM
from pipeline import knn_neighbors, largest_cluster, otsu_threshold

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
LABELS = [("chimera-like", "Chimera-like"), ("mixed", "Mixed"), ("incoherent", "Incoherent")]


def cluster_members(cmap, neighbors, threshold):
    """Electrode indices of the largest connected set above threshold."""
    above = cmap > threshold
    seen = np.zeros(len(cmap), bool)
    best = []
    for start in np.flatnonzero(above):
        if seen[start]:
            continue
        members, queue = [], deque([start])
        seen[start] = True
        while queue:
            j = queue.popleft()
            members.append(j)
            for k in neighbors[j]:
                if above[k] and not seen[k]:
                    seen[k] = True
                    queue.append(k)
        if len(members) > len(best):
            best = members
    return np.array(best, int)


def flatten(xyz):
    """Project curved-grid electrode positions onto their best-fitting plane (mm)."""
    c = xyz - xyz.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return c @ vt[:2].T


def pick_typical(w, label):
    d = w[w.label == label]
    if d.empty:
        return None
    cols = ["mean", "frac_coherent", "cluster"]
    z = (d[cols] - d[cols].median()) / (d[cols].std() + 1e-9)
    return d.loc[(z ** 2).sum(axis=1).idxmin()]


def main(subject):
    w = pd.read_csv(f"results/{subject}_windows.csv")
    maps = np.load(f"results/{subject}_maps.npz")
    w = w[(w.state == "quiet_wake") & ~w.spike.astype(bool)].copy()
    w["key"] = ("ses" + w.session.astype(str) + "_" + w.block_start_s.astype(int).astype(str)
                + "_" + w.state)
    w = w[w.key.isin(maps.files)]

    fig = plt.figure(figsize=(15, 5), constrained_layout=True)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.8])
    chimera_example = None
    for i, (lab, title) in enumerate(LABELS):
        ax = fig.add_subplot(gs[0, i])
        row = pick_typical(w, lab)
        if row is None:
            ax.text(0.5, 0.5, f"no {lab} windows", ha="center", transform=ax.transAxes)
            ax.axis("off"); continue
        cmap = maps[row.key][int(row.window)]
        xyz = maps[f"ses{int(row.session)}_xyz"]
        nb = knn_neighbors(xyz, k=K_NEIGHBORS)
        p2 = flatten(xyz)
        thr = otsu_threshold(cmap)
        patch = cluster_members(cmap, nb, thr)
        # neighbour links (faint), electrodes, patch outline
        for j, nbs in enumerate(nb):
            for k in nbs:
                if k > j:
                    ax.plot(p2[[j, k], 0], p2[[j, k], 1], color="#dddddd", linewidth=0.7, zorder=1)
        sc = ax.scatter(p2[:, 0], p2[:, 1], c=cmap, cmap="viridis", vmin=0, vmax=1, s=150,
                        edgecolors="white", linewidths=0.6, zorder=2)
        if lab != "incoherent":
            ax.scatter(p2[patch, 0], p2[patch, 1], s=230, facecolors="none", edgecolors="black",
                       linewidths=1.6, zorder=3)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.spines[["left", "bottom"]].set_visible(False)
        locked = row.high_mean >= LOCK_LEVEL
        beats = row.cluster > row.cutoff
        line2 = (f"upper group {row.high_mean:.2f} "
                 + (f"≥ {LOCK_LEVEL}: locked" if locked else f"< {LOCK_LEVEL}: not locked"))
        line3 = f"{row.frac_coherent:.0%} of electrodes in upper group"
        line4 = (f"patch {int(row.cluster)} " + ("> " if beats else "≤ ")
                 + f"shuffle 95th pct ({row.cutoff:.0f})")
        ax.set_title(f"{title}\n{line2}\n{line3}\n{line4}", fontsize=9.5)
        if lab == "chimera-like":
            chimera_example = (cmap, nb, thr, len(patch), row.cutoff)
    fig.colorbar(sc, ax=fig.axes, location="left", shrink=0.75, pad=0.02,
                 label="Local phase-locking value (4 nearest neighbours)")

    # spatial-permutation test for the chimera-like example
    ax = fig.add_subplot(gs[0, 3])
    if chimera_example is not None:
        cmap, nb, thr, obs, cutoff = chimera_example
        rng = np.random.default_rng(0)
        null = np.array([largest_cluster(rng.permutation(cmap), nb, thr) for _ in range(N_PERM)])
        bins = np.arange(null.min() - 0.5, max(null.max(), obs) + 1.5)
        ax.hist(null, bins=bins, color="#bbbbbb", edgecolor="white")
        ax.axvline(cutoff, color="#666666", linestyle="--", linewidth=1)
        ax.axvline(obs, color="black", linewidth=2)
        ax.text(obs, ax.get_ylim()[1] * 0.95, " real patch", fontsize=9, va="top")
        ax.text(cutoff, ax.get_ylim()[1] * 0.80, "95th pct ", fontsize=9,
                va="top", ha="right", color="#666666")
        ax.set_xlabel("Largest patch size (electrodes)")
        ax.set_ylabel("Shuffled maps")
        ax.set_title("Spatial-permutation test\n(chimera-like example)", fontsize=9.5)
    fig.suptitle(f"Example 4-s windows from {subject}, quiet wake (black rings = largest coherent patch)",
                 fontsize=12)
    plt.savefig("results/fig_example_maps.png", dpi=200)
    print("wrote results/fig_example_maps.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sub-01")
