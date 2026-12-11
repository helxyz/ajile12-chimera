"""
Stress test: how much realistic noise can the pipeline take before it breaks?

The positive-control figure uses mild noise that the 1-4 Hz filter mostly removes. Real ECoG is
harder in two ways, both simulated here:
  1. 1/f background: much of the noise sits inside the delta band and survives filtering.
  2. Volume conduction: each electrode picks up nearby sources, which inflates neighbor coherence.

For each simulated case (chimera, synchrony, incoherent) we sweep the signal-to-noise ratio and the
spread of volume conduction, and record how often each window gets each label.

Usage:  python stress_test.py              (~3-5 min)
        python stress_test.py --plot-only  (redraw the figure from stress_test.csv)
Writes: stress_test.csv, stress_test.png
"""
import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import BAND, K_NEIGHBORS, WIN_S
from make_figure import CASES
from pipeline import band_phase, chimera_window, classify, knn_neighbors, local_plv
from simulate import grid_xyz, simulate_ecog_realistic, simulate_phases

FS = 500
SNRS = [2.0, 1.0, 0.5, 0.25]
SIGMAS = [0.0, 0.5, 1.0]          # volume-conduction spread, in electrode spacings
NOISE_SEEDS = [0, 1, 2]
xyz = grid_xyz(); nb = knn_neighbors(xyz, K_NEIGHBORS)
SHORT = {k: k.split("\n")[0] for k in CASES}


def labels(phase):
    maps = local_plv(phase, nb, FS, WIN_S)[0]
    return [classify(chimera_window(m, nb, n_perm=200, seed=i)) for i, m in enumerate(maps)], maps


def plot(df):
    """One panel per case: share of windows given the CORRECT label, plus false chimera-like labels.
    Points are the mean over noise seeds; bars span the min-max across seeds."""
    target = {"Chimera": "chimera-like", "Synchrony": "synchrony", "Incoherent": "incoherent"}
    colors = {0.0: "#2a78d6", 0.5: "#eb6834", 1.0: "#1baf7a"}
    off = {0.0: -0.08, 0.5: 0.0, 1.0: 0.08}   # small x offset so overlapping lines stay visible
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    noisy = df[df.seed >= 0]
    x = np.arange(len(SNRS))

    def draw(ax, per_seed, sigma, label=None):
        """per_seed: Series indexed by (snr, seed). Mean with min-max bars across seeds."""
        g = per_seed.groupby(level="snr")
        mean, lo, hi = (g.mean().reindex(SNRS), g.min().reindex(SNRS), g.max().reindex(SNRS))
        ax.errorbar(x + off[sigma], mean.values, yerr=[mean.values - lo.values, hi.values - mean.values],
                    marker="o", markersize=7, linewidth=2, capsize=3, elinewidth=1.2,
                    color=colors[sigma], label=label)

    for ax, case in zip(axes[:3], target):
        d = noisy[noisy.case == case]
        clean = df[(df.case == case) & (df.seed < 0)][target[case]].iloc[0]
        for sigma in SIGMAS:
            s = d[d.sigma == sigma].set_index(["snr", "seed"])[target[case]]
            draw(ax, s, sigma, label=f"spread {sigma:g}")
        ax.axhline(clean, color="#888888", linestyle="--", linewidth=1)
        ax.text(len(SNRS) - 1, clean + 0.03, "true phases", color="#666666", fontsize=8, ha="right")
        ax.set_title(f"{case}: windows labeled {target[case]}", fontsize=10)
    axes[0].set_ylabel("Share of windows")
    axes[0].legend(title="Volume conduction", fontsize=8, title_fontsize=8, frameon=False)
    ax = axes[3]
    for sigma in SIGMAS:
        d = noisy[(noisy.case != "Chimera") & (noisy.sigma == sigma)]
        s = d.groupby(["snr", "seed"])["chimera-like"].mean()   # pooled over both negative controls
        draw(ax, s, sigma)
    ax.set_title("False alarms: negative controls\nlabeled chimera-like", fontsize=10)
    for ax in axes:
        ax.set_ylim(-0.03, 1.08)
        ax.set_xticks(x, [f"{s:g}" for s in SNRS])
        ax.set_xlabel("Signal-to-noise (amplitude), 1/f noise")
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5")
    fig.suptitle("Stress test: pipeline labels under in-band 1/f noise and volume conduction "
                 "(mean of 3 noise seeds; bars: min-max across seeds)", fontsize=11)
    plt.savefig("stress_test.png", dpi=150)


def main():
    rows = []
    for case, kw in CASES.items():
        ph = simulate_phases(xyz, duration_s=80, seed=0, **kw)[20 * FS:]
        truth, _ = labels(ph)
        rows.append(dict(case=SHORT[case], snr=np.inf, sigma=0.0, seed=-1,
                         **{l: np.mean(np.array(truth) == l) for l in
                            ["chimera-like", "synchrony", "incoherent", "mixed"]}, mean_plv=np.nan))
        for snr in SNRS:
            for sigma in SIGMAS:
                for seed in NOISE_SEEDS:
                    x = simulate_ecog_realistic(ph, xyz, snr=snr, sigma=sigma, seed=seed)
                    lab, maps = labels(band_phase(x, FS, BAND)[0])
                    lab = np.array(lab)
                    rows.append(dict(case=SHORT[case], snr=snr, sigma=sigma, seed=seed,
                                     **{l: np.mean(lab == l) for l in
                                        ["chimera-like", "synchrony", "incoherent", "mixed"]},
                                     mean_plv=float(np.nanmean(maps))))
            print(f"{SHORT[case]} SNR {snr} done")
    df = pd.DataFrame(rows)
    df.to_csv("stress_test.csv", index=False)

    plot(df)
    print(df.groupby(["case", "sigma", "snr"])[["chimera-like", "synchrony", "incoherent", "mixed",
                                                "mean_plv"]].mean().round(2).to_string())


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:          # redraw from the saved stress_test.csv, no simulation
        plot(pd.read_csv("stress_test.csv"))
    else:
        main()
