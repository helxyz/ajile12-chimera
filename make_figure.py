"""Figure: one window per simulated case -> true coherence map vs pipeline (no CAR) vs pipeline with CAR.
Uses the frozen settings (config.py): 4 nearest neighbors, lock level 0.5."""
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import BAND, K_NEIGHBORS, N_PERM, WIN_S
from pipeline import band_phase, chimera_window, classify, common_average, knn_neighbors, local_plv
from simulate import grid_xyz, simulate_ecog, simulate_phases

fs = 500; xyz = grid_xyz(); nb = knn_neighbors(xyz, K_NEIGHBORS)
rng = np.random.default_rng(1); th0 = rng.uniform(0, 2 * np.pi, 64); th0[xyz[:, 0] < 4] = 0
CASES = {"Chimera\n(positive control)": dict(lam=3.0, K=4.0, alpha=1.45, noise=0.2, theta0=th0),
         "Synchrony\n(negative control)": dict(lam=3.0, K=4.0, alpha=1.30, noise=0.2, theta0=th0),
         "Incoherent\n(negative control)": dict(lam=3.0, K=0.3, alpha=1.45, noise=0.2, freq_sd=0.4)}
W = 5  # which 4-s window to show

if __name__ == "__main__":
    fig, axes = plt.subplots(3, 3, figsize=(9, 10), constrained_layout=True)
    for r, (name, kw) in enumerate(CASES.items()):
        ph_true = simulate_phases(xyz, duration_s=80, seed=0, **kw)[20 * fs:]
        x = simulate_ecog(ph_true, snr=2.0)
        variants = [("True phases", ph_true),
                    ("Pipeline, no CAR", band_phase(x, fs, BAND)[0]),
                    ("Pipeline, with CAR", band_phase(common_average(x), fs, BAND)[0])]
        for col, (title, ph) in enumerate(variants):
            maps = local_plv(ph, nb, fs, WIN_S)[0]
            labs = [classify(chimera_window(m, nb, n_perm=N_PERM, seed=i)) for i, m in enumerate(maps)]
            cm, lab = maps[W], labs[W]
            target = {0: "chimera-like", 1: "synchrony", 2: "incoherent"}[r]
            rate = np.mean(np.array(labs) == target)
            ax = axes[r, col]
            im = ax.imshow(cm.reshape(8, 8), vmin=0, vmax=1, cmap="viridis")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{title}\nthis window: {lab}\n{target}: {rate:.0%} of {len(labs)} windows", fontsize=9)
            if col == 0:
                ax.set_ylabel(name, fontsize=11)
    fig.colorbar(im, ax=axes, shrink=0.6, label="Local phase-locking value (4 nearest neighbors)")
    fig.suptitle("Simulated Sakaguchi–Kuramoto grid (8×8), one 4-s window, frozen settings", fontsize=12)
    plt.savefig("positive_control.png", dpi=150)
