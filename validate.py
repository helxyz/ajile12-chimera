"""Positive control: simulated chimera / synchrony / incoherence -> pipeline -> labels vs ground truth."""
import numpy as np
from simulate import grid_xyz, simulate_phases, simulate_ecog
from pipeline import knn_neighbors, common_average, band_phase, local_plv, chimera_window, classify

fs, win = 500, 4.0
xyz = grid_xyz(); nb = knn_neighbors(xyz, 4)
rng = np.random.default_rng(1); th0 = rng.uniform(0, 2*np.pi, 64); th0[xyz[:, 0] < 4] = 0
cases = {
    "chimera":    dict(lam=3.0, K=4.0, alpha=1.45, noise=0.2, theta0=th0),
    "synchrony":  dict(lam=3.0, K=4.0, alpha=1.30, noise=0.2, theta0=th0),
    "incoherent": dict(lam=3.0, K=0.3, alpha=1.45, noise=0.2, freq_sd=0.4),
}

def labels_for(phase):
    c, _ = local_plv(phase, nb, fs, win)
    return [classify(chimera_window(cm, nb, n_perm=200)) for cm in c]

def summary(lbls):
    u, k = np.unique(lbls, return_counts=True)
    return ", ".join(f"{a}:{b}" for a, b in zip(u, k))

for name, kw in cases.items():
    ph_true = simulate_phases(xyz, duration_s=80, seed=0, **kw)[20 * fs:]
    truth = labels_for(ph_true)
    print(f"\n{name}\n  ground truth (clean phases): {summary(truth)}")
    for snr in [2.0, 1.0]:
        x = simulate_ecog(ph_true, snr=snr)
        for car in [False, True]:
            ph, _ = band_phase(common_average(x) if car else x, fs, (1.0, 4.0))
            est = labels_for(ph)
            agree = np.mean(np.array(est) == np.array(truth))
            print(f"  SNR={snr} CAR={car!s:5s}: {summary(est):45s} agreement with truth {agree:.0%}")
