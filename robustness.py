"""
Robustness checks requested in the pitch feedback, run on a subsample of blocks.

For each sampled 2-min block (confirmed-sleep candidates and quiet wake):
  A. Time-shift cluster null (H1). Each channel is circularly shifted by its own random lag.
     This keeps every channel's own rhythm, amplitude, and spectrum but breaks real
     coordination between channels. If chimera-like windows were produced by per-channel
     properties (one electrode with a strong rhythm, a noisy contact), surrogates would be
     labeled chimera-like about as often as the real data. H1 predicts real > surrogate.
  B. wPLI (Vinck et al. 2011). Recomputes local coherence ignoring zero-lag coupling, which
     volume conduction produces. Used as a CONTINUOUS check (mean local wPLI and patch size
     relative to its spatial-permutation cutoff), because simulations show wPLI also misses
     genuine near-zero-lag synchrony (see README).

Usage (from the folder with pipeline.py and config.py, same environment as analyze_participant.py):
    python robustness.py sub-02                  # 3 blocks per state per day (~12-15 per state)
    python robustness.py sub-02 --blocks 2       # quicker
    python robustness.py --selftest              # simulated blocks only, no download
Writes: results/<subject>_robustness.csv (one row per real or surrogate window)
Then:   python robustness_summary.py
"""
import argparse
import os

import numpy as np
import pandas as pd

from config import (BAND, EDGE_S, FS, K_NEIGHBORS, LOCK_LEVEL, N_PERM, N_TIME_SHIFT,
                    WIN_S, WPLI_LOCK_LEVEL)
from pipeline import (band_analytic, chimera_window, classify, knn_neighbors, local_plv,
                      local_wpli, time_shift_surrogate)


def window_stats(cmap, nb, lock, seed):
    s = chimera_window(cmap, nb, n_perm=N_PERM, seed=seed)
    return dict(label=classify(s, lock_level=lock), mean=s["mean"],
                cluster_excess=s["cluster"] - s["cutoff"], frac_coherent=s["frac_coherent"])


def robust_block(x, fs, nb, seed=0, n_surr=N_TIME_SHIFT):
    """x: (time, good grid channels), one block. Returns list of row dicts."""
    rng = np.random.default_rng(seed)
    x = x - np.median(x, axis=0)
    a = band_analytic(x, fs, BAND)
    e = int(EDGE_S * fs)
    a = a[e:-e]
    phase = np.angle(a)
    rows = []
    # real data: PLV (main measure) and wPLI
    plv = local_plv(phase, nb, fs, WIN_S)[0]
    wpli = local_wpli(a, nb, fs, WIN_S)[0]
    for w in range(len(plv)):
        rows.append(dict(kind="real_plv", surrogate=-1, window=w, **window_stats(plv[w], nb, LOCK_LEVEL, w)))
        rows.append(dict(kind="real_wpli", surrogate=-1, window=w,
                         **window_stats(np.nan_to_num(wpli[w]), nb, WPLI_LOCK_LEVEL, w)))
    # time-shift surrogates: same pipeline, coordination between channels destroyed
    for i in range(n_surr):
        sp = local_plv(time_shift_surrogate(phase, rng), nb, fs, WIN_S)[0]
        for w in range(len(sp)):
            rows.append(dict(kind="surrogate_plv", surrogate=i, window=w,
                             **window_stats(sp[w], nb, LOCK_LEVEL, 1000 * i + w)))
    return rows


def shared_drift(T, fs, sd_hz=0.5, tau_s=1.0, seed=0):
    """Common phase wander phi(t) from a slowly varying frequency offset (Ornstein-Uhlenbeck).

    Real delta activity is not a perfect 2-Hz sine: its frequency wanders. Adding the same phi(t)
    to every oscillator leaves real-time phase differences (and so PLV) untouched, but makes
    time-shifted copies drift apart, as they do in real recordings. Without it, a time shift of a
    perfectly periodic locked signal is just a constant offset and the surrogate stays locked.
    """
    rng = np.random.default_rng(seed)
    dt = 1 / fs
    df = np.zeros(T)
    for t in range(1, T):
        df[t] = df[t - 1] - dt * df[t - 1] / tau_s + sd_hz * np.sqrt(2 * dt / tau_s) * rng.standard_normal()
    return 2 * np.pi * np.cumsum(df) * dt


def selftest():
    """Run on simulated blocks: a real chimera should beat its time-shift surrogates."""
    from make_figure import CASES
    from simulate import grid_xyz, simulate_ecog_realistic, simulate_phases
    xyz = grid_xyz(); nb = knn_neighbors(xyz, K_NEIGHBORS)
    for case, kw in CASES.items():
        ph = simulate_phases(xyz, duration_s=60, seed=0, **kw)[20 * int(FS):]
        ph = ph + shared_drift(len(ph), FS)[:, None]
        x = simulate_ecog_realistic(ph, xyz, snr=1.0, sigma=0.0)
        df = pd.DataFrame(robust_block(x, FS, nb, n_surr=10))
        r = df.groupby("kind").agg(chimera_like=("label", lambda s: (s == "chimera-like").mean()),
                                   mean_coherence=("mean", "mean"),
                                   cluster_excess=("cluster_excess", "mean"))
        print(case.split("\n")[0]); print(r.round(3).to_string(), "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject", nargs="?")
    ap.add_argument("--blocks", type=int, default=3, help="blocks per state per day")
    ap.add_argument("--skip", type=int, nargs="*", default=[])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    import fsspec
    from dandi.dandiapi import DandiAPIClient
    from fsspec.implementations.cached import CachingFileSystem
    from analyze_participant import DANDISET_ID, delta_ratio, open_nwb, pick_blocks, spike_flags

    with DandiAPIClient() as client:
        paths = sorted(a.path for a in client.get_dandiset(DANDISET_ID, "draft").get_assets()
                       if a.path.startswith(args.subject + "/"))
    paths = [p for p in paths if int(p.split("_ses-")[1].split("_")[0]) not in args.skip]
    fs_cache = CachingFileSystem(fs=fsspec.filesystem("http"), cache_storage="nwb-cache")
    rng = np.random.default_rng(1)          # different seed from the main run: fresh blocks are fine
    os.makedirs("results", exist_ok=True)
    out = f"results/{args.subject}_robustness.csv"
    all_rows = []
    for path in paths:
        session = int(path.split("_ses-")[1].split("_")[0])
        io, nwb = open_nwb(path, fs_cache)
        el = nwb.electrodes.to_dataframe().reset_index(drop=True)
        grid = el[(el["group_name"] == "GRID") & (el["good"])]
        if len(grid) < 16:
            io.close(); continue
        idx = grid.index.to_numpy()
        nb = knn_neighbors(grid[["x", "y", "z"]].to_numpy(), k=K_NEIGHBORS)
        blocks = pick_blocks(nwb.intervals["epochs"].to_dataframe(), args.blocks, rng)
        blocks = blocks[blocks.state != "talk_wake"]
        ecog = nwb.acquisition["ElectricalSeries"]
        for _, b in blocks.iterrows():
            x = np.asarray(ecog.data[int(b.start_time * FS):int(b.stop_time * FS), :], float)[:, idx]
            if not np.all(np.isfinite(x)) or np.all(x == 0, axis=0).any():
                continue
            rows = robust_block(x, FS, nb, seed=int(b.start_time))
            dr = delta_ratio(x, FS)
            n_win = 1 + max(r["window"] for r in rows)
            spikes = spike_flags(x - np.median(x, axis=0), FS, n_win, int(WIN_S * FS), int(EDGE_S * FS))
            for r in rows:
                r.update(subject=args.subject, session=session, state=b.state, spike=bool(spikes[r["window"]]),
                         block_start_s=float(b.start_time), delta_ratio=dr)
            all_rows += rows
            print(f"  ses-{session} {b.state} block at {b.start_time:.0f}s done")
        io.close()
        pd.DataFrame(all_rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
