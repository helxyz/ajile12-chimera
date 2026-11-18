"""
Run the chimera pipeline on one AJILE12 participant (all days, or one day).

For each day it samples labelled 2-minute blocks of
    sleep      : "Sleep/rest" between ~10 pm and 7 am (hours 3-12 after the 7 pm start)
    quiet_wake : TV, Computer/phone   (main wake comparison)
    talk_wake  : talking / eating     (kept separate: movement and muscle artifacts)
reads only those blocks, keeps the good GRID electrodes, and for every 4-s window saves
coherence statistics, a label, a spike flag, and the block's delta-power ratio
(used later to confirm sleep).

Usage (from the folder that holds pipeline.py):
    python analyze_participant.py sub-01                 # all days, 30 blocks per state per day
    python analyze_participant.py sub-01 --session 3 --blocks 3    # quick test
Outputs:  results/<subject>_windows.csv  and  results/<subject>_maps.npz
"""
import argparse
import os

import fsspec
import h5py
import numpy as np
import pandas as pd
from dandi.dandiapi import DandiAPIClient
from fsspec.implementations.cached import CachingFileSystem
from pynwb import NWBHDF5IO
from scipy.signal import butter, sosfiltfilt, welch

from pipeline import (band_phase, chimera_window, classify, knn_neighbors, local_plv,
                      time_shift_surrogate)

DANDISET_ID = "000055"
FS = 500.0
BAND = (1.0, 4.0)      # delta
WIN_S = 4.0            # coherence window
LOCK_LEVEL = 0.5       # "locked": above the 99th percentile of local PLV for independent 1/f
                       # signals in this band and window (0.49; see README). Per-block
                       # time-shift chance levels are saved too, as a check.
EDGE_S = 4.0           # trimmed from each block end (filter edge effects)
# Quiet wake is the main comparison: talking/eating blocks carry movement and muscle artifacts
# (in sub-01 they showed ~2x amplitude and inflated coherence), so they are kept separate.
QUIET_WAKE = {"TV", "Computer/phone"}
TALK_WAKE = {"Talk", "Talk, TV", "Eat, Talk", "Eat, TV"}


# ------------------------------------------------------------ per-block analysis
def spike_flags(x, fs, n_windows, win, start, k=8.0, min_channels=3):
    """Crude interictal-spike detector.

    A sample counts as a spike if at least `min_channels` channels at once exceed k robust SDs
    in the 10-60 Hz band. (Version 1 flagged any single channel at 6 SD: ~95% of windows.)
    """
    sos = butter(4, (10, 60), btype="bandpass", fs=fs, output="sos")
    hp = sosfiltfilt(sos, x, axis=0)
    robust_sd = np.median(np.abs(hp), axis=0) / 0.6745 + 1e-12
    hit = (np.abs(hp) > k * robust_sd).sum(axis=1) >= min_channels
    return np.array([hit[start + w * win: start + (w + 1) * win].any() for w in range(n_windows)])


def delta_ratio(x, fs):
    """Median over channels of (1-4 Hz power) / (1-40 Hz power). High in slow-wave sleep."""
    f, p = welch(x, fs=fs, nperseg=int(4 * fs), axis=0)
    d = p[(f >= 1) & (f < 4)].sum(0)
    tot = p[(f >= 1) & (f < 40)].sum(0)
    return float(np.median(d / tot))


def chance_level(phase, neighbors, fs, n_surr=10, q=95, seed=0):
    """Local PLV reached by chance in this block: time-shift surrogates (each channel shifted
    by its own random lag, breaking coordination but keeping each channel's rhythm)."""
    rng = np.random.default_rng(seed)
    vals = np.concatenate([local_plv(time_shift_surrogate(phase, rng), neighbors, fs, WIN_S)[0].ravel()
                           for _ in range(n_surr)])
    return float(np.nanmean(vals)), float(np.nanpercentile(vals, q))


def process_block(x, fs, neighbors, n_perm=200):
    """x: (time, good grid channels) raw voltage for one block. Returns (rows, maps, delta ratio)."""
    x = x - np.median(x, axis=0)                 # remove offsets (no common-average reference)
    phase, amp = band_phase(x, fs, BAND)
    e = int(EDGE_S * fs)
    phase, amp, xt = phase[e:-e], amp[e:-e], x[e:-e]
    maps, _ = local_plv(phase, neighbors, fs, WIN_S)
    chance_mean, chance95 = chance_level(phase, neighbors, fs)
    win = int(WIN_S * fs)
    spikes = spike_flags(x, fs, len(maps), win, e)
    rows = []
    for w, cmap in enumerate(maps):
        s = chimera_window(cmap, neighbors, n_perm=n_perm, seed=w)
        s["label"] = classify(s, lock_level=LOCK_LEVEL)
        s["chance_mean"], s["chance95"] = chance_mean, chance95
        s["window"] = w
        s["spike"] = bool(spikes[w])
        s["amp"] = float(np.median(amp[w * win:(w + 1) * win]))
        rows.append(s)
    return rows, maps, delta_ratio(xt, fs)


# ------------------------------------------------------------ data access
def open_nwb(path, fs_cache):
    with DandiAPIClient() as client:
        asset = client.get_dandiset(DANDISET_ID, "draft").get_asset_by_path(path)
        url = asset.get_content_url(follow_redirects=1, strip_query=True)
    f = fs_cache.open(url, "rb")
    io = NWBHDF5IO(file=h5py.File(f), load_namespaces=True)
    return io, io.read()


def pick_blocks(epochs, n, rng):
    ep = epochs.copy()
    ep["start_h"] = ep["start_time"] / 3600
    ep["dur"] = ep["stop_time"] - ep["start_time"]
    ep = ep[ep["dur"] >= 100]                                     # full ~2-min blocks only
    sleep = ep[(ep["labels"] == "Sleep/rest") & (ep["start_h"] >= 3) & (ep["start_h"] < 12)]
    quiet = ep[ep["labels"].isin(QUIET_WAKE)]
    talk = ep[ep["labels"].isin(TALK_WAKE)]
    take = lambda d: d.sample(min(n, len(d)), random_state=int(rng.integers(1e9))) if len(d) else d
    return pd.concat([take(sleep).assign(state="sleep"), take(quiet).assign(state="quiet_wake"),
                      take(talk).assign(state="talk_wake")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("--session", type=int, default=None)
    ap.add_argument("--blocks", type=int, default=20, help="blocks per state per day (3 states)")
    ap.add_argument("--perm", type=int, default=200)
    args = ap.parse_args()

    with DandiAPIClient() as client:
        paths = sorted(a.path for a in client.get_dandiset(DANDISET_ID, "draft").get_assets()
                       if a.path.startswith(args.subject + "/"))
    if args.session is not None:
        paths = [p for p in paths if f"_ses-{args.session}_" in p]

    fs_cache = CachingFileSystem(fs=fsspec.filesystem("http"), cache_storage="nwb-cache")
    rng = np.random.default_rng(0)
    os.makedirs("results", exist_ok=True)
    all_rows, all_maps, map_keys = [], [], []

    for path in paths:
        session = int(path.split("_ses-")[1].split("_")[0])
        io, nwb = open_nwb(path, fs_cache)
        el = nwb.electrodes.to_dataframe().reset_index(drop=True)
        grid = el[(el["group_name"] == "GRID") & (el["good"])]
        if len(grid) < 16:
            print(f"skip {path}: no usable grid"); io.close(); continue
        idx = grid.index.to_numpy()
        xyz = grid[["x", "y", "z"]].to_numpy()
        nb = knn_neighbors(xyz, k=4)   # 4 nearest: no isolated electrodes on curved grids
        all_maps.append(xyz); map_keys.append(f"ses{session}_xyz")
        ecog = nwb.acquisition["ElectricalSeries"]
        blocks = pick_blocks(nwb.intervals["epochs"].to_dataframe(), args.blocks, rng)
        print(f"{path}: {len(idx)} grid channels, {len(blocks)} blocks")

        for _, b in blocks.iterrows():
            i0, i1 = int(b.start_time * FS), int(b.stop_time * FS)
            x = np.asarray(ecog.data[i0:i1, :], float)[:, idx]   # read block, keep grid
            if not np.all(np.isfinite(x)) or np.all(x == 0, axis=0).any():
                continue                                          # skip blocks with gaps
            rows, maps, dr = process_block(x, FS, nb, n_perm=args.perm)
            for r in rows:
                r.update(subject=args.subject, session=session, state=b.state,
                         label_text=b.labels, block_start_s=float(b.start_time), delta_ratio=dr)
            all_rows += rows
            all_maps.append(maps)
            map_keys.append(f"ses{session}_{int(b.start_time)}_{b.state}")
        io.close()
        pd.DataFrame(all_rows).to_csv(f"results/{args.subject}_windows.csv", index=False)  # save as we go

    np.savez_compressed(f"results/{args.subject}_maps.npz", **dict(zip(map_keys, all_maps)))
    df = pd.DataFrame(all_rows)
    print("\nwindows per state and label:")
    print(pd.crosstab(df["state"], df["label"]))


if __name__ == "__main__":
    main()
