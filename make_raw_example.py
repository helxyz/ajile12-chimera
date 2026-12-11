"""
Raw-data example for the talk: what the recording looks like, before and after the delta filter.

Top row    : 12 s of raw voltage from 8 grid electrodes, confirmed sleep vs quiet wake (sub-01).
             The shaded 4-s stretch is one analysis window.
Bottom row : that window filtered to 1-4 Hz. Local PLV compares each electrode with its nearest
             neighbours (4, made symmetric), so each group shows one electrode plus those neighbours:
             green = the most-locked electrode (steady timing with its neighbours),
             grey  = the least-locked electrode (timing with its neighbours keeps changing).

Blocks and windows are fixed (chosen from results/sub-01_windows.csv: spike-free, and the
quiet-wake window is labelled chimera-like):
    sleep      : session 3, block start 20964.9 s,   window 15 (chimera-like, delta ratio 0.79)
    quiet wake : session 3, block start 29978.467 s, window 14 (chimera-like, patch 14 > 12)

Usage (from the folder with pipeline.py and results/sub-01_maps.npz):
    python make_raw_example.py            # streams 2 blocks from DANDI (~1-2 min)
    python make_raw_example.py --fake     # simulated data, to check the plotting only
Output: results/fig_raw_example.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

from pipeline import knn_neighbors

FS = 500.0
WIN_S, EDGE_S, SHOW_S = 4.0, 4.0, 12.0
GREEN, GREY, INK = "#1a6b45", "#9a9a9a", "#333333"
SUBJECT, SESSION = "sub-01", 3
EXAMPLES = [  # (state, title, block start s, window index)
    ("sleep", "Confirmed sleep", 20964.9, 15),
    ("quiet_wake", "Quiet wake", 29978.466667, 14),
]


def load_block(nwb, idx, start_s, dur_s):
    ecog = nwb.acquisition["ElectricalSeries"]
    i0 = int(start_s * FS)
    x = np.asarray(ecog.data[i0:i0 + int(dur_s * FS), :], float)[:, idx]
    return x - np.median(x, axis=0)          # remove offsets, as in the pipeline (no CAR)


def real_blocks():
    import fsspec
    from fsspec.implementations.cached import CachingFileSystem
    from dandi.dandiapi import DandiAPIClient
    from analyze_participant import open_nwb

    with DandiAPIClient() as client:
        path = next(a.path for a in client.get_dandiset("000055", "draft").get_assets()
                    if a.path.startswith(SUBJECT + "/") and f"_ses-{SESSION}_" in a.path)
    io, nwb = open_nwb(path, CachingFileSystem(fs=fsspec.filesystem("http"), cache_storage="nwb-cache"))
    el = nwb.electrodes.to_dataframe().reset_index(drop=True)
    idx = el[(el["group_name"] == "GRID") & (el["good"])].index.to_numpy()
    ep = nwb.intervals["epochs"].to_dataframe()
    out = {}
    for state, _, start, _ in EXAMPLES:
        row = ep.iloc[(ep["start_time"] - start).abs().argmin()]
        out[state] = load_block(nwb, idx, row.start_time, row.stop_time - row.start_time)
    io.close()
    return out


def fake_blocks(n_ch):
    rng = np.random.default_rng(0)
    t = np.arange(int(120 * FS)) / FS
    out = {}
    for state, amp in [("sleep", 120.0), ("quiet_wake", 30.0)]:
        lag = rng.uniform(0, 2 * np.pi, n_ch)
        lag[:n_ch // 3] = rng.normal(0, 0.2, n_ch // 3)        # a locked group
        delta = amp * np.cos(2 * np.pi * 1.8 * t[:, None] + lag)
        out[state] = delta + 25 * rng.standard_normal((len(t), n_ch)).cumsum(0) * 0.02 \
            + 15 * rng.standard_normal((len(t), n_ch))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    args = ap.parse_args()

    maps = np.load(f"results/{SUBJECT}_maps.npz")
    n_ch = maps[f"ses{SESSION}_xyz"].shape[0]
    blocks = fake_blocks(n_ch) if args.fake else real_blocks()
    sos = butter(4, (1.0, 4.0), btype="bandpass", fs=FS, output="sos")
    nb = knn_neighbors(maps[f"ses{SESSION}_xyz"], k=4)                # as in analyze_participant

    fig, axes = plt.subplots(2, 2, figsize=(13, 6.6), gridspec_kw={"height_ratios": [1.25, 1]})
    raw_spread = None
    for col, (state, title, start, w) in enumerate(EXAMPLES):
        x = blocks[state]
        assert x.shape[1] == n_ch, f"{x.shape[1]} channels in data vs {n_ch} in maps"
        filt = sosfiltfilt(sos, x, axis=0)
        cmap = maps[f"ses{SESSION}_{int(start)}_{state}"][w]          # local PLV, this window
        hi, lo = int(np.argmax(cmap)), int(np.argmin(cmap))
        locked = np.array([hi] + list(nb[hi]))                        # electrode + its neighbours
        drifting = np.array([lo] + list(nb[lo]))
        chans = np.concatenate([locked, drifting])

        w0 = EDGE_S + w * WIN_S                                       # window start in block (s)
        s0 = max(0.0, w0 - (SHOW_S - WIN_S) / 2)                      # 12 s around it
        i0, i1 = int(s0 * FS), int((s0 + SHOW_S) * FS)
        t = np.arange(i1 - i0) / FS

        # top: raw voltage (same vertical scale in both panels, so amplitudes compare)
        ax = axes[0, col]
        seg = x[i0:i1, chans]
        if raw_spread is None:
            raw_spread = 5 * np.median(np.std(seg, axis=0))
        for k in range(len(chans)):
            gap = k * raw_spread + (raw_spread if k >= len(locked) else 0)
            ax.plot(t, seg[:, k] - gap, color=INK, linewidth=0.6)
        ax.axvspan(w0 - s0, w0 - s0 + WIN_S, color=GREEN, alpha=0.10, linewidth=0)
        ax.set_ylim(-(len(chans) + 1) * raw_spread, 1.6 * raw_spread)
        ax.text(w0 - s0 + WIN_S / 2, 1.25 * raw_spread, "analysed 4-s window",
                ha="center", va="center", fontsize=9, color=GREEN)
        ax.set_title(f"{title}: raw voltage, {len(chans)} grid electrodes", fontsize=11)
        ax.set_yticks([]); ax.set_xlim(0, SHOW_S)
        ax.set_xlabel("Time (s)", fontsize=9)

        # bottom: the window, filtered to 1-4 Hz
        ax = axes[1, col]
        a, b = int(w0 * FS), int((w0 + WIN_S) * FS)
        tw = np.arange(b - a) / FS
        z = lambda c: filt[a:b, c] / np.std(filt[a:b, c])
        for j, c in enumerate(locked):
            ax.plot(tw, z(c), color=GREEN, linewidth=2.0 if j == 0 else 1.0, alpha=1 if j == 0 else 0.55)
        for j, c in enumerate(drifting):
            ax.plot(tw, z(c) - 4.5, color=INK if j == 0 else GREY, linewidth=2.0 if j == 0 else 1.0,
                    alpha=1 if j == 0 else 0.7)
        ax.text(WIN_S * 1.01, 0, f"most-locked\nelectrode\nPLV {cmap[hi]:.2f}", color=GREEN,
                fontsize=8.5, va="center")
        ax.text(WIN_S * 1.01, -4.5, f"least-locked\nelectrode\nPLV {cmap[lo]:.2f}", color=INK,
                fontsize=8.5, va="center")
        ax.set_title("Same window, filtered to 1–4 Hz: each electrode (thick) with its neighbours (thin)",
                     fontsize=10)
        ax.set_yticks([]); ax.set_xlim(0, WIN_S)
        ax.set_xlabel("Time in window (s)", fontsize=9)
        for a_ in axes[:, col]:
            for side in ("top", "right", "left"):
                a_.spines[side].set_visible(False)

    fig.suptitle(f"{SUBJECT}, session {SESSION}" + ("  [SIMULATED: plotting check only]" if args.fake else ""),
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 0.97, 0.97))
    os.makedirs("results", exist_ok=True)
    fig.savefig("results/fig_raw_example.png", dpi=200)
    print("wrote results/fig_raw_example.png")


if __name__ == "__main__":
    main()
