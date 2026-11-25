"""
Chimera-likeness pipeline for ECoG grids.

Steps
  1. common_average + band_phase      -> phase theta_j(t), amplitude A_j(t)
  2. local_plv                        -> coherence map c_j per window
  3. largest_cluster                  -> size of biggest connected coherent patch
  4. chimera_test                     -> compare against spatial-permutation and time-shift surrogates

All functions take numpy arrays shaped (time, channels).
"""
from collections import deque

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

import config


# ---------------------------------------------------------------- neighbors
def knn_neighbors(xyz, k=4, max_factor=2.0):
    """Each electrode's k nearest electrodes (within max_factor x typical spacing), made symmetric.

    Robust on curved grids and around missing channels: no electrode ends up isolated.
    """
    xyz = np.asarray(xyz, float)
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    spacing = np.median(d.min(axis=1))
    n = len(xyz)
    adj = np.zeros((n, n), bool)
    for j in range(n):
        nearest = np.argsort(d[j])[:k]
        adj[j, nearest[d[j, nearest] < max_factor * spacing]] = True
    adj |= adj.T
    return [np.flatnonzero(row) for row in adj]


def grid_neighbors(xyz, factor=1.5):
    """Neighbors = electrodes closer than `factor` x the typical nearest-neighbor spacing.

    On a regular grid, factor 1.2 gives the 4 edge neighbors; 1.5 also includes diagonals
    (which sit sqrt(2) = 1.41 spacings away).
    """
    xyz = np.asarray(xyz, float)
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    spacing = np.median(d.min(axis=1))
    return [np.flatnonzero(row < factor * spacing) for row in d]


# ---------------------------------------------------------------- step 1
def common_average(x):
    """Subtract the mean across channels at each time point (exclude bad channels first)."""
    return x - x.mean(axis=1, keepdims=True)


def band_phase(x, fs, band, order=4):
    """Zero-phase band-pass filter, then Hilbert transform. Returns (phase, amplitude)."""
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    analytic = hilbert(sosfiltfilt(sos, x, axis=0), axis=0)
    return np.angle(analytic), np.abs(analytic)


# ---------------------------------------------------------------- step 2
def local_plv(phase, neighbors, fs, win_s, step_s=None):
    """Local coherence maps.

    For each window and electrode j: mean over neighbors k of PLV(j, k),
    PLV = |time-average of exp(i (theta_j - theta_k))|.
    Returns (coherence[n_windows, n_ch], window_start_times_s).
    """
    step_s = step_s or win_s
    win, step = int(win_s * fs), int(step_s * fs)
    z = np.exp(1j * phase)  # unit phasors, (T, N)
    starts = np.arange(0, z.shape[0] - win + 1, step)
    n = z.shape[1]
    out = np.empty((len(starts), n))
    for w, s in enumerate(starts):
        zw = z[s:s + win]
        # cross-phasor matrix: entry (j,k) = mean_t exp(i(theta_j - theta_k))
        plv = np.abs(zw.T @ zw.conj()) / win
        out[w] = [plv[j, nb].mean() if len(nb) else np.nan for j, nb in enumerate(neighbors)]
    return out, starts / fs


# ---------------------------------------------------------------- step 3
def largest_cluster(cmap, neighbors, threshold):
    """Size of the largest connected set of electrodes with coherence > threshold."""
    above = cmap > threshold
    seen = np.zeros(len(cmap), bool)
    best = 0
    for start in np.flatnonzero(above):
        if seen[start]:
            continue
        size, queue = 0, deque([start])
        seen[start] = True
        while queue:
            j = queue.popleft()
            size += 1
            for k in neighbors[j]:
                if above[k] and not seen[k]:
                    seen[k] = True
                    queue.append(k)
        best = max(best, size)
    return best


# ---------------------------------------------------------------- step 4: surrogates
def time_shift_surrogate(phase, rng, min_shift=None):
    """Circularly shift each channel by its own random lag: keeps each channel, breaks coordination."""
    T = phase.shape[0]
    min_shift = min_shift or T // 10
    out = np.empty_like(phase)
    for j in range(phase.shape[1]):
        out[:, j] = np.roll(phase[:, j], rng.integers(min_shift, T - min_shift))
    return out


def coherence_threshold(phase, neighbors, fs, win_s, n_surr=20, q=95, seed=0):
    """Coherence level reached by chance: q-th percentile of local PLV in time-shift surrogates."""
    rng = np.random.default_rng(seed)
    vals = [local_plv(time_shift_surrogate(phase, rng), neighbors, fs, win_s)[0].ravel()
            for _ in range(n_surr)]
    return np.nanpercentile(np.concatenate(vals), q)


def otsu_threshold(values, n_bins=64):
    """Split values into two groups that are as internally similar as possible (Otsu's method)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    edges = np.linspace(v.min(), v.max(), n_bins + 1)
    best_t, best_score = np.median(v), -1.0
    for t in edges[1:-1]:
        lo, hi = v[v <= t], v[v > t]
        if len(lo) == 0 or len(hi) == 0:
            continue
        score = len(lo) * len(hi) * (lo.mean() - hi.mean()) ** 2  # between-group variance
        if score > best_score:
            best_t, best_score = t, score
    return best_t


def chimera_window(cmap, neighbors, n_perm=500, q=95, seed=0):
    """Summarise one coherence map.

    Splits electrodes into coherent / incoherent with a per-window Otsu threshold, then asks
    whether the coherent electrodes form a patch: is the largest coherent cluster bigger than
    the q-th percentile of clusters when the same values are shuffled across positions?
    """
    rng = np.random.default_rng(seed)
    c = np.asarray(cmap, float)
    thr = otsu_threshold(c)
    obs = largest_cluster(c, neighbors, thr)
    null = np.array([largest_cluster(rng.permutation(c), neighbors, thr) for _ in range(n_perm)])
    return dict(mean=float(np.nanmean(c)), spread=float(np.nanstd(c)), threshold=float(thr),
                high_mean=float(np.nanmean(c[c > thr])) if np.any(c > thr) else float("nan"),
                frac_coherent=float(np.mean(c > thr)), cluster=int(obs),
                cutoff=float(np.percentile(null, q)),
                p=float((1 + np.sum(null >= obs)) / (1 + n_perm)))


def classify(s, sync_level=config.SYNC_LEVEL, lock_level=config.LOCK_LEVEL,
             min_spread=config.MIN_SPREAD, frac_range=config.FRAC_RANGE):
    """Label one window from chimera_window() output.

    synchrony    : high coherence everywhere (mean >= sync_level, little spread)
    incoherent   : no locked electrodes (even the more-coherent group is below lock_level;
                   0.5 = above the 99th percentile of chance for independent 1/f signals)
    chimera-like : a genuinely locked group (mean >= lock_level) coexists with less coherent
                   electrodes, AND the locked electrodes form a contiguous patch
    mixed        : coherence varies but the locked electrodes are scattered
    Default levels are the frozen settings in config.py.

    Caveat: neighboring electrodes share PLV pairs, so coherence maps are a little spatially
    smooth by construction; the spatial-permutation null ignores this and is lenient. On real
    data, also compare cluster sizes against maps computed from time-shift surrogates.
    """
    if s["mean"] >= sync_level and s["spread"] < min_spread:
        return "synchrony"
    if not s["high_mean"] >= lock_level:
        return "incoherent"
    if s["spread"] >= min_spread and frac_range[0] <= s["frac_coherent"] <= frac_range[1] and s["cluster"] > s["cutoff"]:
        return "chimera-like"
    return "mixed"


# ---------------------------------------------------------------- robustness: wPLI
def band_analytic(x, fs, band, order=4):
    """Band-pass filtered analytic signal (complex), shape (time, channels)."""
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    return hilbert(sosfiltfilt(sos, x, axis=0), axis=0)


def local_wpli(analytic, neighbors, fs, win_s, step_s=None):
    """Local weighted phase-lag index maps (Vinck et al. 2011).

    For each pair: wPLI = |mean_t Im(S_jk)| / mean_t |Im(S_jk)|, with S_jk = a_j * conj(a_k).
    Zero-lag coupling (phase difference 0 or pi) has Im = 0 and contributes nothing, so
    coherence created instantly by volume conduction is discounted. Cost: genuinely
    zero-lag synchrony is discounted too, so wPLI is a conservative check.
    """
    step_s = step_s or win_s
    win, step = int(win_s * fs), int(step_s * fs)
    starts = np.arange(0, analytic.shape[0] - win + 1, step)
    pairs = sorted({(min(j, k), max(j, k)) for j, nb in enumerate(neighbors) for k in nb})
    pj, pk = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    out = np.full((len(starts), analytic.shape[1]), np.nan)
    for w, s in enumerate(starts):
        a = analytic[s:s + win]
        im = np.imag(a[:, pj] * np.conj(a[:, pk]))           # (win, n_pairs)
        wpli = np.abs(im.mean(0)) / (np.abs(im).mean(0) + 1e-20)
        val = {p: v for p, v in zip(pairs, wpli)}
        out[w] = [np.mean([val[(min(j, k), max(j, k))] for k in nb]) if len(nb) else np.nan
                  for j, nb in enumerate(neighbors)]
    return out, starts / fs
