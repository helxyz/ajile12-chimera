"""
Sakaguchi-Kuramoto oscillators at electrode coordinates, used as a positive control.

    d theta_j / dt = omega_j + sum_k G_jk sin(theta_k - theta_j - alpha) + noise
    G_jk = K * exp(-d_jk / lam) / (row sum)          (distance-decaying, nonlocal)

simulate_ecog() turns the phases into noisy voltage-like signals that go through the
same pipeline as real data.
"""
import numpy as np


def coupling_matrix(xyz, lam, K):
    xyz = np.asarray(xyz, float)
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    G = np.exp(-d / lam)
    np.fill_diagonal(G, 0.0)
    return K * G / G.sum(axis=1, keepdims=True)


def simulate_phases(xyz, *, fs=500.0, duration_s=60.0, f0=2.0, lam=1.5, K=4.0,
                    alpha=1.4, freq_sd=0.0, noise=0.05, theta0=None, seed=0):
    """Euler-Maruyama integration. Returns phases (T, N)."""
    rng = np.random.default_rng(seed)
    n = len(xyz)
    G = coupling_matrix(xyz, lam, K)
    omega = 2 * np.pi * (f0 + freq_sd * rng.standard_normal(n))
    theta = rng.uniform(0, 2 * np.pi, n) if theta0 is None else np.array(theta0, float)
    dt = 1.0 / fs
    T = int(duration_s * fs)
    out = np.empty((T, n))
    for t in range(T):
        diff = theta[None, :] - theta[:, None] - alpha  # (j,k) = theta_k - theta_j - alpha
        dtheta = omega + (G * np.sin(diff)).sum(axis=1)
        theta = theta + dt * dtheta + np.sqrt(dt) * noise * rng.standard_normal(n)
        out[t] = theta
    return out


def simulate_ecog(phases, *, snr=2.0, seed=0):
    """Voltage-like signal: cos(phase) plus 1/f-ish background noise at the given amplitude SNR."""
    rng = np.random.default_rng(seed)
    sig = np.cos(phases)
    white = rng.standard_normal(phases.shape)
    pink = np.cumsum(white, axis=0)
    pink -= pink.mean(axis=0)
    pink = pink / pink.std(axis=0) + white  # slow drift plus white noise
    pink /= pink.std(axis=0)
    return sig + pink / snr


def grid_xyz(rows=8, cols=8, spacing=1.0):
    """Coordinates of a flat regular grid (units: electrode spacings)."""
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    return np.column_stack([c.ravel() * spacing, r.ravel() * spacing, np.zeros(rows * cols)])
