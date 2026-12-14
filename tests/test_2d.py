import numpy as np
import pytest
import scipy.fft as sfft

from strwave.noise import SmoothedRieszNoise2D
from strwave.wave import leapfrog_2d


def run2(V, u0, ex, T, n):
    dx = 2 * np.pi / n
    x = dx * np.arange(n)
    X1, X2 = np.meshgrid(x, x, indexing="ij")
    nt = int(np.ceil(T / (dx / 2))) + 1
    dt = T / (nt - 1)
    _, U = leapfrog_2d(u0(X1, X2), lambda k: V(k * dt, X1, X2), dt, dx, nt=nt, save_every=nt - 1)
    e = ex(T, X1, X2)
    return np.abs(U[-1] - e).max() / np.abs(e).max()


def test_2d_constant_potential_order():
    errs = [run2(lambda t, a, b: 0.7 + 0 * a, lambda a, b: np.ones_like(a),
                 lambda T, a, b: np.cosh(np.sqrt(0.7) * T) + 0 * a, 2.0, n) for n in (32, 64)]
    assert 3.6 < errs[0] / errs[1] < 4.4 and errs[1] < 2e-4


def test_2d_space_time_manufactured_order():
    # u = exp(t^2/2) (1 + q cos x cos y):  u_tt - Lap u = V u
    q = 0.5
    g = lambda a, b: q * np.cos(a) * np.cos(b)
    V = lambda t, a, b: 1 + t**2 + 2 * g(a, b) / (1 + g(a, b))
    u0 = lambda a, b: 1 + g(a, b)
    ex = lambda T, a, b: np.exp(T**2 / 2) * (1 + g(a, b))
    e = [run2(V, u0, ex, 1.5, n) for n in (32, 64, 128)]
    assert 3.6 < e[0] / e[1] < 4.4 and 3.6 < e[1] / e[2] < 4.4


def test_2d_noise_covariance():
    nz = SmoothedRieszNoise2D(21, 0.05, 41, 0.05, 0.5, 0.5, 0.1**2, 0.1**2, pad=3.0, workers=2)
    rep = nz.check_embedding(tol=1e-4)
    # time factor exact (eigh of a positive matrix)
    assert rep["time_sqrt_cov_error"] < 1e-8
    ns = 1500
    acc = {}
    lags = [(0, 0, 0), (3, 0, 0), (0, 4, 0), (0, 3, 3), (5, 10, 7)]
    for s in range(ns):
        W = nz.sample(9000 + s, dtype=np.float64)
        for L in lags:
            acc.setdefault(L, []).append(W[0, 0, 0] * W[L])
    from strwave.covariance import laplace_cutoff_riesz, smoothed_riesz
    for L, v in acc.items():
        v = np.array(v)
        tgt = (laplace_cutoff_riesz(np.array([L[0] * 0.05]), 0.5, 0.01)[0]
               * smoothed_riesz(np.array([np.hypot(L[1], L[2]) * 0.05]), 0.5, 0.01, dim=2)[0])
        assert abs(v.mean() - tgt) < 4.5 * v.std() / np.sqrt(ns), (L, v.mean(), tgt)


def test_coupled_family_2d_joint_law():
    from strwave.covariance import laplace_cutoff_riesz, smoothed_riesz
    from strwave.noise import coupled_family_2d
    widths = [(0.2, 0.04), (0.1, 0.01)]
    nt, dt, n, dx = 5, 0.05, 13, 0.05
    ns = 1500
    acc = {}
    lags = [(0, 0, 0), (2, 3, 1), (4, 12, 12)]
    for s in range(ns):
        fam = [W for _, _, W, _ in coupled_family_2d(s, nt, dt, n, dx, 0.5, 0.5, widths,
                                                     workers=1, dtype=np.float64)]
        for i in range(2):
            for j in range(2):
                for L in lags:
                    acc.setdefault((i, j, L), []).append(fam[i][0, 0, 0] * fam[j][L])
    for (i, j, L), v in acc.items():
        v = np.array(v)
        d = max(widths[i][0], widths[j][0])
        tgt = (laplace_cutoff_riesz(np.array([L[0] * dt]), 0.5, d)[0]
               * smoothed_riesz(np.array([np.hypot(L[1], L[2]) * dx]), 0.5,
                                (widths[i][1] + widths[j][1]) / 2, dim=2)[0])
        assert abs(v.mean() - tgt) < 4.5 * v.std() / np.sqrt(ns), (i, j, L, v.mean(), tgt)


def test_gaussian_pair_2d_cross_covariance():
    from strwave.covariance import smoothed_riesz
    from strwave.noise import gaussian_pair_2d
    sig = (0.2, 0.1)
    nt, dt, n, dx = 6, 0.05, 9, 0.05
    ns = 1500
    acc = {}
    lags = [(0, 0, 0), (2, 3, 1), (5, 8, 8)]
    for s in range(ns):
        f, rep = gaussian_pair_2d(s, nt, dt, n, dx, 0.5, 0.5, sig, workers=1)
        for i in range(2):
            for j in range(2):
                for L in lags:
                    acc.setdefault((i, j, L), []).append(f[sig[i]][0, 0, 0] * f[sig[j]][L])
    # tiny grid: the embedding is only accurate to the reported error (about 1e-2)
    err = max(rep["cross_covariance"]["0.2 with 0.1"]["product_rel_error"],
              *(w["time_clip_cov_error"] + w["space_clip_cov_error"] for w in rep["widths"].values()))
    for (i, j, L), v in acc.items():
        v = np.array(v)
        vbar = (sig[i]**2 + sig[j]**2) / 2
        tgt = (smoothed_riesz(np.array([L[0] * dt]), 0.5, vbar)[0]
               * smoothed_riesz(np.array([np.hypot(L[1], L[2]) * dx]), 0.5, vbar, dim=2)[0])
        z0 = smoothed_riesz(np.array([0.0]), 0.5, vbar)[0] * smoothed_riesz(np.array([0.0]), 0.5, vbar, dim=2)[0]
        assert abs(v.mean() - tgt) < 4.5 * v.std() / np.sqrt(ns) + err * z0, (i, j, L, v.mean(), tgt)
