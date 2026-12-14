import numpy as np
import pytest
import scipy.fft as sfft

from strwave.noise import SmoothedRieszNoise1D, fourier_white


def make(nt=33, nx=65, dt=0.05, dx=0.05, sig=0.1, pad=2.0, smooth=True):
    return SmoothedRieszNoise1D(nt, dt, nx, dx, 0.5, 0.5, sig**2, sig**2,
                                pad=pad, smooth=smooth, workers=1)


@pytest.mark.parametrize("pad,smooth", [(1.0, False), (2.0, True)])
def test_embedding_reproduces_target(pad, smooth):
    nz = make(pad=pad, smooth=smooth)
    # Unclipped circulant reproduces c exactly on the used lags.
    ct = sfft.ifft(nz.lam_t).real
    assert np.allclose(ct[: nz.nt], nz.target_cov_t(np.arange(nz.nt)), rtol=1e-12, atol=1e-12)
    cx = sfft.ifft(nz.lam_x).real
    assert np.allclose(cx[: nz.nx], nz.target_cov_x(np.arange(nz.nx)), rtol=1e-12, atol=1e-12)
    # Clipping the few negative eigenvalues changes it by a computed small amount.
    rep = nz.check_embedding(tol=1e-3)
    assert rep["time_clip_cov_error"] < 1e-3 and rep["space_clip_cov_error"] < 1e-3


def test_embedding_error_production_grid():
    for sig in [0.4, 0.1, 0.025]:
        nz = SmoothedRieszNoise1D(1601, 0.005, 4801, 0.005, 0.5, 0.5, sig**2, sig**2, workers=4)
        rep = nz.check_embedding(tol=1e-6)
        assert rep["time_min_over_max"] > -1e-6 and rep["space_min_over_max"] > -1e-6


def test_empirical_covariance():
    nz = make(nt=17, nx=33)
    nsamp = 4000
    rng = np.random.default_rng(0)
    W = np.stack([nz.sample(rng.standard_normal(nz.shape_emb)
                            + 1j * rng.standard_normal(nz.shape_emb))
                  for _ in range(nsamp)])
    for lt, lx in [(0, 0), (0, 5), (3, 0), (4, 7), (16, 32)]:
        prod = W[:, 0, 0] * W[:, lt, lx]
        est, se = prod.mean(), prod.std() / np.sqrt(nsamp)
        target = nz.target_cov_t(np.array([lt]))[0] * nz.target_cov_x(np.array([lx]))[0]
        assert abs(est - target) < 4.5 * se, (lt, lx, est, target, se)


def test_coupled_family_joint_law():
    from strwave.covariance import laplace_cutoff_riesz, smoothed_riesz
    from strwave.noise import coupled_family_1d
    widths = [(0.2, 0.2**2), (0.1, 0.1**2), (0.05, 0.05**2)]
    nt, dt, nx, dx = 9, 0.05, 17, 0.05
    ns = 3000
    acc = {}
    lags = [(0, 0), (2, 3), (8, 16)]
    for s_ in range(ns):
        fam = [W for _, _, W, _ in coupled_family_1d(s_, nt, dt, nx, dx, 0.5, 0.5, widths, workers=1)]
        for i in range(3):
            for j in range(3):
                for L in lags:
                    acc.setdefault((i, j, L), []).append(fam[i][0, 0] * fam[j][L])
    for (i, j, L), v in acc.items():
        v = np.array(v)
        d = max(widths[i][0], widths[j][0])
        tgt = (laplace_cutoff_riesz(np.array([L[0] * dt]), 0.5, d)[0]
               * smoothed_riesz(np.array([L[1] * dx]), 0.5, (widths[i][1] + widths[j][1]) / 2)[0])
        assert abs(v.mean() - tgt) < 4.5 * v.std() / np.sqrt(ns), (i, j, L, v.mean(), tgt)




def test_sample_pair_independent_parts():
    nz = make(nt=9, nx=17)
    ns = 4000
    R, I = [], []
    for s in range(ns):
        a, b = nz.sample_pair(fourier_white(500 + s, nz.shape_emb))
        R.append(a)
        I.append(b)
    R, I = np.array(R), np.array(I)
    c0 = nz.target_cov_t(np.array([0]))[0] * nz.target_cov_x(np.array([0]))[0]
    for (lt, lx) in [(0, 0), (2, 3), (8, 16)]:
        target = nz.target_cov_t(np.array([lt]))[0] * nz.target_cov_x(np.array([lx]))[0]
        for A, B, tgt in [(R, R, target), (I, I, target), (R, I, 0.0)]:
            prod = A[:, 0, 0] * B[:, lt, lx]
            se = prod.std() / np.sqrt(ns)
            assert abs(prod.mean() - tgt) < 4.5 * se


def test_batched_leapfrog_matches_single():
    from strwave.wave import leapfrog_1d
    nz = make(nt=33, nx=65)
    a, b = nz.sample_pair(fourier_white(7, nz.shape_emb))
    one = leapfrog_1d(np.ones(65), a, 0.05, 0.1)[1]
    V = np.stack([a, b], axis=1)                     # (nt, 2, nx)
    both = leapfrog_1d(np.ones((2, 65)), V, 0.05, 0.1)[1]
    assert np.array_equal(both[:, 0], one)


def test_fourier_pair_cross_error():
    from strwave.noise import SmoothedRieszNoise1D, fourier_pair_cross_error
    mk = lambda s: SmoothedRieszNoise1D(201, 0.025, 401, 0.025, 0.5, 0.5, s * s, s * s,
                                        workers=1, time_reg="heat")
    n1, n2 = mk(0.1), mk(0.05)
    same = fourier_pair_cross_error(n1, mk(0.1))
    r1 = n1.eig_report()
    # equal widths: the cross covariance is the sampled covariance itself
    assert abs(same["time_rel_error"] - r1["time_clip_cov_error"]) < 1e-12
    assert abs(same["space_rel_error"] - r1["space_clip_cov_error"]) < 1e-12
    e = fourier_pair_cross_error(n1, n2)
    assert e["product_rel_error"] < 1e-3



def test_blocked_sampling_equals_full():
    from strwave.noise import SmoothedRieszNoise1D, coupled_family_1d
    nz = SmoothedRieszNoise1D(41, 0.01, 61, 0.02, 0.5, 0.5, 0.02, 0.001, workers=1)
    ss = np.random.SeedSequence(7)
    a, b = ss.spawn(2)
    xi = (np.random.default_rng(a).standard_normal(nz.shape_emb)
          + 1j * np.random.default_rng(b).standard_normal(nz.shape_emb))
    full = nz.sample(xi)
    blk = nz.sample_rng(np.random.default_rng(a), np.random.default_rng(b), block=7)
    assert np.abs(full - blk).max() < 1e-12 * np.abs(full).max()
    w = [(0.05, 0.001), (0.02, 0.001)]
    f1 = [W for _, _, W, _ in coupled_family_1d(3, 41, 0.01, 61, 0.02, 0.5, 0.5, w, workers=1)]
    f2 = [W for _, _, W, _ in coupled_family_1d(3, 41, 0.01, 61, 0.02, 0.5, 0.5, w, workers=1,
                                                blocked=True)]
    for x, y in zip(f1, f2):
        assert np.abs(x - y).max() < 1e-12 * np.abs(x).max()
