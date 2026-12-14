import numpy as np

from strwave import moments as Mo
from strwave.noise import SmoothedRieszNoise1D, fourier_white
from strwave.wave import box_halfwidth, leapfrog_1d
from strwave.wick import group_observations


def test_complex_run_equals_real_run_on_real_input():
    rng = np.random.default_rng(0)
    nt, nx, dx = 200, 300, 0.02
    V = rng.standard_normal((nt, nx))
    _, Ur = leapfrog_1d(np.ones(nx), V, dx / 2, dx)
    _, Uc = leapfrog_1d(np.ones(nx, dtype=complex), V.astype(complex), dx / 2, dx)
    assert Ur.dtype == np.float64 and Uc.dtype == np.complex128
    assert np.array_equal(Uc.real, Ur) and not Uc.imag.any()


def groups(G, seed0, T=0.3, X=2.0, dx=0.01, sig=0.05):
    dt = dx / 2
    nt = int(round(T / dt)) + 1
    half = int(np.ceil(box_halfwidth(X, T, dx, dt) / dx))
    nx = 2 * half + 1
    x = dx * (np.arange(nx) - half)
    nz = SmoothedRieszNoise1D(nt, dt, nx, dx, 0.5, 0.5, sig**2, sig**2, workers=4,
                              time_reg="heat")
    nz.check_embedding(1e-5)   # short time grid: 6e-6 in time; the production run requires 1e-6
    every = int(round(0.1 / dt))
    obs = [group_observations(*nz.sample_pair(fourier_white(seed0 + g, nz.shape_emb)),
                              dt, dx, np.abs(x) <= X + 1e-12, every) for g in range(G)]
    return obs[0]["t"], {k: np.array([o[k] for o in obs]) for k in obs[0] if k != "t"}


def test_order_two_both_products_and_mean_of_complex_solution():
    """At t = 0.3 (Gaussian smoothing 0.05 in t and x) the Monte Carlo excesses match
    the order-two coefficients at this width: E|u(eta)|^2 - 1 against E X_1^2 (Wick)
    and E u^2 - 1 against E X_1^2 + 2 E X_2 (ordinary), within 4 standard errors plus
    1 percent for the higher orders and the grid; E u(eta) = 1 without rotations."""
    G = 150
    t, O = groups(G, 7_000_000)
    k = int(np.argmin(np.abs(t - 0.3)))
    v = 0.05**2
    ex1 = Mo.ex1sq_smoothed(0.3, 0.5, 0.5, v, v, time_reg="heat")
    ex2 = Mo.ex2_smoothed(0.3, 0.5, 0.5, v, v, time_reg="heat")
    se = lambda A: A.std(ddof=1) / np.sqrt(len(A))
    a, b = O["str_m2"][:, k] - 1, O["sk_m2"][:, k] - 1
    for est, exact in ((a, ex1 + 2 * ex2), (b, ex1)):
        assert abs(est.mean() - exact) < 4 * se(est) + 0.01 * exact, (est.mean(), exact, se(est))
    # the two products differ: the paired difference against 2 E X_2
    d = a - b
    assert abs(d.mean() - 2 * ex2) < 4 * se(d) + 0.01 * (ex1 + 2 * ex2)
    assert d.mean() > 4 * se(d)
    m = O["eta_m1"][:, k] - 1
    for part in (m.real, m.imag):
        assert abs(part.mean()) < 4 * se(part)
