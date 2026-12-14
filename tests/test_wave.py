import numpy as np
import pytest

from strwave.wave import leapfrog_1d


def run(Vfun, u0fun, T, dx):
    L = 2 * np.pi
    x = np.arange(0, L, dx)
    nt = int(np.ceil(T / (dx / 2))) + 1
    dt = T / (nt - 1)
    t, U = leapfrog_1d(u0fun(x), lambda n: Vfun(n * dt, x), dt, dx, nt=nt, save_every=nt - 1)
    return t[-1], x, U[-1]


@pytest.mark.parametrize("c", [0.7, -0.7])
def test_constant_potential(c):
    T = 2.0
    exact = np.cosh(np.sqrt(c) * T) if c > 0 else np.cos(np.sqrt(-c) * T)
    errs = []
    for dx in [2 * np.pi / 64, 2 * np.pi / 128]:
        t, x, u = run(lambda t, x: c + 0 * x, lambda x: np.ones_like(x), T, dx)
        assert t == pytest.approx(T)
        errs.append(np.abs(u - exact).max())
    assert errs[1] < 1e-4
    assert 3.6 < errs[0] / errs[1] < 4.4


def test_time_potential():
    T = 1.5
    errs = []
    for dx in [2 * np.pi / 64, 2 * np.pi / 128]:
        t, x, u = run(lambda t, x: 1 + t**2 + 0 * x, lambda x: np.ones_like(x), T, dx)
        errs.append(np.abs(u - np.exp(T**2 / 2)).max())
    assert 3.6 < errs[0] / errs[1] < 4.4


def test_space_time_potential():
    a, T = 0.5, 1.5
    V = lambda t, x: 1 + t**2 + a * np.cos(x) / (1 + a * np.cos(x))
    errs = []
    for dx in [2 * np.pi / 64, 2 * np.pi / 128, 2 * np.pi / 256]:
        t, x, u = run(V, lambda x: 1 + a * np.cos(x), T, dx)
        errs.append(np.abs(u - np.exp(T**2 / 2) * (1 + a * np.cos(x))).max())
    assert 3.6 < errs[0] / errs[1] < 4.4
    assert 3.6 < errs[1] / errs[2] < 4.4
