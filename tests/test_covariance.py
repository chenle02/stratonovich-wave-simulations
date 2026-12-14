import mpmath as mp
import numpy as np
import pytest
from scipy import integrate, special

from strwave.covariance import riesz_spectral_constant, smoothed_riesz


def mp_value(r, a, var, dim):
    s = mp.sqrt(2 * var)
    z = mp.mpf(r) ** 2 / (2 * s**2)
    if dim == 1:
        pref = s**(-a) * 2**(-a / 2) * mp.gamma((1 - a) / 2) / mp.sqrt(mp.pi)
        return float(pref * mp.hyp1f1(a / 2, 0.5, -z))
    pref = s**(-a) * 2**(-a / 2) * mp.gamma(1 - a / 2)
    return float(pref * mp.hyp1f1(a / 2, 1, -z))


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("a", [0.25, 0.5, 0.75])
def test_closed_form_against_mpmath(a, dim):
    var = 0.01
    for r in [0, 1e-3, 0.05, 0.2, 1.0, 3.4, 10.0, 60.0]:
        got = float(smoothed_riesz(np.array([r]), a, var, dim)[0])
        assert got == pytest.approx(mp_value(r, a, var, dim), rel=1e-9)


@pytest.mark.parametrize("r", [0.0, 0.07, 0.3, 2.0])
def test_closed_form_against_quadrature_1d(r):
    # (|.|^-a * p_{2 var})(r) by direct integration
    a, var = 0.5, 0.01
    v2 = 2 * var
    f = lambda y: abs(y)**(-a) * np.exp(-(r - y)**2 / (2 * v2)) / np.sqrt(2 * np.pi * v2)
    pts = sorted({0.0, r})
    val = sum(integrate.quad(f, lo, hi, limit=400, points=None)[0]
              for lo, hi in [(-np.inf, pts[0])] + list(zip(pts, pts[1:])) + [(pts[-1], np.inf)])
    assert smoothed_riesz(np.array([r]), a, var)[0] == pytest.approx(val, rel=1e-7)


def test_unsmoothed_limit():
    r = np.array([0.5, 1.0, 4.0])
    for var in [1e-4, 1e-6]:
        assert np.allclose(smoothed_riesz(r, 0.5, var), r**-0.5, rtol=1e-3)


def test_spectral_constant_1d():
    # int e^{i xi x}|xi|^(a-1) d xi = 2 Gamma(a) cos(pi a/2) |x|^-a
    for a in [0.3, 0.5, 0.8]:
        C = riesz_spectral_constant(a, 1)
        assert C * 2 * special.gamma(a) * np.cos(np.pi * a / 2) == pytest.approx(1.0)


def test_book_time_cutoff_closed_form_half():
    # For a = 1/2: kappa_delta(u) = erf(sqrt(|u|/delta)) / sqrt(|u|), 2/sqrt(pi delta) at 0.
    from scipy.special import erf
    from strwave.covariance import laplace_cutoff_riesz
    for d in [0.1, 0.0125, 0.001]:
        u = np.array([1e-9, 1e-4, 0.01, 0.3, 2.0, 40.0])
        assert np.allclose(laplace_cutoff_riesz(u, 0.5, d), erf(np.sqrt(u / d)) / np.sqrt(u),
                           rtol=1e-13)
        assert np.isclose(laplace_cutoff_riesz(np.array([0.0]), 0.5, d)[0],
                          2 / np.sqrt(np.pi * d), rtol=1e-14)
