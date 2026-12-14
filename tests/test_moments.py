import numpy as np
import pytest
from scipy import integrate

from strwave import moments as M


def test_phi_matches_book_step1():
    # Book, proof of P:riesz-small, Step 1 (c_alpha = 1, alpha = 1/2)
    a = 0.5
    for s, r in [(0.3, 0.7), (1.0, 1.0), (0.2, 0.05)]:
        f = lambda w: abs(w)**(-a) * M._overlap(w, s, r) / 4
        val = sum(integrate.quad(f, lo, hi, limit=200)[0]
                  for lo, hi in [(-(s + r), 0), (0, s + r)])
        book = ((s + r)**(2 - a) - abs(s - r)**(2 - a)) / (2 * (1 - a) * (2 - a))
        assert val == pytest.approx(book, rel=1e-6)


def test_book_values_alpha_half():
    assert M.ex2_book(1.0, 0.5, 0.5) == pytest.approx(1 / 3)
    # E X_1^2(1) by a second route: double integral of |a-b|^-a0 Phi(a, b)
    a0 = a = 0.5
    Phi = lambda s, r: ((s + r)**(2 - a) - abs(s - r)**(2 - a)) / (2 * (1 - a) * (2 - a))
    # substitute a = b + v**2 to remove the diagonal singularity: dv-weight 2v * v^-1
    g = lambda v, b: 2 * v * (v * v)**(-a0) * Phi(b + v * v, b)
    val = 2 * integrate.dblquad(g, 0, 1, lambda b: 0, lambda b: np.sqrt(1 - b),
                                epsabs=1e-11, epsrel=1e-10)[0]
    assert M.ex1sq_book(1.0, a0, a) == pytest.approx(val, rel=1e-7)


def test_scaling_in_t():
    for t in [0.3, 0.7]:
        assert M.ex1sq_book(t, 0.5, 0.5) == pytest.approx(M.ex1sq_book(1, 0.5, 0.5) * t**3, rel=1e-9)


def test_smoothed_tends_to_book_with_rates():
    # Book's temporal cutoff kappa_delta, delta = sigma, eps = sigma^2, t = 1.
    # Observed: the E X_2 deficit is O(delta), the E X_1^2 deficit O(delta^(1/2)).
    d2, d1 = [], []
    for d in [0.01, 0.005, 0.0025, 0.00125]:
        d2.append(1 - M.ex2_smoothed(1.0, 0.5, 0.5, d, d * d) / M.ex2_book(1.0, 0.5, 0.5))
        d1.append(1 - M.ex1sq_smoothed(1.0, 0.5, 0.5, d, d * d) / M.ex1sq_book(1.0, 0.5, 0.5))
    assert all(x > 0 for x in d1 + d2)
    r2 = np.log2(np.array(d2[:-1]) / np.array(d2[1:]))
    r1 = np.log2(np.array(d1[:-1]) / np.array(d1[1:]))
    assert np.all(np.abs(r2 - 1) < 0.05) and np.all(np.abs(r1 - 0.5) < 0.02)
    assert d2[-1] < 0.005 and d1[-1] < 0.04


def test_heat_time_regularisation_tends_to_book():
    for t in [0.5, 1.0]:
        e = M.ex1sq_smoothed(t, 0.5, 0.5, 0.0025**2, 0.0025**2, time_reg="heat")
        assert abs(e / M.ex1sq_book(t, 0.5, 0.5) - 1) < 0.003


def test_smoothed_scaling_invariance():
    # coefficient(t, sigma) = t^beta f(sigma / t), beta = 3 for alpha = alpha_0 = 1/2
    for f in (M.ex2_smoothed, M.ex1sq_smoothed):
        A = f(0.25, 0.5, 0.5, 0.025, 0.025**2)
        B = f(0.5, 0.5, 0.5, 0.05, 0.05**2)
        assert B == pytest.approx(8 * A, rel=1e-8)


def test_quadrature_converged():
    a = M.ex1sq_smoothed(0.5, 0.5, 0.5, 0.01, 1e-4)
    b = M.ex1sq_smoothed(0.5, 0.5, 0.5, 0.01, 1e-4, n=128, nb=96)
    assert a == pytest.approx(b, rel=1e-10)


def test_normalisation_riesz_static_remark():
    # Book, Remark R:riesz-static: at alpha_0 -> 0 the total order-two coefficient
    # E X_1^2 + 2 E X_2 at t = 1 is c 2^(3-a) / ((1-a)(2-a)(3-a)(4-a)).
    for a in [0.3, 0.5, 0.8]:
        total = M.ex1sq_book(1.0, 0.0, a) + 2 * M.ex2_book(1.0, 0.0, a)
        assert total == pytest.approx(2**(3 - a) / ((1 - a) * (2 - a) * (3 - a) * (4 - a)), rel=1e-9)
    # and with c = (1 - a)/2 it tends to the white-space value 1/3 as a -> 1
    a = 0.999
    c = (1 - a) / 2
    total = M.ex1sq_book(1.0, 0.0, a, c) + 2 * M.ex2_book(1.0, 0.0, a, c)
    assert total == pytest.approx(1 / 3, rel=2e-3)
    # the remark's double integral: int_[0,1]^2 (s+r)^(2-a) - |s-r|^(2-a) = (2^(4-a) - 4)/((3-a)(4-a))
    from scipy import integrate
    a = 0.5
    val = integrate.dblquad(lambda r, s: (s + r)**(2 - a) - abs(s - r)**(2 - a), 0, 1, 0, 1)[0]
    assert val == pytest.approx((2**(4 - a) - 4) / ((3 - a) * (4 - a)), rel=1e-8)
