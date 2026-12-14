"""Order-two moment coefficients in dimension one (book, Proposition P:riesz-small).

Normalisation (book, Section S:G1): G(s, y) = 1/2 1{|y| < s}, covariance
|s - r|^(-alpha_0) gamma(y - z) with gamma(y) = c_alpha |y|^(-alpha).  Our
noise has amplitude 1, so c_alpha = 1.  The wave equation
u_tt = u_xx + u W in d = 1 has exactly this Green function, so the expansion
u = 1 + X_1 + X_2 + ... of the book applies with these constants, and

    E u(t, x)      = 1 + E X_2 + O(t^(2 beta)),
    E u(t, x)^2    = 1 + E X_1^2 + 2 E X_2 + O(t^(2 beta)),   beta = 4 - alpha - alpha_0.

``*_book`` are the zero-width values of E:riesz-two.  ``*_smoothed`` are the
same two coefficients for the regularised noise of covariance k_t(s - r) k_x(y - z)
with k_t the book's kappa_delta (default; width_t = delta) or a Gaussian-smoothed
kernel (time_reg = "heat"; width_t = variance) and k_x = p_(2 eps) * |.|^(-alpha)
(see covariance.py), computed by quadrature from

    E X_2   = int_0^t k_t(v) K(v) (t - v)^2 / 2 dv,        K(v) = int_0^v k_x(w) dw,
    E X_1^2 = int_0^t int_0^t k_t(a - b) Phi(a, b) da db,
    Phi(a, b) = 1/4 int k_x(w) |[-a, a] cap [w - b, w + b]| dw.

At width zero these reduce to the book's formulas (tests/test_moments.py).
"""

import numpy as np
from scipy import integrate

from .covariance import laplace_cutoff_riesz, smoothed_riesz


def ex2_book(t, a0, a, c=1.0):
    return c * t**(4 - a - a0) / ((1 - a) * (2 - a - a0) * (3 - a - a0) * (4 - a - a0))


def ex1sq_book(t, a0, a, c=1.0):
    f = lambda v: v**(-a0) * (((2 * t - v)**(3 - a) - v**(3 - a)) / (2 * (3 - a))
                              - (t - v) * v**(2 - a))
    val = integrate.quad(f, 0, t, limit=400)[0]
    return c / ((1 - a) * (2 - a)) * val


def _overlap(w, a, b):
    """Length of [-a, a] intersected with [w - b, w + b]."""
    return np.clip(np.minimum(a, w + b) - np.maximum(-a, w - b), 0, None)


def _gauss_legendre(lo, hi, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (hi - lo) * x + 0.5 * (hi + lo), 0.5 * (hi - lo) * w


def _panels(lo, hi, breaks, n):
    """Composite Gauss-Legendre nodes on [lo, hi] split at the given breaks."""
    pts = sorted({lo, hi, *[b for b in breaks if lo < b < hi]})
    xs, ws = [], []
    for p, q in zip(pts, pts[1:]):
        x, w = _gauss_legendre(p, q, n)
        xs.append(x)
        ws.append(w)
    return np.concatenate(xs), np.concatenate(ws)


class _Moments:
    """Tables I0(x) = int_0^x k_x, I1(x) = int_0^x w k_x(w) dw on [0, xmax].

    Built by 8-point Gauss-Legendre on each table interval (spacing sigma/20
    near the origin, growing geometrically), interpolated by cubic Hermite
    splines with the exact derivatives k_x and w k_x.
    """

    def __init__(self, a, var_x, xmax):
        from scipy.interpolate import CubicHermiteSpline
        sx = np.sqrt(var_x)
        self.kx = lambda w: smoothed_riesz(w, a, var_x)
        h0 = sx / 20
        pts = [0.0]
        while pts[-1] < xmax:
            pts.append(pts[-1] + max(h0, 0.002 * pts[-1]))
        pts = np.array(pts)
        g, gw = np.polynomial.legendre.leggauss(8)
        lo, hi = pts[:-1, None], pts[1:, None]
        nodes = 0.5 * (hi - lo) * g + 0.5 * (hi + lo)
        wts = 0.5 * (hi - lo) * gw
        kv = self.kx(nodes.ravel()).reshape(nodes.shape)
        I0 = np.concatenate([[0.0], np.cumsum((wts * kv).sum(1))])
        I1 = np.concatenate([[0.0], np.cumsum((wts * nodes * kv).sum(1))])
        kp = self.kx(pts)
        self.I0 = CubicHermiteSpline(pts, I0, kp)
        self.I1 = CubicHermiteSpline(pts, I1, pts * kp)

    def phi(self, A, B):
        """Phi(A, B) for A >= B >= 0 (arrays)."""
        d, s_ = A - B, A + B
        I0d, I0s = self.I0(d), self.I0(s_)
        return 0.25 * (4 * B * I0d + 2 * (s_ * (I0s - I0d) - (self.I1(s_) - self.I1(d))))


def _time_kernel(a0, width_t, time_reg):
    """(kernel, scale): the book's kappa_delta (width_t = delta, a time) or,
    with time_reg = "heat", the Gaussian-smoothed kernel (width_t = variance)."""
    if time_reg == "book":
        return (lambda v: laplace_cutoff_riesz(v, a0, width_t)), width_t
    if time_reg == "heat":
        return (lambda v: smoothed_riesz(v, a0, width_t)), np.sqrt(width_t)
    raise ValueError(time_reg)


def ex2_smoothed(t, a0, a, width_t, var_x, n=64, time_reg="book"):
    tab = _Moments(a, var_x, t)
    ktf, st = _time_kernel(a0, width_t, time_reg)
    v, wv = _panels(0.0, t, [st * j for j in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)], n)
    kt = ktf(v)
    return float(np.sum(wv * kt * tab.I0(v) * (t - v)**2 / 2))


def ex1sq_smoothed(t, a0, a, width_t, var_x, n=64, nb=48, time_reg="book"):
    tab = _Moments(a, var_x, 2 * t)
    ktf, st = _time_kernel(a0, width_t, time_reg)
    v, wv = _panels(0.0, t, [st * j for j in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)], n)
    g, gw = np.polynomial.legendre.leggauss(nb)
    # inner variable b in (0, t - v)
    B = 0.5 * (t - v)[:, None] * (g + 1)
    WB = 0.5 * (t - v)[:, None] * gw
    inner = (WB * tab.phi(B + v[:, None], B)).sum(1)
    return float(2 * np.sum(wv * ktf(v) * inner))
