"""Covariances of the regularised Riesz noise.

The noise W has covariance |s - t|^(-alpha_0) * |x - y|^(-alpha) (amplitude 1,
as in the book's displayed covariance).  Two regularisations are implemented,
named by what they do in time:

* the book's (E:pairing-source-covariance): in time the Laplace cutoff
  kappa_delta (``laplace_cutoff_riesz`` below; delta is a time), in space W
  convolved with p_eps, the centred Gaussian density of covariance eps;
* Gaussian: W convolved with Gaussian mollifiers in time AND space,
  ``smoothed_riesz`` in both factors (the variable is the mollifier variance).
  This is not the book's regularisation in time.

In both, a factor smoothed by a Gaussian mollifier of variance v is

    k_{a, v}(r) = (|.|^(-a) * p_{2v})(r) = E | r + sqrt(2 v) Z |^(-a),

with Z standard normal.  For 0 < a < 1 this expectation has the closed form

    E|m + s Z|^(-a) = s^(-a) 2^(-a/2) Gamma((1-a)/2) / sqrt(pi)
                      * 1F1(a/2; 1/2; -m^2 / (2 s^2)).

In space dimension two the spatial factor is the radial function
E|x + sqrt(2 v) Z_2|^(-a) with Z_2 standard normal in R^2, given by
s^(-a) 2^(-a/2) Gamma(1 - a/2) 1F1(a/2; 1; -|x|^2/(2 s^2)).
"""

import numpy as np
from scipy import special

# Beyond this value of z = m^2/(2 s^2) we use the large-z asymptotic series of
# 1F1 instead of scipy's evaluation.
_Z_SWITCH = 600.0


def _abs_moment_neg(m, s, a, dim):
    """E|m + s Z|^(-a), Z standard normal in R^dim, m a radius (array)."""
    m = np.abs(np.asarray(m, dtype=float))
    z = m**2 / (2.0 * s**2)
    if dim == 1:
        b = 0.5
        pref = s**(-a) * 2.0**(-a / 2) * special.gamma((1 - a) / 2) / np.sqrt(np.pi)
    elif dim == 2:
        b = 1.0
        pref = s**(-a) * 2.0**(-a / 2) * special.gamma(1 - a / 2)
    else:
        raise ValueError("dim must be 1 or 2")
    out = np.empty_like(m)
    small = z <= _Z_SWITCH
    out[small] = pref * special.hyp1f1(a / 2, b, -z[small])
    # Large z: E|m + sZ|^(-a) = m^(-a) * sum_k (a/2)_k (a/2-b+1)_k / k! * z^(-k)   (DLMF 13.7.2, argument -z)
    zl = z[~small]
    if zl.size:
        a1, b1 = a / 2, a / 2 - b + 1
        term = np.ones_like(zl)
        total = np.ones_like(zl)
        for k in range(1, 8):
            term = term * (a1 + k - 1) * (b1 + k - 1) / k / zl
            total = total + term
        out[~small] = m[~small]**(-a) * total
    return out


def smoothed_riesz(r, a, var, dim=1):
    """Covariance at lag r of the Riesz kernel |.|^(-a) smoothed by p_var.

    ``var`` is the variance of the mollifier p_var applied to the noise; the
    covariance is the kernel convolved with p_{2 var}.  For var = 0 this is the
    unsmoothed kernel |r|^(-a) (infinite at r = 0).
    """
    r = np.asarray(r, dtype=float)
    if var == 0:
        with np.errstate(divide="ignore"):
            return np.abs(r)**(-a)
    return _abs_moment_neg(r, np.sqrt(2.0 * var), a, dim)


def riesz_spectral_constant(a, dim=1):
    """Constant C with |x|^(-a) = C * int e^{i xi.x} |xi|^(a-dim) d xi in R^dim.

    C |xi|^(a-dim) is the density of the spectral measure mu in the book's
    convention Gamma = int e^{i xi x} mu(d xi).  Not used by the sampler, which
    works with the covariance itself; kept for the record and for tests.
    """
    return special.gamma((dim - a) / 2) / (
        2.0**a * np.pi**(dim / 2) * special.gamma(a / 2))


# ---------------------------------------------------------------------------
# The book's temporal regularisation (combined.tex, E:pairing-source-covariance,
# after the source's (2.11) and (2.24)): a cutoff of the Laplace representation
#     |u|^(-a) = Gamma(a)^(-1) int_0^infty e^(-lambda |u|) lambda^(a-1) d lambda
# at lambda = 1/delta,
#     kappa_delta(u) = Gamma(a)^(-1) int_0^(1/delta) e^(-lambda |u|) lambda^(a-1) d lambda
#                    = |u|^(-a) P(a, |u| / delta),
# with P the regularised lower incomplete gamma function; kappa_delta(0) =
# delta^(-a) / Gamma(a + 1).  It is a mixture of exponential covariances, so it
# is positive definite, and the time path it gives is continuous but not
# differentiable.  Fields at two cutoffs are coupled by a common prefix:
# Cov(Y_delta1(s), Y_delta2(t)) = kappa_(max(delta1, delta2))(s - t).
# ---------------------------------------------------------------------------

def laplace_cutoff_riesz(u, a, delta):
    """kappa_delta(u) = |u|^(-a) P(a, |u|/delta); delta = 0 gives |u|^(-a)."""
    u = np.abs(np.asarray(u, dtype=float))
    if delta == 0:
        with np.errstate(divide="ignore"):
            return u**(-a)
    out = np.empty_like(u)
    z = u == 0
    out[z] = delta**(-a) / special.gamma(a + 1)
    out[~z] = u[~z]**(-a) * special.gammainc(a, u[~z] / delta)
    return out


def laplace_band_riesz(u, a, delta_small, delta_large):
    """kappa_(delta_small) - kappa_(delta_large), delta_small < delta_large.

    The covariance of the Laplace modes lambda in (1/delta_large, 1/delta_small],
    written with upper incomplete gammas Q to avoid cancellation:
    |u|^(-a) (Q(a, |u|/delta_large) - Q(a, |u|/delta_small)).
    """
    if not delta_small < delta_large:
        raise ValueError("need delta_small < delta_large")
    u = np.abs(np.asarray(u, dtype=float))
    out = np.empty_like(u)
    z = u == 0
    out[z] = (delta_small**(-a) - delta_large**(-a)) / special.gamma(a + 1)
    uu = u[~z]
    out[~z] = uu**(-a) * (special.gammaincc(a, uu / delta_large)
                          - special.gammaincc(a, uu / delta_small))
    return out
