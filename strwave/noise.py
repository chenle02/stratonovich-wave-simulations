"""Sampling of the regularised noise on a space-time grid.

Two time regularisations (see covariance.py): the book's Laplace cutoff
kappa_delta (``time_reg="book"``, the default) and a Gaussian mollifier
(``time_reg="heat"``); in space always a Gaussian mollifier.  A single sampler
reproduces its target covariance on the used lags up to the clipping error
that ``eig_report`` states.

Method: circulant embedding.  On a grid of n_t times (step dt) and n_x points
(step dx), the covariance of the regularised noise is the product
k_t(lag_t) * k_x(lag_x) of two stationary kernels (see covariance.py).  Each
kernel is written on a periodic grid of M >= 2 (n - 1) points as the even
sequence c[j] = k(min(j, M - j) * h).  If the discrete Fourier transform
lambda of this sequence is nonnegative, then

    Y = FFT( sqrt(lambda / M) * xi ),   xi = Z_1 + i Z_2,

with Z_1, Z_2 independent standard normal arrays, has real part whose
restriction to the first n points has the target covariance at every lag
0, h, ..., (n - 1) h.  Nothing is periodised on the lags that are used, and no
zero mode is modified.  When some lambda are slightly negative they are set to
zero (below), and the sample is exact up to that stated clipping error.  In
two dimensions the embedding is the tensor product of the two embeddings, so
its eigenvalues are lambda_t (x) lambda_x.

Smooth continuation.  The kernel is needed only on the lags 0 .. R with
R = (n - 1) h.  On a padded embedding (M h / 2 = pad * R, pad = 2 by default)
we replace it on (R, M h / 2] by the quartic that matches the kernel and its
first two derivatives at R and has vanishing first and third derivatives at
M h / 2, so that the even periodic extension has no kink there.  This does
not touch any lag that is used.  Without it, the slope kink of the long-range
kernel at M h / 2 makes some eigenvalues negative (relative size up to 1e-5),
and clipping them perturbs the covariance by up to 4e-4 of the variance and
adds a small grid-scale rough component.  With it, the negative eigenvalues
are at most about 2e-7 of the largest for the widths and grids used here.
Any that remain are set to zero; the covariance actually sampled is the
circulant with the clipped eigenvalues, which we compute exactly, and
``eig_report`` gives its largest deviation from the target on the used lags,
relative to the variance.  ``check_embedding`` refuses a sampler whose
deviation exceeds the tolerance.

Coupling.
* Across widths, book's regularisation: ``coupled_family_1d`` /
  ``coupled_family_2d`` target the book's joint law (common-prefix
  increments in time, heat semigroup in space).  Their accuracy is given by
  the embedding diagnostics of each component and, when the spatial widths
  differ, by the discretised heat convolution, which those diagnostics do not
  measure (it is accurate when sqrt(eps_i - eps_min) is many grid steps, and
  can be off by percents on coarse grids).
* Across widths, Gaussian regularisation: one Fourier white noise weighted by
  the square roots of the spectra at each width.  Each width has its own law
  up to its clipping error; the two-width cross covariance is the circulant
  with eigenvalues sqrt(lambda_1 lambda_2), and ``fourier_pair_cross_error``
  gives its deviation from the continuum target (the kernel smoothed at the
  sum of the two mollifier variances).
* Across grids (refinement in dt and dx): the noise is sampled once on the
  finest grid and a coarser grid takes its restriction W[::2, ::2].  The
  restriction of a sample of the grid law is a sample of the coarser grid
  law, so this coupling adds no error.
"""

import numpy as np
import scipy.fft as sfft

from .covariance import laplace_band_riesz, laplace_cutoff_riesz, smoothed_riesz


def _embedding_eigs(kernel, n, h, M, smooth=True):
    """Eigenvalues of the circulant embedding of size M of kernel on n points.

    Returns (lam, c) with c the embedded first row.  With ``smooth`` and
    M h / 2 > R = (n - 1) h, the lags in (R, M h / 2] carry the quartic
    continuation described in the module docstring.
    """
    if M < 2 * (n - 1):
        raise ValueError("embedding too small")
    j = np.arange(M)
    lag = np.minimum(j, M - j) * h
    c = kernel(lag)
    R, Lh = (n - 1) * h, M * h / 2
    if smooth and Lh > R * (1 + 1e-9):
        e = 1e-3 * R
        k0, kp, km = (kernel(np.array([v]))[0] for v in (R, R + e, R - e))
        c1 = (kp - km) / (2 * e)
        c2 = (kp - 2 * k0 + km) / e**2
        D = Lh - R
        # p(s) = k0 + c1 s + c2 s^2/2 + a3 s^3 + a4 s^4,
        # first and third derivatives of p vanish at s = D.
        a3, a4 = np.linalg.solve(np.array([[3 * D**2, 4 * D**3], [6.0, 24 * D]]),
                                 np.array([-(c1 + c2 * D), 0.0]))
        m = lag > R
        s_ = lag[m] - R
        c[m] = k0 + c1 * s_ + c2 * s_**2 / 2 + a3 * s_**3 + a4 * s_**4
    lam = sfft.fft(c).real
    return lam, c


def fourier_white(seed, shape):
    """Complex Fourier white noise xi = Z_1 + i Z_2 of the given shape."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


class SmoothedRieszNoise1D:
    """Regularised noise on (t, x) in [0, (n_t-1) dt] x [x_0, x_0 + (n_x-1) dx].

    Parameters
    ----------
    a0, a : temporal and spatial exponents alpha_0 and alpha.
    delta : temporal width.  With time_reg = "book" (default) it is the book's
        delta: the Laplace cutoff kappa_delta of E:pairing-source-covariance
        (cutoff frequency 1/delta, a time).  With time_reg = "heat" it is the
        variance of a Gaussian mollifier in time (not the book's family).
    eps : spatial width, the book's eps: W is convolved with p_eps, the
        Gaussian density of covariance eps I, so the spatial covariance is
        p_(2 eps) * |.|^(-alpha).
    kt : optional explicit time covariance (callable of the lag), overriding
        a0/delta/time_reg; used for the independent increments between cutoffs.
    pad : embedding size M = 2 ceil(pad (n - 1)) in each direction (pad >= 1);
        pad > 1 leaves room for the smooth continuation.
    smooth : use the smooth continuation beyond the used lags.
    """

    def __init__(self, nt, dt, nx, dx, a0, a, delta, eps, pad=2.0,
                 smooth=True, workers=8, time_reg="book", kt=None):
        self.nt, self.dt, self.nx, self.dx = nt, dt, nx, dx
        self.a0, self.a, self.delta, self.eps = a0, a, delta, eps
        self.pad, self.smooth, self.workers = pad, smooth, workers
        self.time_reg = "explicit" if kt is not None else time_reg
        self.Mt = 2 * int(np.ceil(pad * (nt - 1)))
        self.Mx = 2 * int(np.ceil(pad * (nx - 1)))
        if kt is None:
            if time_reg == "book":
                kt = lambda r: laplace_cutoff_riesz(r, a0, delta)
            elif time_reg == "heat":
                kt = lambda r: smoothed_riesz(r, a0, delta)
            else:
                raise ValueError(time_reg)
        kx = lambda r: smoothed_riesz(r, a, eps)
        self.kt, self.kx = kt, kx
        self.lam_t, self.ct = _embedding_eigs(kt, nt, dt, self.Mt, smooth)
        self.lam_x, self.cx = _embedding_eigs(kx, nx, dx, self.Mx, smooth)

    @property
    def shape_emb(self):
        return (self.Mt, self.Mx)

    @staticmethod
    def _clip_error(lam, c, n):
        """Max deviation on lags 0..n-1 of the clipped circulant, over c[0]."""
        implied = sfft.ifft(np.clip(lam, 0, None)).real[:n]
        return float(np.abs(implied - c[:n]).max() / c[0])

    def eig_report(self):
        """Embedding diagnostics for each factor.

        min_over_max: smallest eigenvalue over the largest;
        clip_cov_error: largest deviation of the sampled covariance from the
        target on the lags used, relative to the variance of that factor.
        """
        return {
            "time_M": self.Mt,
            "space_M": self.Mx,
            "time_min_over_max": float(self.lam_t.min() / self.lam_t.max()),
            "space_min_over_max": float(self.lam_x.min() / self.lam_x.max()),
            "time_clip_cov_error": self._clip_error(self.lam_t, self.ct, self.nt),
            "space_clip_cov_error": self._clip_error(self.lam_x, self.cx, self.nx),
        }

    def check_embedding(self, tol=1e-5):
        r = self.eig_report()
        if max(r["time_clip_cov_error"], r["space_clip_cov_error"]) > tol:
            raise RuntimeError(f"embedding covariance error above {tol}: {r}")
        return r

    def sample(self, xi):
        """Real field of shape (nt, nx) from Fourier white noise xi (Mt, Mx)."""
        if xi.shape != self.shape_emb:
            raise ValueError(f"xi has shape {xi.shape}, need {self.shape_emb}")
        lt = np.sqrt(np.clip(self.lam_t, 0, None) / self.Mt)
        lx = np.sqrt(np.clip(self.lam_x, 0, None) / self.Mx)
        y = xi * lt[:, None] * lx[None, :]
        y = sfft.fft2(y, workers=self.workers, overwrite_x=True)
        return np.ascontiguousarray(y.real[: self.nt, : self.nx])

    def sample_rng(self, rng_re, rng_im, block=512):
        """Same as sample(xi) with xi = rng_re.standard_normal(shape) + 1j *
        rng_im.standard_normal(shape), without holding the (Mt, Mx) array: the
        x-transform is taken in blocks of rows and only the first n_x columns
        are kept before the t-transform.  Equal to sample(xi) up to rounding."""
        lt = np.sqrt(np.clip(self.lam_t, 0, None) / self.Mt)
        lx = np.sqrt(np.clip(self.lam_x, 0, None) / self.Mx)
        Z = np.empty((self.Mt, self.nx), dtype=complex)
        for k0 in range(0, self.Mt, block):
            k1 = min(self.Mt, k0 + block)
            xb = (rng_re.standard_normal((k1 - k0, self.Mx))
                  + 1j * rng_im.standard_normal((k1 - k0, self.Mx)))
            xb *= lt[k0:k1, None] * lx[None, :]
            Z[k0:k1] = sfft.fft(xb, axis=1, workers=self.workers)[:, : self.nx]
        Z = sfft.fft(Z, axis=0, workers=self.workers, overwrite_x=True)
        return np.ascontiguousarray(Z.real[: self.nt])

    def sample_pair(self, xi):
        """Two independent fields from one transform: real and imaginary parts.

        For xi = Z_1 + i Z_2 the real and imaginary parts of the transform are
        independent, each with the target covariance (Dietrich and Newsam 1997).
        """
        if xi.shape != self.shape_emb:
            raise ValueError(f"xi has shape {xi.shape}, need {self.shape_emb}")
        lt = np.sqrt(np.clip(self.lam_t, 0, None) / self.Mt)
        lx = np.sqrt(np.clip(self.lam_x, 0, None) / self.Mx)
        y = sfft.fft2(xi * lt[:, None] * lx[None, :], workers=self.workers, overwrite_x=True)
        y = y[: self.nt, : self.nx]
        return np.ascontiguousarray(y.real), np.ascontiguousarray(y.imag)

    def target_cov_t(self, lags):
        return self.kt(np.asarray(lags) * self.dt)

    def target_cov_x(self, lags):
        return self.kx(np.asarray(lags) * self.dx)


def _radial_embedding_eigs(kernel, n, h, M, smooth=True):
    """Eigenvalues of the 2-D circulant embedding (M x M) of a radial kernel.

    The used lags are the vectors of a square of n x n points, so radii up to
    R = sqrt(2) (n - 1) h.  On (R, M h / 2] the kernel is replaced by the
    quartic in r that matches it to second order at R and has vanishing first
    and third derivatives at M h / 2; beyond M h / 2 (the corners of the torus)
    it is constant.  The periodic extension is then free of the slope kink.
    Requires M h / 2 > R, i.e. pad > sqrt(2).
    """
    j = np.arange(M)
    l1 = np.minimum(j, M - j) * h
    r = np.hypot(l1[:, None], l1[None, :])
    c = kernel(r)
    R, Lh = np.sqrt(2) * (n - 1) * h, M * h / 2
    if smooth:
        if Lh <= R:
            raise ValueError("pad must exceed sqrt(2) for the smooth continuation")
        e = 1e-3 * R
        k0, kp, km = (kernel(np.array([v]))[0] for v in (R, R + e, R - e))
        c1 = (kp - km) / (2 * e)
        c2 = (kp - 2 * k0 + km) / e**2
        D = Lh - R
        a3, a4 = np.linalg.solve(np.array([[3 * D**2, 4 * D**3], [6.0, 24 * D]]),
                                 np.array([-(c1 + c2 * D), 0.0]))
        m = r > R
        s_ = np.clip(r[m] - R, 0, D)
        c[m] = k0 + c1 * s_ + c2 * s_**2 / 2 + a3 * s_**3 + a4 * s_**4
    lam = sfft.fft2(c, workers=8).real
    return lam, c


class SmoothedRieszNoise2D:
    """Regularised noise on (t, x1, x2): n_t times (dt) by an n x n square (dx).

    Covariance k_t(s - t) K(|x - y|) with K = p_(2 eps) * |.|^(-alpha) in the
    plane and k_t the book's kappa_delta (default) or, with time_reg = "heat",
    a Gaussian-smoothed kernel (delta = variance).  Construction (exact in law up to the reported errors):

    * space: independent fields Y_m with covariance K, from the 2-D circulant
      embedding (two per transform, real and imaginary parts);
    * time: W[n] = sum_m S[n, m] Y_m with S the symmetric square root of the
      n_t x n_t matrix C_t[n, m] = k_t((n - m) dt) (eigenvalues below zero,
      if any, are set to zero; the resulting error of S S^T is reported).

    Then Cov(W[n](x), W[n'](x')) = C_t[n, n'] K(x - x').  One seed fixes the
    white noise of every Y_m, so the same seed gives coupled samples at every
    width (only S and the spatial eigenvalues change).
    """

    def __init__(self, nt, dt, n, dx, a0, a, delta, eps, pad=3.0, workers=8,
                 time_reg="book", kt=None):
        self.nt, self.dt, self.n, self.dx = nt, dt, n, dx
        self.a0, self.a, self.delta, self.eps = a0, a, delta, eps
        self.workers = workers
        self.time_reg = "explicit" if kt is not None else time_reg
        if kt is None:
            if time_reg == "book":
                kt = lambda r: laplace_cutoff_riesz(r, a0, delta)
            elif time_reg == "heat":
                kt = lambda r: smoothed_riesz(r, a0, delta)
            else:
                raise ValueError(time_reg)
        lags = np.arange(nt) * dt
        kt = kt(lags)
        Ct = kt[np.abs(np.arange(nt)[:, None] - np.arange(nt)[None, :])]
        ev, Q = np.linalg.eigh(Ct)
        self.time_min_over_max = float(ev.min() / ev.max())
        S = (Q * np.sqrt(np.clip(ev, 0, None))) @ Q.T
        self.S = S
        self.time_sqrt_error = float(np.abs(S @ S - Ct).max() / Ct[0, 0])
        self.M = 2 * int(np.ceil(pad * (n - 1)))
        kx = lambda r: smoothed_riesz(r, a, eps, dim=2)
        self.lam, c = _radial_embedding_eigs(kx, n, dx, self.M)
        self.c00 = c[0, 0]
        implied = sfft.ifft2(np.clip(self.lam, 0, None), workers=workers).real[:n, :n]
        self.space_cov_error = float(np.abs(implied - c[:n, :n]).max() / c[0, 0])
        self.space_min_over_max = float(self.lam.min() / self.lam.max())

    def eig_report(self):
        return {"time_min_over_max": self.time_min_over_max,
                "time_sqrt_cov_error": self.time_sqrt_error,
                "space_M": self.M,
                "space_min_over_max": self.space_min_over_max,
                "space_clip_cov_error": self.space_cov_error}

    def check_embedding(self, tol=1e-5):
        r = self.eig_report()
        if max(r["time_sqrt_cov_error"], r["space_clip_cov_error"]) > tol:
            raise RuntimeError(f"covariance error above {tol}: {r}")
        return r

    def spatial_fields(self, seed, count, dtype=np.float32):
        """count independent spatial fields Y_0..Y_{count-1} (count, n, n)."""
        rng = np.random.default_rng(seed)
        amp = np.sqrt(np.clip(self.lam, 0, None)) / self.M
        out = np.empty((count, self.n, self.n), dtype=dtype)
        for i in range(0, count, 2):
            xi = rng.standard_normal((self.M, self.M)) + 1j * rng.standard_normal((self.M, self.M))
            y = sfft.fft2(amp * xi, workers=self.workers, overwrite_x=True)[: self.n, : self.n]
            out[i] = y.real
            if i + 1 < count:
                out[i + 1] = y.imag
        return out

    def sample(self, seed, dtype=np.float32):
        """Field of shape (nt, n, n)."""
        Y = self.spatial_fields(seed, self.nt, dtype=np.float64)
        W = (self.S @ Y.reshape(self.nt, -1)).reshape(self.nt, self.n, self.n)
        return W.astype(dtype, copy=False)


def _gauss_conv_last_axis(Y, var, h, workers=8):
    """Convolve along the last axis with the centred Gaussian of variance var.

    Periodic FFT convolution; the caller pads by many standard deviations and
    crops, so the wrap does not reach the kept points (tail below 1e-14).
    """
    if var == 0:
        return Y
    n = Y.shape[-1]
    k = 2 * np.pi * sfft.rfftfreq(n, d=h)
    F = sfft.rfft(Y, axis=-1, workers=workers)
    F *= np.exp(-0.5 * var * k**2)
    return sfft.irfft(F, n=n, axis=-1, workers=workers)


def coupled_family_1d(seed, nt, dt, nx, dx, a0, a, widths, pad=2.0, workers=8,
                      margin_sd=9.0, blocked=False):
    """The book's regularised noise at several widths, with the book's JOINT law.

    widths : list of (delta, eps) pairs with delta and eps both non-increasing
        along the list (smoothest first).
    Yields (delta, eps, W, report) in that order, W of shape (nt, nx).

    Joint law (combined.tex, E:pairing-source-covariance):
        Cov(W_i(s, x), W_j(t, y)) = kappa_(max(delta_i, delta_j))(s - t)
                                    * (p_(eps_i + eps_j) * |.|^(-alpha))(x - y).
    Construction:
      time  - the field at the largest cutoff delta_1 plus independent band
              increments with covariance kappa_(delta_k) - kappa_(delta_(k-1));
              every component has spatial width eps_min;
      space - the sum is convolved in x with p_(eps - eps_min) (heat semigroup),
              on a box padded by margin_sd standard deviations, then cropped.
    One seed drives all components (numpy SeedSequence children, one per
    component), so the family is a single draw.
    """
    deltas = [w[0] for w in widths]
    epss = [w[1] for w in widths]
    if any(d2 > d1 for d1, d2 in zip(deltas, deltas[1:])) or any(
            e2 > e1 for e1, e2 in zip(epss, epss[1:])):
        raise ValueError("widths must be non-increasing (smoothest first)")
    eps_min = epss[-1]
    m = int(np.ceil(margin_sd * np.sqrt(max(epss[0] - eps_min, 0.0)) / dx))
    nxb = nx + 2 * m
    children = np.random.SeedSequence(seed).spawn(len(widths))
    Y = None
    prev_delta = None
    for k, ((delta, eps), child) in enumerate(zip(widths, children)):
        if k == 0:
            kt = lambda r, d=delta: laplace_cutoff_riesz(r, a0, d)
        elif delta < prev_delta:
            kt = lambda r, ds=delta, dl=prev_delta: laplace_band_riesz(r, a0, ds, dl)
        else:
            kt = None                      # same cutoff: no new time modes
        rep = {"delta": delta, "eps": eps, "margin_points": m}
        if kt is not None:
            nz = SmoothedRieszNoise1D(nt, dt, nxb, dx, a0, a, delta, eps_min, pad=pad,
                                      workers=workers, kt=kt)
            rep["component_embedding"] = nz.eig_report()
            if blocked:     # same white noise, without the full (Mt, Mx) array
                comp = nz.sample_rng(np.random.default_rng(child),
                                     np.random.default_rng(child.spawn(1)[0]))
            else:
                xi = np.random.default_rng(child).standard_normal(nz.shape_emb) \
                    + 1j * np.random.default_rng(child.spawn(1)[0]).standard_normal(nz.shape_emb)
                comp = nz.sample(xi)
                del xi
            del nz
            Y = comp if Y is None else Y + comp
        prev_delta = delta
        W = _gauss_conv_last_axis(Y, eps - eps_min, dx, workers)
        yield delta, eps, np.ascontiguousarray(W[:, m: m + nx]), rep


def _gauss_conv_2d(Y, var, h, workers=8):
    """Convolve the last two axes with the centred Gaussian of covariance var I."""
    if var == 0:
        return Y
    n1, n2 = Y.shape[-2], Y.shape[-1]
    k1 = 2 * np.pi * sfft.fftfreq(n1, d=h)
    k2 = 2 * np.pi * sfft.rfftfreq(n2, d=h)
    mult = np.exp(-0.5 * var * (k1[:, None]**2 + k2[None, :]**2))
    F = sfft.rfft2(Y, axes=(-2, -1), workers=workers)
    F *= mult
    return sfft.irfft2(F, s=(n1, n2), axes=(-2, -1), workers=workers)


def coupled_family_2d(seed, nt, dt, n, dx, a0, a, widths, pad=3.0, workers=8,
                      margin_sd=8.0, dtype=np.float32):
    """As coupled_family_1d, in the plane: yields (delta, eps, W, report),
    W of shape (nt, n, n), targeting the book's joint law across the widths."""
    deltas = [w[0] for w in widths]
    epss = [w[1] for w in widths]
    if any(d2 > d1 for d1, d2 in zip(deltas, deltas[1:])) or any(
            e2 > e1 for e1, e2 in zip(epss, epss[1:])):
        raise ValueError("widths must be non-increasing (smoothest first)")
    eps_min = epss[-1]
    m = int(np.ceil(margin_sd * np.sqrt(max(epss[0] - eps_min, 0.0)) / dx))
    nb = n + 2 * m
    children = np.random.SeedSequence(seed).spawn(len(widths))
    Y = None
    prev = None
    for k, ((delta, eps), child) in enumerate(zip(widths, children)):
        if k == 0:
            kt = lambda r, d=delta: laplace_cutoff_riesz(r, a0, d)
        elif delta < prev:
            kt = lambda r, ds=delta, dl=prev: laplace_band_riesz(r, a0, ds, dl)
        else:
            kt = None
        rep = {"delta": delta, "eps": eps, "margin_points": m}
        if kt is not None:
            nz = SmoothedRieszNoise2D(nt, dt, nb, dx, a0, a, delta, eps_min, pad=pad,
                                      workers=workers, kt=kt)
            rep["component_embedding"] = nz.eig_report()
            seed_int = int(child.generate_state(1)[0])
            comp = nz.sample(seed_int, dtype=np.float64)
            del nz
            if Y is None:
                Y = comp
            else:
                Y += comp
                del comp
        prev = delta
        W = _gauss_conv_2d(Y, eps - eps_min, dx, workers)
        yield delta, eps, np.ascontiguousarray(W[:, m: m + n, m: m + n]).astype(dtype), rep


def fourier_pair_cross_error(nz1, nz2):
    """Two-width cross covariance of the Fourier coupling, against its target.

    nz1, nz2: SmoothedRieszNoise1D with time_reg = "heat" on the same grid and
    embedding sizes, driven by the same Fourier white noise.  Their cross
    covariance is the circulant with eigenvalues sqrt(lambda_1 lambda_2) in each
    coordinate (computed exactly here); the continuum target is the kernel
    smoothed with the Gaussian whose variance is the sum of the two mollifier
    variances, i.e. smoothed_riesz(., a, (v1 + v2) / 2).  Returns the largest
    deviation on the used lags relative to the target's zero-lag value: for
    time, for space, and for the product covariance over all pairs of lags.
    """
    if nz1.shape_emb != nz2.shape_emb or (nz1.nt, nz1.nx) != (nz2.nt, nz2.nx):
        raise ValueError("the two samplers must share grid and embedding")
    if "heat" not in (nz1.time_reg, nz2.time_reg) or nz1.time_reg != nz2.time_reg:
        raise ValueError("defined for the Gaussian (heat) variant")
    out = {}
    facs = {}
    for name, l1, l2, n, h, a, v1, v2 in (
            ("time", nz1.lam_t, nz2.lam_t, nz1.nt, nz1.dt, nz1.a0, nz1.delta, nz2.delta),
            ("space", nz1.lam_x, nz2.lam_x, nz1.nx, nz1.dx, nz1.a, nz1.eps, nz2.eps)):
        cross = sfft.ifft(np.sqrt(np.clip(l1, 0, None) * np.clip(l2, 0, None))).real[:n]
        target = smoothed_riesz(np.arange(n) * h, a, (v1 + v2) / 2)
        out[f"{name}_rel_error"] = float(np.abs(cross - target).max() / target[0])
        facs[name] = (cross, target)
    (ct, gt), (cx, gx) = facs["time"], facs["space"]
    worst = 0.0
    for i in range(len(ct)):
        worst = max(worst, float(np.abs(ct[i] * cx - gt[i] * gx).max()))
    out["product_rel_error"] = worst / (gt[0] * gx[0])
    return out


def gaussian_pair_2d(seed, nt, dt, n, dx, a0, a, sigmas, pad_t=2.0, pad_x=3.0, workers=8,
                     block=64):
    """Gaussian-regularised noise in the plane at several widths, ONE realisation.

    Mollifier of standard deviation sigma (variance sigma^2) in t and in both
    space variables; covariance smoothed_riesz(., a0, sigma^2) in time times
    smoothed_riesz(|.|, a, sigma^2, dim=2) in space.  Not the book's
    regularisation in time.

    Coupling: every width is the same white noise weighted by the square roots
    of its own spectra, in all three coordinates.
    * space: the fields Y_m (two per transform, real and imaginary parts) of
      the 2-D circulant embedding, from one complex white array per pair, at
      every width;
    * time: W[k] = sum_m r[(k - m) mod M_t] Y_m, with r the first row of the
      circulant square root of the time embedding (eigenvalues sqrt(lambda_t)).
    Then the cross covariance of two widths is the circulant with eigenvalues
    sqrt(lambda_1 lambda_2) in each coordinate, computed exactly in the report
    against the continuum target (Gaussian of variance sigma_1^2 + sigma_2^2).

    Returns (fields, report): fields[sigma] of shape (nt, n, n), float64.
    """
    Mt = 2 * int(np.ceil(pad_t * (nt - 1)))
    Mx = 2 * int(np.ceil(pad_x * (n - 1)))
    lam_t, lam_x, rows, amps, rep = {}, {}, {}, {}, {"time_M": Mt, "space_M": Mx, "widths": {}}
    lag_t = np.arange(nt) * dt
    j = np.arange(n) * dx
    rad = np.hypot(j[:, None], j[None, :])
    for s in sigmas:
        v = s * s
        lt, ct = _embedding_eigs(lambda r, v=v: smoothed_riesz(r, a0, v), nt, dt, Mt)
        lx, cx = _radial_embedding_eigs(lambda r, v=v: smoothed_riesz(r, a, v, dim=2), n, dx, Mx)
        lam_t[s], lam_x[s] = lt, lx
        rows[s] = sfft.ifft(np.sqrt(np.clip(lt, 0, None))).real
        amps[s] = np.sqrt(np.clip(lx, 0, None)) / Mx
        it = sfft.ifft(np.clip(lt, 0, None)).real[:nt]
        ix = sfft.ifft2(np.clip(lx, 0, None), workers=workers).real[:n, :n]
        rep["widths"][str(s)] = {
            "time_min_over_max": float(lt.min() / lt.max()),
            "space_min_over_max": float(lx.min() / lx.max()),
            "time_clip_cov_error": float(np.abs(it - ct[:nt]).max() / ct[0]),
            "space_clip_cov_error": float(np.abs(ix - cx[:n, :n]).max() / cx[0, 0])}
    cross = {}
    for i, s1 in enumerate(sigmas):
        for s2 in sigmas[i + 1:]:
            vbar = (s1 * s1 + s2 * s2) / 2
            ct = sfft.ifft(np.sqrt(np.clip(lam_t[s1], 0, None) * np.clip(lam_t[s2], 0, None))).real[:nt]
            cx = sfft.ifft2(np.sqrt(np.clip(lam_x[s1], 0, None) * np.clip(lam_x[s2], 0, None)),
                            workers=workers).real[:n, :n]
            gt = smoothed_riesz(lag_t, a0, vbar)
            gx = smoothed_riesz(rad, a, vbar, dim=2)
            worst = max(float(np.abs(ct[k] * cx - gt[k] * gx).max()) for k in range(nt))
            cross[f"{s1} with {s2}"] = {
                "time_rel_error": float(np.abs(ct - gt).max() / gt[0]),
                "space_rel_error": float(np.abs(cx - gx).max() / gx[0, 0]),
                "product_rel_error": worst / (gt[0] * gx[0, 0])}
    rep["cross_covariance"] = cross
    # time-mixing matrices A_s[k, m] = r_s[(k - m) mod Mt], k < nt, m < Mt
    kk = np.arange(nt)[:, None]
    mm = np.arange(Mt)[None, :]
    A = {s: rows[s][(kk - mm) % Mt] for s in sigmas}
    W = {s: np.zeros((nt, n * n)) for s in sigmas}
    rng = np.random.default_rng(seed)
    for m0 in range(0, Mt, block):
        m1 = min(Mt, m0 + block)
        Yb = {s: np.empty((m1 - m0, n * n)) for s in sigmas}
        for m in range(m0, m1, 2):
            xi = rng.standard_normal((Mx, Mx)) + 1j * rng.standard_normal((Mx, Mx))
            for s in sigmas:
                y = sfft.fft2(amps[s] * xi, workers=workers)[:n, :n]
                Yb[s][m - m0] = y.real.ravel()
                if m + 1 < m1:
                    Yb[s][m + 1 - m0] = y.imag.ravel()
            del xi
        for s in sigmas:
            W[s] += A[s][:, m0:m1] @ Yb[s]
        del Yb
    return {s: W[s].reshape(nt, n, n) for s in sigmas}, rep
