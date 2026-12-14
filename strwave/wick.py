"""Second moments of the ordinary (Stratonovich) and Wick (Skorohod) solutions.

Device (second moments only).  Let W be the regularised noise, covariance K,
and u(W) = sum_n X_n(W) the pathwise solution of the regularised equation, X_n
a polynomial of degree n in the noise values (on the grid: the leapfrog
recurrence, a finite polynomial).  The Wick (Skorohod) solution of the same
regularised equation is u_Sk = sum_n :X_n:(W).  With two independent copies
W1, W2 of W put

    eta = (W1 + i W2) / sqrt(2),   E[eta(a) eta(b)] = 0,   E[eta(a) conj eta(b)] = K(a, b).

By Wick's theorem only eta-with-conj-eta pairings survive, so
E[X_n(eta) conj X_m(eta)] = delta_nm E[:X_n:(W)^2] and E X_n(eta) = 0 for n >= 1.
Hence

    E |u(eta)(t, x)|^2 = E u_Sk(t, x)^2,   E u(eta) = 1.

The complex field u(eta) is NOT a sample of the Skorohod solution; it only
gives its second moments (and its mean).  Everything refers to the
REGULARISED equation at a fixed positive width; nothing here concerns the
limit of vanishing width.

One seed group is one draw of (W1, W2).  Its observations average over the
shown window and over the copies made from the draw:
    ordinary: u^2 over W1, -W1, W2, -W2 (and u over the same four for E u);
    Wick:     |u|^2 over eta, -eta, i eta, -i eta.
The sign and rotation copies have the same law as the original, so the
averages are unbiased; standard errors are taken across groups only.
"""

import numpy as np

from .wave import leapfrog_1d


def group_observations(W1, W2, dt, dx, shown, every):
    """Window averages for one seed group.

    W1, W2 : independent real noise fields (nt, nx) with the same law.
    shown : boolean mask of the window on the x grid.
    every : keep every `every`-th time step (the reporting times).

    Returns dict of arrays over the kept times:
      str_m2 : mean over the 4 real copies and the window of u^2
      str_m1 : mean over the 4 real copies and the window of u
      sk_m2  : mean over the 4 complex copies and the window of |u|^2
      eta_m1 : mean over the window of u(eta) (eta alone, no rotation), complex
    """
    nx = W1.shape[1]
    Vr = np.stack([W1, -W1, W2, -W2], axis=1)                    # (nt, 4, nx)
    ts, Ur = leapfrog_1d(np.ones((4, nx)), Vr, dt, dx, save_every=every)
    del Vr
    eta = (W1 + 1j * W2) / np.sqrt(2.0)
    Vc = np.stack([eta, -eta, 1j * eta, -1j * eta], axis=1)
    del eta
    _, Uc = leapfrog_1d(np.ones((4, nx), dtype=complex), Vc, dt, dx, save_every=every)
    del Vc
    Ur, Uc = Ur[..., shown], Uc[..., shown]
    return {"t": ts,
            "str_m2": (Ur**2).mean(axis=(1, 2)),
            "str_m1": Ur.mean(axis=(1, 2)),
            "sk_m2": (np.abs(Uc)**2).mean(axis=(1, 2)),
            "eta_m1": Uc[:, 0].mean(axis=1)}
