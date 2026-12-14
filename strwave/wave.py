"""Leapfrog solver for u_tt = u_xx + V(t, x) u in one space dimension.

Scheme (second order in dt and dx):

    u^{n+1} = 2 u^n - u^{n-1} + dt^2 ( D_xx u^n + V^n u^n ),

with D_xx the three-point Laplacian and periodic wrap at the ends of the
computational interval.  The first step uses the Taylor expansion with
u_t(0) = 0:  u^1 = u^0 + dt^2/2 ( D_xx u^0 + V^0 u^0 ).  A complex V (or u^0) is
integrated in complex arithmetic by the same recurrence.

Boundary.  One step of the scheme moves information by one cell, so with
dt = dx / 2 the numerical domain of dependence has speed 2.  Points with
|x - centre| <= X at times t <= T are unaffected by the wrap (bit for bit) if
the half-width of the computational interval is at least X + 2T + dx.  The
caller chooses the box accordingly; ``box_halfwidth`` returns that bound.
"""

import numpy as np


def box_halfwidth(X, T, dx, dt):
    """Half-width that keeps |x| <= X, t <= T independent of the boundary."""
    speed = dx / dt
    return X + speed * T + 2 * dx


def leapfrog_1d(u0, V, dt, dx, nt=None, save_every=1):
    """Integrate from t = 0 to t = (nt - 1) dt.

    Parameters
    ----------
    u0 : initial profile on the grid (u_t(0) = 0); an array (..., nx) solves a
        batch of independent problems at once (x is the last axis).
    V : array (nt, nx) of potential values at t_n = n dt, or a callable
        n -> array (nx,) (then nt is required).
    save_every : keep u at steps 0, save_every, 2 save_every, ...

    Returns (times, U) with U of shape (n_saved, nx).
    """
    if callable(V):
        get = V
        if nt is None:
            raise ValueError("nt is required with a callable V")
    else:
        nt = V.shape[0] if nt is None else nt
        get = lambda n: V[n]
    r = dt * dt / (dx * dx)
    # complex u0 or V (the complex potentials of the Wick second-moment device)
    # run in complex arithmetic; real input stays float64
    u_prev = np.array(u0, dtype=np.result_type(float, np.asarray(u0), np.asarray(get(0))))
    lap = np.roll(u_prev, 1, axis=-1) + np.roll(u_prev, -1, axis=-1) - 2 * u_prev
    u = u_prev + 0.5 * (r * lap + dt * dt * get(0) * u_prev)
    saved_t, saved = [0.0], [u_prev.copy()]
    if save_every == 1 and nt > 1:
        saved_t.append(dt)
        saved.append(u.copy())
    for n in range(1, nt - 1):
        lap = np.roll(u, 1, axis=-1) + np.roll(u, -1, axis=-1) - 2 * u
        u_next = 2 * u - u_prev + r * lap + dt * dt * get(n) * u
        u_prev, u = u, u_next
        if (n + 1) % save_every == 0:
            saved_t.append((n + 1) * dt)
            saved.append(u.copy())
    return np.array(saved_t), np.array(saved)


def leapfrog_2d(u0, V, dt, dx, nt=None, save_every=1):
    """Leapfrog for u_tt = Laplacian u + V u on an n x n periodic grid.

    Five-point Laplacian; stable for dt <= dx / sqrt(2).  One step moves
    information by one cell along each axis, so with dt = dx / 2 a square of
    half-width X is unaffected by the wrap up to time T if the half-width of
    the grid is at least X + 2T + dx (box_halfwidth).  Arguments as in
    leapfrog_1d; the last two axes are space.
    """
    if callable(V):
        get = V
        if nt is None:
            raise ValueError("nt is required with a callable V")
    else:
        nt = V.shape[0] if nt is None else nt
        get = lambda n: V[n]
    r = dt * dt / (dx * dx)

    def lap(u):
        return (np.roll(u, 1, -1) + np.roll(u, -1, -1) + np.roll(u, 1, -2)
                + np.roll(u, -1, -2) - 4 * u)

    u_prev = np.array(u0, dtype=np.result_type(float, np.asarray(u0), np.asarray(get(0))))
    u = u_prev + 0.5 * (r * lap(u_prev) + dt * dt * get(0) * u_prev)
    saved_t, saved = [0.0], [u_prev.copy()]
    if save_every == 1 and nt > 1:
        saved_t.append(dt)
        saved.append(u.copy())
    for n in range(1, nt - 1):
        u_next = 2 * u - u_prev + r * lap(u) + dt * dt * get(n) * u
        u_prev, u = u, u_next
        if (n + 1) % save_every == 0:
            saved_t.append((n + 1) * dt)
            saved.append(u.copy())
    return np.array(saved_t), np.array(saved)
