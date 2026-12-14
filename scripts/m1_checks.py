"""Checks before pictures (README rule 4), dimension one.

Writes results/m1_checks.json and prints a summary.  Sections:
  a  solver against exact solutions, observed order;
  b  sampled noise against the target covariance (exact embedding error and
     an empirical check with Monte Carlo standard errors);
  c  refinement in dx and dt at a fixed smoothing width, same noise
     (the coarse grid takes the restriction of the finest-grid sample);
  d  smoothing widths: the same Fourier white noise at several widths;
  e  box: the shown region does not see the boundary.
Run from the repository root:  python3 scripts/m1_checks.py
"""

import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import scipy

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from strwave.noise import SmoothedRieszNoise1D, coupled_family_1d, fourier_white  # noqa: E402
from strwave.wave import box_halfwidth, leapfrog_1d  # noqa: E402
from strwave import provenance  # noqa: E402

A0, A = 0.5, 0.5          # alpha_0, alpha
WORKERS = 16
OUT = {}


def grid(X, T, dx):
    dt = dx / 2
    H = box_halfwidth(X, T, dx, dt)
    nx = int(np.ceil(2 * H / dx)) + 1
    nt = int(round(T / dt)) + 1
    x = -(nx - 1) * dx / 2 + dx * np.arange(nx)
    return dt, nt, nx, x


def noise(nt, dt, nx, dx, sig, pad=2.0, smooth=True):
    """Book's family at width sigma: time cutoff delta = sigma, space eps = sigma^2."""
    return SmoothedRieszNoise1D(nt, dt, nx, dx, A0, A, sig, sig**2,
                                pad=pad, smooth=smooth, workers=WORKERS)


# ---------------------------------------------------------------- a
def section_a():
    res = {}
    cases = {
        "V=+0.7 const, u=cosh(sqrt(0.7) t)": (
            lambda t, x: 0.7 + 0 * x, lambda x: np.ones_like(x),
            lambda T, x: np.cosh(np.sqrt(0.7) * T) + 0 * x, 2.0),
        "V=-0.7 const, u=cos(sqrt(0.7) t)": (
            lambda t, x: -0.7 + 0 * x, lambda x: np.ones_like(x),
            lambda T, x: np.cos(np.sqrt(0.7) * T) + 0 * x, 2.0),
        "V=1+t^2, u=exp(t^2/2)": (
            lambda t, x: 1 + t**2 + 0 * x, lambda x: np.ones_like(x),
            lambda T, x: np.exp(T**2 / 2) + 0 * x, 2.0),
        "V=1+t^2+a cos x/(1+a cos x), u=exp(t^2/2)(1+a cos x), a=1/2": (
            lambda t, x: 1 + t**2 + 0.5 * np.cos(x) / (1 + 0.5 * np.cos(x)),
            lambda x: 1 + 0.5 * np.cos(x),
            lambda T, x: np.exp(T**2 / 2) * (1 + 0.5 * np.cos(x)), 2.0),
    }
    for name, (V, u0, ex, T) in cases.items():
        rows = []
        for n in [64, 128, 256, 512]:
            dx = 2 * np.pi / n
            x = dx * np.arange(n)
            nt = int(np.ceil(T / (dx / 2))) + 1
            dt = T / (nt - 1)
            _, U = leapfrog_1d(u0(x), lambda k: V(k * dt, x), dt, dx, nt=nt,
                               save_every=nt - 1)
            e = ex(T, x)
            rows.append({"n": n, "dx": dx, "dt": dt,
                         "max_rel_err": float(np.abs(U[-1] - e).max() / np.abs(e).max())})
        for i in range(1, len(rows)):
            rows[i]["order"] = float(np.log2(rows[i - 1]["max_rel_err"] / rows[i]["max_rel_err"]))
        res[name] = rows
    OUT["a_exact_solutions"] = res


# ---------------------------------------------------------------- b
def section_b():
    res = {}
    # exact embedding error on the production-size grids
    X, T = 8.0, 8.0
    for dx in [0.01, 0.005]:
        dt, nt, nx, x = grid(X, T, dx)
        for sig in [0.2, 0.1, 0.05]:
            for pad, smooth in [(2.0, True), (1.0, False)]:
                nz = noise(nt, dt, nx, dx, sig, pad=pad, smooth=smooth)
                tag = "used: pad 2, smooth continuation" if smooth else "not used: pad 1, no continuation"
                res[f"embedding dx={dx} T={T} box={nx * dx:.1f} sigma={sig} ({tag})"] = nz.eig_report()
    # empirical covariance: n_s independent samples on a moderate grid
    dx = dt = 0.025
    nt, nx, sig, ns = 201, 801, 0.1, 200
    nz = noise(nt, dt, nx, dx, sig)
    lags_t = [0, 1, 2, 4, 8, 16, 40, 100]
    lags_x = [0, 1, 2, 4, 8, 16, 40, 100, 400]
    est_t = np.zeros((ns, len(lags_t)))
    est_x = np.zeros((ns, len(lags_x)))
    for s in range(ns):
        W = nz.sample(fourier_white(10_000 + s, nz.shape_emb))
        for j, l in enumerate(lags_t):   # average over all pairs at this time lag, same x
            est_t[s, j] = (W[: nt - l] * W[l:]).mean()
        for j, l in enumerate(lags_x):
            est_x[s, j] = (W[:, : nx - l] * W[:, l:]).mean()
    c0x = nz.target_cov_x(np.array([0]))[0]
    c0t = nz.target_cov_t(np.array([0]))[0]
    tt = nz.target_cov_t(np.array(lags_t)) * c0x
    tx = nz.target_cov_x(np.array(lags_x)) * c0t
    def table(est, target, lags, h):
        m, se = est.mean(0), est.std(0, ddof=1) / np.sqrt(est.shape[0])
        return [{"lag": l * h, "target": float(g), "estimate": float(e),
                 "rel_dev": float((e - g) / g), "dev_in_se": float((e - g) / s_)}
                for l, g, e, s_ in zip(lags, target, m, se)]
    res["empirical"] = {
        "grid": {"nt": nt, "nx": nx, "dt": dt, "dx": dx, "sigma": sig,
                 "samples": ns, "seeds": "10000..10199"},
        "time_lags (covariance at equal x)": table(est_t, tt, lags_t, dt),
        "space_lags (covariance at equal t)": table(est_x, tx, lags_x, dx),
    }
    OUT["b_noise_covariance"] = res


# ---------------------------------------------------------------- b2
def section_b2(ns=2000):
    """Joint law across widths, empirically.  The construction targets the book's joint law;
    its accuracy is the embedding error of each component plus, for unequal spatial widths,
    the discretised heat convolution (not measured by the embedding diagnostics)."""
    from strwave.covariance import laplace_cutoff_riesz, smoothed_riesz
    widths = [(0.2, 0.04), (0.1, 0.01), (0.05, 0.0025)]
    nt, dt, nx, dx = 41, 0.025, 81, 0.025
    lags = [(0, 0), (2, 0), (0, 4), (8, 8), (40, 80)]
    acc = {}
    for s_ in range(ns):
        fam = [W for _, _, W, _ in coupled_family_1d(20_000 + s_, nt, dt, nx, dx, A0, A,
                                                     widths, workers=4)]
        for i in range(3):
            for j in range(i, 3):
                for L in lags:
                    acc.setdefault((i, j, L), []).append(fam[i][0, 0] * fam[j][L])
    rows = []
    for (i, j, L), v in acc.items():
        v = np.array(v)
        d = max(widths[i][0], widths[j][0])
        tgt = float(laplace_cutoff_riesz(np.array([L[0] * dt]), A0, d)[0]
                    * smoothed_riesz(np.array([L[1] * dx]), A, (widths[i][1] + widths[j][1]) / 2)[0])
        se = float(v.std(ddof=1) / np.sqrt(ns))
        rows.append({"widths": [widths[i], widths[j]], "lag_t": L[0] * dt, "lag_x": L[1] * dx,
                     "target": tgt, "estimate": float(v.mean()),
                     "dev_in_se": float((v.mean() - tgt) / se)})
    OUT["b2_joint_law"] = {"samples": ns, "seeds": f"20000..{20000 + ns - 1}",
                           "target": "kappa_(max delta)(lag_t) * (p_(eps_i + eps_j) * |.|^-alpha)(lag_x)",
                           "rows": rows,
                           "max_abs_dev_in_se": max(abs(r["dev_in_se"]) for r in rows)}


# ---------------------------------------------------------------- c
def section_c(seed=0):
    X, T, sig = 4.0, 4.0, 0.1
    dxs = [0.02, 0.01, 0.005, 0.0025]
    # finest grid; every coarser grid is its restriction
    dxf = dxs[-1]
    dtf, ntf, nxf, xf = grid(X, T, dxf)
    # nest the grids: (nx - 1)/2 and nt - 1 divisible by the coarsening factor
    kmax = int(round(dxs[0] / dxf))
    half = kmax * int(np.ceil((nxf - 1) / 2 / kmax))
    nxf = 2 * half + 1
    xf = dxf * (np.arange(nxf) - half)
    assert (ntf - 1) % kmax == 0
    nz = noise(ntf, dtf, nxf, dxf, sig)
    rep = nz.eig_report()
    Wf = nz.sample(fourier_white(seed, nz.shape_emb))
    del nz
    sols = {}
    for dx in dxs:
        k = int(round(dx / dxf))
        W = Wf[::k, ::k]
        x = xf[::k]
        dt = dtf * k
        t, U = leapfrog_1d(np.ones(x.size), W, dt, dx, save_every=W.shape[0] - 1)
        assert abs(t[-1] - T) < 1e-9
        sols[dx] = (x, U[-1])
    rows = []
    xc = sols[dxs[0]][0]
    shown = np.abs(xc) <= X
    for i, dx in enumerate(dxs):
        k = int(round(dx / dxs[0]))
        row = {"dx": dx, "dt": dx / 2}
        if i + 1 < len(dxs):
            # compare with the next finer solution on the coarsest grid points
            a = sols[dx][1][:: int(round(dxs[0] / dx))]
            b = sols[dxs[i + 1]][1][:: int(round(dxs[0] / dxs[i + 1]))]
            assert np.allclose(sols[dx][0][:: int(round(dxs[0] / dx))], xc)
            d = (a - b)[shown]
            row["max_abs_diff_to_next"] = float(np.abs(d).max())
            row["max_rel_diff_to_next"] = float(np.abs(d).max() / np.abs(b[shown]).max())
            row["l2_rel_diff_to_next"] = float(np.linalg.norm(d) / np.linalg.norm(b[shown]))
        rows.append(row)
    for i in range(1, len(rows) - 1):
        rows[i]["observed_order"] = float(np.log2(rows[i - 1]["max_abs_diff_to_next"]
                                                   / rows[i]["max_abs_diff_to_next"]))
    uT = sols[dxs[-1]][1][np.abs(sols[dxs[-1]][0]) <= X]
    OUT["c_refinement"] = {"X": X, "T": T, "sigma": sig, "seed": seed,
                           "embedding": rep, "rows": rows,
                           "u_T_range_finest": [float(uT.min()), float(uT.max())]}


# ---------------------------------------------------------------- d
def section_d(seeds=(0, 1, 2)):
    X, T, dx = 4.0, 4.0, 0.005
    dt, nt, nx, x = grid(X, T, dx)
    sigs = [0.4, 0.2, 0.1, 0.05, 0.025]
    shown = np.abs(x) <= X
    out = []
    for seed in seeds:
        sols, reps = {}, {}
        fam = coupled_family_1d(seed, nt, dt, nx, dx, A0, A, [(s_, s_**2) for s_ in sigs],
                                workers=WORKERS)
        for (delta, eps, W, rep), sig in zip(fam, sigs):
            reps[sig] = rep
            t, U = leapfrog_1d(np.ones(nx), W, dt, dx, save_every=200)
            sols[sig] = U[:, shown]
            del W
        rows = []
        for a_, b_ in zip(sigs, sigs[1:]):
            d = sols[a_] - sols[b_]
            rows.append({
                "sigma_pair": [a_, b_],
                "max_rel_diff_at_T": float(np.abs(d[-1]).max() / np.abs(sols[b_][-1]).max()),
                "l2_rel_diff_at_T": float(np.linalg.norm(d[-1]) / np.linalg.norm(sols[b_][-1])),
                "l2_rel_diff_spacetime": float(np.linalg.norm(d) / np.linalg.norm(sols[b_])),
            })
        out.append({"seed": seed, "rows": rows,
                    "u_T_range": {s: [float(v[-1].min()), float(v[-1].max())] for s, v in sols.items()},
                    "components": {s: reps[s] for s in sigs}})
    OUT["d_widths"] = {"X": X, "T": T, "dx": dx, "dt": dt, "sigmas": sigs,
                       "note": "width sigma: time cutoff delta = sigma (book's kappa_delta), space "
                               "eps = sigma^2 (book's p_eps, covariance eps); the widths of one "
                               "seed form one coupled draw that targets the book's joint law "
                               "(strwave.noise.coupled_family_1d); dx = 0.005, so sigma/dx >= 5 "
                               "and delta/dt >= 10", "runs": out}


# ---------------------------------------------------------------- e
def section_e(seed=0):
    X, T, dx, sig = 4.0, 4.0, 0.01, 0.1
    dt, nt, nx, x = grid(X, T, dx)
    extra = 400                       # four length units more on each side
    nz = noise(nt, dt, nx + 2 * extra, dx, sig)
    W = nz.sample(fourier_white(seed, nz.shape_emb))
    _, Ubig = leapfrog_1d(np.ones(nx + 2 * extra), W, dt, dx, save_every=nt - 1)
    _, Usmall = leapfrog_1d(np.ones(nx), W[:, extra:-extra], dt, dx, save_every=nt - 1)
    shown = np.abs(x) <= X
    d = Ubig[-1, extra:-extra][shown] - Usmall[-1][shown]
    OUT["e_box"] = {"X": X, "T": T, "dx": dx, "box_halfwidth": float(x[-1]),
                    "max_abs_diff_shown_region": float(np.abs(d).max()),
                    "note": "same noise, box enlarged by 4 on each side"}


if __name__ == "__main__":
    prov = provenance.start()
    t0 = time.time()
    for name, f in [("a", section_a), ("b", section_b), ("b2", section_b2), ("e", section_e),
                    ("c", section_c), ("d", section_d)]:
        f()
        print(f"section {name} done at {time.time() - t0:.0f}s", flush=True)
    OUT["meta"] = {"alpha_0": A0, "alpha": A, "amplitude": 1.0,
                   **provenance.finish(prov),
                   "python": platform.python_version(), "numpy": np.__version__,
                   "scipy": scipy.__version__, "seconds": round(time.time() - t0)}
    os.makedirs("results", exist_ok=True)
    with open("results/m1_checks.json", "w") as fh:
        json.dump(OUT, fh, indent=1)
    print(json.dumps(OUT, indent=1)[:20000])
