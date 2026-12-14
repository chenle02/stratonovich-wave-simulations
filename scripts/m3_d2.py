"""Dimension two: checks (as in M1) and one sample as snapshots of u(t, .).

    python3 scripts/m3_d2.py checks     # writes results/m3_d2_checks.json
    python3 scripts/m3_d2.py figure         # figures/u2d_book_cutoff.png + manifest (book's regularisation)
    python3 scripts/m3_d2.py gaussian-pair  # figures/u2d_gaussian.png + manifest (Gaussian, two widths, gate)
    python3 scripts/m3_d2.py gaussian-pair-redraw  # the same picture from out/u2d_gaussian.npz, hash-checked

Model: u_tt = Laplacian u + u W_sigma in R^2, u(0) = 1, u_t(0) = 0, noise of
covariance |s-t|^(-alpha_0) |x-y|^(-alpha), alpha = alpha_0 = 1/2 (so
alpha < d = 2 and alpha + alpha_0 = 1 < 2), amplitude 1, regularised as in the book at width sigma: in time
the Laplace cutoff kappa_delta with delta = sigma (combined.tex,
E:pairing-source-covariance), in space convolution with p_eps, the Gaussian of
covariance eps I, eps = sigma^2.  The figure shows the
FIRST seed of its run (seed 0); no other seed is drawn for it.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import matplotlib
import numpy as np
import scipy

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from strwave.noise import SmoothedRieszNoise2D, coupled_family_2d, gaussian_pair_2d  # noqa: E402
from strwave.wave import box_halfwidth, leapfrog_2d  # noqa: E402
from deck_fonts import deck_rc, deck_sizes, math_ticks  # noqa: E402
from strwave import provenance  # noqa: E402

PROV = provenance.start()      # read at import, before any computation

A0 = A = 0.5
CM = 1 / 2.54


def git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True).stdout.strip()


def meta(t0):
    return {**provenance.finish(PROV),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
            "seconds": round(time.time() - t0)}


def grid(X, T, dx, kmax=1):
    dt = dx / 2
    H = box_halfwidth(X, T, dx, dt)
    half = kmax * int(np.ceil(H / dx / kmax))
    n = 2 * half + 1
    x = dx * (np.arange(n) - half)
    nt = int(round(T / dt)) + 1
    return dt, nt, n, x


def solve(W, dt, dx, save_every):
    n = W.shape[1]
    return leapfrog_2d(np.ones((n, n)), W, dt, dx, save_every=save_every)


def checks(workers):
    t0 = time.time()
    out = {}
    # c: refinement, sigma = 0.1, T = 1.5, |x|,|y| <= 1.5; coarse = restriction
    X, T, sig = 1.5, 1.5, 0.1
    dxs = [0.04, 0.02, 0.01]
    kmax = int(round(dxs[0] / dxs[-1]))
    dtf, ntf, nf, xf = grid(X, T, dxs[-1], kmax)
    assert (ntf - 1) % kmax == 0
    nz = SmoothedRieszNoise2D(ntf, dtf, nf, dxs[-1], A0, A, sig, sig**2, workers=workers)
    rep = nz.check_embedding(tol=1e-5)
    Wf = nz.sample(0)
    del nz
    sols = {}
    for dx in dxs:
        k = int(round(dx / dxs[-1]))
        W = Wf[::k, ::k, ::k]
        _, U = solve(W, dtf * k, dx, W.shape[0] - 1)
        sols[dx] = U[-1]
    del Wf
    xc = xf[:: kmax]
    sh = np.abs(xc) <= X + 1e-12
    rows = []
    for i in range(len(dxs) - 1):
        a = sols[dxs[i]][:: int(round(dxs[0] / dxs[i])), :: int(round(dxs[0] / dxs[i]))][np.ix_(sh, sh)]
        b = sols[dxs[i + 1]][:: int(round(dxs[0] / dxs[i + 1])), :: int(round(dxs[0] / dxs[i + 1]))][np.ix_(sh, sh)]
        rows.append({"dx": dxs[i], "dt": dxs[i] / 2,
                     "max_abs_diff_to_next": float(np.abs(a - b).max()),
                     "max_rel_diff_to_next": float(np.abs(a - b).max() / np.abs(b).max()),
                     "l2_rel_diff_to_next": float(np.linalg.norm(a - b) / np.linalg.norm(b))})
    rows[1]["observed_order"] = float(np.log2(rows[0]["max_abs_diff_to_next"]
                                              / rows[1]["max_abs_diff_to_next"]))
    out["c_refinement"] = {"X": X, "T": T, "sigma": sig, "seed": 0, "embedding": rep,
                           "rows": rows}
    print("c done", time.time() - t0, flush=True)

    # d: widths, same seed, dx = 0.01
    dx = 0.01
    dt, nt, n, x = grid(X, T, dx)
    sh = np.abs(x) <= X + 1e-12
    sigs = [0.2, 0.1, 0.05]
    runs = []
    for seed in (0, 1):
        sols, reps = {}, {}
        fam = coupled_family_2d(seed, nt, dt, n, dx, A0, A, [(s, s * s) for s in sigs],
                                workers=workers)
        for (_, _, W, rep), s in zip(fam, sigs):
            reps[s] = rep
            _, U = solve(W, dt, dx, nt - 1)
            del W
            sols[s] = U[-1][np.ix_(sh, sh)]
        rows = [{"sigma_pair": [p, q],
                 "l2_rel_diff_at_T": float(np.linalg.norm(sols[p] - sols[q]) / np.linalg.norm(sols[q])),
                 "max_rel_diff_at_T": float(np.abs(sols[p] - sols[q]).max() / np.abs(sols[q]).max())}
                for p, q in zip(sigs, sigs[1:])]
        runs.append({"seed": seed, "rows": rows, "embedding": {str(k): v for k, v in reps.items()},
                     "u_T_range": {str(k): [float(v.min()), float(v.max())] for k, v in sols.items()}})
        print("d seed", seed, time.time() - t0, flush=True)
    out["d_widths"] = {"X": X, "T": T, "dx": dx, "dt": dt, "sigmas": sigs, "runs": runs,
                       "note": "seeds 0 and 1, both reported; the widths of one seed are one coupled "
                               "draw that targets the book's joint law (strwave.noise.coupled_family_2d)"}

    # e: box, same noise on a larger square
    dx, sig = 0.02, 0.1
    dt, nt, n, x = grid(X, T, dx)
    extra = 100
    nz = SmoothedRieszNoise2D(nt, dt, n + 2 * extra, dx, A0, A, sig, sig**2, workers=workers)
    W = nz.sample(0)
    _, Ub = solve(W, dt, dx, nt - 1)
    _, Us = solve(np.ascontiguousarray(W[:, extra:-extra, extra:-extra]), dt, dx, nt - 1)
    sh = np.abs(x) <= X + 1e-12
    d = Ub[-1][extra:-extra, extra:-extra][np.ix_(sh, sh)] - Us[-1][np.ix_(sh, sh)]
    out["e_box"] = {"X": X, "T": T, "dx": dx, "box_halfwidth": float(x[-1]),
                    "max_abs_diff_shown_region": float(np.abs(d).max()),
                    "note": "same noise, square enlarged by 2 on each side"}
    print("e done", time.time() - t0, flush=True)

    # f: small-time mean against the exact order-two coefficient at width sigma.
    # In d = 2 the wave kernel G(v, .) is a probability density times v, and
    # E X_2 = int_0^t k_t(v) K2(v) (t - v)^2 / 2 dv with
    # K2(v) = int G(v, w) k_x(w) dw = int_0^{pi/2} v sin(th) k_x(v sin th) d th.
    from strwave.covariance import laplace_cutoff_riesz, smoothed_riesz
    sig, T, X, dx = 0.1, 0.5, 3.0, 0.02
    dt, nt, n, x = grid(X, T, dx)
    sh = np.abs(x) <= X + 1e-12
    nz = SmoothedRieszNoise2D(nt, dt, n, dx, A0, A, sig, sig**2, workers=workers)
    repf = nz.check_embedding(tol=1e-5)
    times = [0.2, 0.3, 0.4, 0.5]
    steps = [int(round(t / dt)) for t in times]
    draws, seed0 = 60, 5000
    m1 = np.zeros((draws, len(times)))
    for dd in range(draws):
        W = nz.sample(seed0 + dd, dtype=np.float64)
        _, U = leapfrog_2d(np.ones((2, n, n)), np.stack([W, -W], axis=1), dt, dx, save_every=1)
        m1[dd] = U[steps][:, :, sh][:, :, :, sh].mean(axis=(1, 2, 3)) - 1.0
    th, wth = np.polynomial.legendre.leggauss(200)
    th, wth = (th + 1) * np.pi / 4, wth * np.pi / 4
    K2 = lambda v: np.array([np.sum(wth * vi * np.sin(th)
                                    * smoothed_riesz(vi * np.sin(th), A, sig**2, dim=2)) for vi in v])
    rows = []
    for k, t in enumerate(times):
        v, wv = np.polynomial.legendre.leggauss(400)
        v, wv = (v + 1) * t / 2, wv * t / 2
        ex2 = float(np.sum(wv * laplace_cutoff_riesz(v, A0, sig) * K2(v) * (t - v)**2 / 2))
        e, se = m1[:, k].mean(), m1[:, k].std(ddof=1) / np.sqrt(draws)
        rows.append({"t": t, "mc_Eu_minus_1": float(e), "se": float(se), "exact_EX2_width_sigma": ex2,
                     "ratio": float(e / ex2), "ratio_se": float(se / ex2)})
    out["f_small_time_mean"] = {"sigma": sig, "dx": dx, "X_averaged": X, "draws": draws,
                                "seeds": f"{seed0}..{seed0 + draws - 1}",
                                "estimator": "antithetic pair (W, -W), mean over the square",
                                "embedding": repf, "rows": rows,
                                "note": "order-two only; the remainder is O(t^6)"}
    out["meta"] = {"alpha_0": A0, "alpha": A, "amplitude": 1.0, **meta(t0)}
    with open(os.path.join(REPO, "results", "m3_d2_checks.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


def signed_log(u):
    return np.arcsinh(u - 1.0)


def figure(workers, X=4.0, T=3.0, dx=0.02, sig=0.1, seed=0, snaps=(1.0, 2.0, 3.0),
           name="u2d_book_cutoff"):
    t0 = time.time()
    dt, nt, n, x = grid(X, T, dx)
    nz = SmoothedRieszNoise2D(nt, dt, n, dx, A0, A, sig, sig**2, workers=workers)
    rep = nz.check_embedding(tol=1e-5)
    W = nz.sample(seed)
    del nz
    every = int(round(0.5 / dt))
    ts, U = solve(W, dt, dx, every)
    del W
    sh = np.abs(x) <= X + 1e-12
    xs = x[sh]
    frames = {float(t): U[int(round(t / (every * dt)))][np.ix_(sh, sh)] for t in snaps}
    os.makedirs(os.path.join(REPO, "out"), exist_ok=True)
    np.savez(os.path.join(REPO, "out", f"{name}.npz"), x=xs, **{f"t{t:g}": f for t, f in frames.items()})
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "figure.facecolor": "white",
                         "savefig.facecolor": "white"})
    g = {t: signed_log(f) for t, f in frames.items()}
    lo = min(v.min() for v in g.values())
    hi = max(v.max() for v in g.values())
    lo = min(lo, -1.0)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=lo, vmax=hi)
    fig, axs = plt.subplots(1, len(snaps), figsize=(11 * CM, 4.6 * CM), constrained_layout=True,
                            sharey=True)
    for ax, t in zip(axs, snaps):
        im = ax.imshow(g[float(t)].T, origin="lower", cmap="RdBu_r", norm=norm,
                       extent=[xs[0], xs[-1], xs[0], xs[-1]], interpolation="nearest",
                       rasterized=True)
        ax.set_title(f"$t={t:g}$", fontsize=10)
        ax.set_xlabel("$x_1$")
        ax.set_xticks([-4, 0, 4])
        ax.set_yticks([-4, 0, 4])
    axs[0].set_ylabel("$x_2$")
    vals = [v for v in [-100, -10, -3, -1, 0, 1, 3, 5, 10, 100, 1000, 10**4]
            if lo <= signed_log(v) <= hi]
    lab = {-100: "$-100$", -10: "$-10$", -3: "$-3$", -1: "$-1$", 0: "$0$", 1: "$1$",
           3: "$3$", 5: "$5$", 10: "$10$", 100: "$100$", 1000: "$10^3$", 10**4: "$10^4$"}
    cb = fig.colorbar(im, ax=list(axs), ticks=[signed_log(v) for v in vals], shrink=0.9, pad=0.02)
    cb.ax.set_yticklabels([lab[v] for v in vals], fontsize=8)
    cb.set_label("$u(t,x)$", fontsize=9)
    path = os.path.join(REPO, "figures", f"{name}.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    man = {
        "equation": "u_tt = Laplacian u + u W_sigma in R^2, u(0,x)=1, u_t(0,x)=0",
        "width_check_note": "the width check of results/M3_d2.md (section d) is at T = 1.5 on "
                            "|x_i| <= 1.5, not on this picture's T = 3, |x_i| <= 4",
        "noise": {"covariance_unsmoothed_target": "|s-t|^(-alpha_0) |x-y|^(-alpha), amplitude 1 "
                                                  "(before regularisation)",
                  "alpha_0": A0, "alpha": A,
                  "regularisation": "the book's: time Laplace cutoff kappa_delta, delta = sigma "
                                    "(E:pairing-source-covariance); space W * p_eps, p_eps the "
                                    "Gaussian of covariance eps I (book convention), eps = sigma^2",
                  "sampler": "symmetric square root of the time covariance x 2-D circulant "
                             "embedding (pad 3, radial smooth continuation) in space; exact up "
                             "to the reported errors",
                  "embedding_report": rep},
        "sigma": sig, "delta": sig, "eps": sig**2, "sigma_over_dx": sig / dx,
        "delta_over_dt": sig / dt, "seed": seed,
        "seed_policy": "first seed of the run; no other seed was drawn for this figure",
        "grid": {"dx": dx, "dt": dt, "scheme": "leapfrog, 5-point Laplacian, 2nd order",
                 "square_shown": [-X, X], "T": T, "box_halfwidth": float(x[-1]), "n": n, "nt": nt,
                 "boundary": "periodic; half-width >= X + 2T"},
        "snapshots": list(snaps),
        "u_ranges": {str(t): [float(f.min()), float(np.median(f)), float(f.max())]
                     for t, f in frames.items()},
        "colour": "asinh(u - 1): linear near u = 1, logarithmic far from it; RdBu_r centred at "
                  "u = 1, so blue is below 1, not below 0; colour bar ticks are values of u, "
                  "with a tick at 0 where u changes sign",
        "sha256_of_snapshots_float64": {str(t): hashlib.sha256(np.ascontiguousarray(f).tobytes()).hexdigest()
                                        for t, f in frames.items()},
        "caption": (f"One sample of the regularised equation in the plane (the book's "
                    f"regularisation at width {sig:g}), alpha = alpha_0 = 1/2, started from u = 1 at rest; u at three "
                    "times, colour asinh(u - 1), linear near 1 and logarithmic far from it. It "
                    "illustrates the model; it does not test the theorem."),
        "files": [f"figures/{name}.png"],
        **meta(t0),
    }
    with open(os.path.join(REPO, "figures", f"{name}.manifest.json"), "w") as fh:
        json.dump(man, fh, indent=1)
    print(json.dumps({k: man[k] for k in ("u_ranges", "commit", "tree_dirty", "seconds")}, indent=1))


def u_label(width):
    """The simulated field is u_eps at the shown width eps (no picture of a simulated field is
    labelled u, which is reserved for the Stratonovich solution)."""
    return f"$u_\\varepsilon(t,x)$, $\\varepsilon = {width:g}$"


def draw_gaussian_pair(xs, frames_main, passed, path, label):
    """The snapshots of the shown width, one colour scale; label: the colour bar's."""
    # shown on a slide: the deck's fonts at the deck's sizes (scripts/deck_fonts.py), applied after
    # the base sizes below so that they take precedence
    TL, TK = deck_sizes("u2d_gaussian", 11)
    with matplotlib.rc_context():
        plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "xtick.labelsize": 8,
                             "ytick.labelsize": 8, "figure.facecolor": "white",
                             "savefig.facecolor": "white"})
        plt.rcParams.update(deck_rc("u2d_gaussian", 11))
        g = {t: signed_log(frames_main[float(t)]) for t in passed}
        lo = min(min(v.min() for v in g.values()), -1.0)
        hi = max(v.max() for v in g.values())
        norm = TwoSlopeNorm(vcenter=0.0, vmin=lo, vmax=hi)
        w = 11 * CM if len(passed) == 3 else (4.2 + 3.4 * len(passed)) * CM
        fig, axs = plt.subplots(1, len(passed), figsize=(w, 4.6 * CM), constrained_layout=True,
                                sharey=True, squeeze=False)
        axs = axs[0]
        for ax, t in zip(axs, passed):
            im = ax.imshow(g[t].T, origin="lower", cmap="RdBu_r", norm=norm,
                           extent=[xs[0], xs[-1], xs[0], xs[-1]], interpolation="nearest",
                           rasterized=True)
            ax.set_title(f"$t={t:g}$", fontsize=TL)
            ax.set_xlabel("$x_1$")
            ax.set_xticks([-4, 0, 4])
            ax.set_yticks([-4, 0, 4])
            math_ticks(ax)
        axs[0].set_ylabel("$x_2$")
        vals = [v for v in [-100, -10, -3, -1, 0, 1, 3, 5, 10, 100, 1000, 10**4]
                if lo <= signed_log(v) <= hi]
        lab = {-100: "$-100$", -10: "$-10$", -3: "$-3$", -1: "$-1$", 0: "$0$", 1: "$1$",
               3: "$3$", 5: "$5$", 10: "$10$", 100: "$100$", 1000: "$10^3$", 10**4: "$10^4$"}
        cb = fig.colorbar(im, ax=list(axs), ticks=[signed_log(v) for v in vals], shrink=0.9,
                          pad=0.02)
        cb.ax.set_yticklabels([lab[v] for v in vals], fontsize=TK)
        cb.set_label(label, fontsize=TL)
        fig.savefig(path, dpi=300)
        plt.close(fig)


def gaussian_pair(workers, X=4.0, T=3.0, dx=0.02, sigmas=(0.1, 0.05), seed=0,
                  snaps=(1.0, 2.0, 3.0), gate=0.10, name="u2d_gaussian"):
    """Gaussian variant in the plane: one noise realisation at widths sigma and
    sigma/2 (gaussian_pair_2d), solved on the same grid and box.  Gate, fixed
    before the run: the relative L2 change of u over the shown square between
    the two widths (narrower as reference) must be below `gate`, taken in time
    order; the figure shows the width-sigma snapshots up to the last one that
    passes, and none if t = 1 fails.  Seed 0, the first seed; no other seed,
    width or time is tried."""
    t0 = time.time()
    dt, nt, n, x = grid(X, T, dx)
    fields, rep = gaussian_pair_2d(seed, nt, dt, n, dx, A0, A, sigmas, workers=workers)
    every = int(round(0.5 / dt))
    sh = np.abs(x) <= X + 1e-12
    xs = x[sh]
    frames = {}
    for sgm in sigmas:
        ts, U = solve(fields[sgm], dt, dx, every)
        fields[sgm] = None
        frames[sgm] = {float(t): U[int(round(t / (every * dt)))][np.ix_(sh, sh)] for t in snaps}
        del U
    main, narrow = sigmas
    rows, passed = [], []
    for t in snaps:
        a_, b_ = frames[main][float(t)], frames[narrow][float(t)]
        d = float(np.linalg.norm(a_ - b_) / np.linalg.norm(b_))
        rows.append({"t": t, "l2_rel_change": d, "passes": d < gate})
    for r in rows:                 # in time order; stop at the first failure
        if not r["passes"]:
            break
        passed.append(r["t"])
    os.makedirs(os.path.join(REPO, "out"), exist_ok=True)
    np.savez(os.path.join(REPO, "out", f"{name}.npz"), x=xs,
             **{f"s{sg:g}_t{t:g}": f for sg, fr in frames.items() for t, f in fr.items()})
    files = []
    if passed:
        draw_gaussian_pair(xs, frames[main], passed, os.path.join(REPO, "figures", f"{name}.png"),
                           u_label(main))
        files.append(f"figures/{name}.png")
    man = {
        "equation": "u_tt = Laplacian u + u W in R^2, u(0,x)=1, u_t(0,x)=0",
        "time_regularisation": "gaussian",
        "noise": {"covariance_unsmoothed_target": "|s-t|^(-alpha_0) |x-y|^(-alpha), amplitude 1 "
                                                  "(before regularisation)",
                  "alpha_0": A0, "alpha": A,
                  "regularisation": "Gaussian mollifiers of standard deviation sigma in t and in "
                                    "both space variables (not the book's regularisation in time)",
                  "coupling": "one realisation: the same white Fourier coefficients weighted by "
                              "the square roots of the spectra at each width, in t and in space "
                              "(strwave.noise.gaussian_pair_2d)",
                  "two_width_cross_covariance_error": {
                      "target": "in each coordinate the kernel smoothed by the Gaussian of "
                                "variance sigma_1^2 + sigma_2^2",
                      "measure": "largest deviation on the used lags over the target's zero-lag "
                                 "value, computed exactly from the embedding eigenvalues",
                      **rep["cross_covariance"]},
                  "embedding": rep},
        "sigmas": list(sigmas), "shown_width": main, "reference_width": narrow,
        "sigma_over_dx": {str(sg): sg / dx for sg in sigmas},
        "sigma_over_dt": {str(sg): sg / dt for sg in sigmas},
        "seed": seed,
        "seed_policy": "first seed; no other seed, width or time was tried",
        "grid": {"dx": dx, "dt": dt, "scheme": "leapfrog, 5-point Laplacian", "same_for_both_widths": True,
                 "square_shown": [-X, X], "T": T, "box_halfwidth": float(x[-1]), "n": n, "nt": nt,
                 "boundary": "periodic; half-width >= X + 2T + 2dx with dt = dx/2, so the shown "
                             "square is outside the numerical domain of dependence of the boundary"},
        "gate": {"rule": f"relative L2 change of u over the shown square between widths {main} and "
                         f"{narrow} (reference: the narrower) below {gate:g}, taken in time order; "
                         "show the snapshots up to the last that passes; none if t = 1 fails",
                 "fixed_before_the_run": True, "rows": rows, "snapshots_shown": passed},
        "u_ranges_shown_width": {str(t): [float(f.min()), float(np.median(f)), float(f.max())]
                                 for t, f in frames[main].items()},
        "colour": "asinh(u - 1): linear near u = 1, logarithmic far from it; RdBu_r centred at "
                  "u = 1, so blue is below 1, not below 0; tick at 0 where u changes sign",
        "sha256_of_snapshots_float64": {f"{sg}": {str(t): hashlib.sha256(np.ascontiguousarray(f).tobytes()).hexdigest()
                                                 for t, f in fr.items()} for sg, fr in frames.items()},
        "caption": ((f"One sample of the smoothed equation in the plane: noise smoothed by Gaussians "
                     f"of standard deviation {main:g} in t and in both space variables (not the "
                     "book's regularisation in time), alpha = alpha_0 = 1/2, started from u = 1 at "
                     "rest; colour asinh(u - 1), linear near 1 and logarithmic far from it. "
                     f"For this seed, at the times shown, halving the width changes u over the "
                     f"square by " + ", ".join(f"{r['l2_rel_change'] * 100:.1f}% (t = {r['t']:g})"
                                                for r in rows if r['t'] in passed)
                     + " (relative L2). It illustrates the model; it does not test the theorem.")
                    if passed else "No picture: the width gate fails at t = 1."),
        "files": files,
        **meta(t0),
    }
    with open(os.path.join(REPO, "figures", f"{name}.manifest.json"), "w") as fh:
        json.dump(man, fh, indent=1)
    print(json.dumps({k: man[k] for k in ("gate", "u_ranges_shown_width", "commit", "tree_dirty",
                                          "seconds")}, indent=1))


def gaussian_pair_redraw(workers=None, name="u2d_gaussian"):
    """Redraw figures/u2d_gaussian.png from the stored float64 snapshots (out/<name>.npz) without
    rerunning: every stored snapshot must have the sha256 recorded in the manifest, and the
    picture is drawn by the same function as in gaussian_pair.  The manifest records the redraw."""
    path = os.path.join(REPO, "figures", f"{name}.manifest.json")
    man = json.load(open(path))
    z = np.load(os.path.join(REPO, "out", f"{name}.npz"))
    for sg, d in man["sha256_of_snapshots_float64"].items():
        for t, h in d.items():
            f = np.ascontiguousarray(z[f"s{float(sg):g}_t{float(t):g}"])
            if hashlib.sha256(f.tobytes()).hexdigest() != h:
                raise SystemExit(f"STOP: stored snapshot {sg} at t = {t} differs from the manifest")
    main, passed = man["shown_width"], man["gate"]["snapshots_shown"]
    frames_main = {float(t): z[f"s{main:g}_t{float(t):g}"] for t in passed}
    png = os.path.join(REPO, "figures", f"{name}.png")
    draw_gaussian_pair(z["x"], frames_main, passed, png, u_label(main))
    info = meta(time.time())
    man["redrawn"] = {"what": "colour-bar label u_eps(t,x), eps = shown width; data unchanged",
                      "from": f"out/{name}.npz, every snapshot hash-checked against "
                              "sha256_of_snapshots_float64",
                      "label": u_label(main),
                      "png_sha256": hashlib.sha256(open(png, "rb").read()).hexdigest(),
                      "commit": info["commit"], "tree_dirty": info["tree_dirty"]}
    with open(path, "w") as fh:
        json.dump(man, fh, indent=1)
    print(json.dumps(man["redrawn"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["checks", "figure", "gaussian-pair", "gaussian-pair-redraw"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    {"checks": checks, "figure": figure, "gaussian-pair": gaussian_pair,
     "gaussian-pair-redraw": gaussian_pair_redraw}[args.what](args.workers)
