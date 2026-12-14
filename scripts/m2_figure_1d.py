"""One sample of the regularised equation in dimension one, as a space-time picture.

    u_tt = u_xx + u W,   u(0, x) = 1,   u_t(0, x) = 0,

with W the noise of covariance |s-t|^(-alpha_0) |x-y|^(-alpha) (alpha = alpha_0
= 1/2, amplitude 1), regularised in one of two ways, named by the time
regularisation (--time-reg):

  gaussian  Gaussian mollifiers in t AND x, standard deviation sigma in both
            (mollifier variance sigma^2).  This is NOT the book's regularisation
            in time.  The widths are coupled by one Fourier white noise weighted by
            the square roots of the spectra at each width; the manifest gives the
            error of the implied two-width cross covariance against its continuum
            target (Gaussian of variance sigma_1^2 + sigma_2^2 in each coordinate).
            Defaults: dx = 0.005, dt = dx/2, sigmas 0.05 0.4 0.025.
  book      the book's regularisation: the Laplace cutoff kappa_delta in time,
            convolution with p_eps (covariance eps) in space.  Widths are time
            cutoffs delta (--deltas), eps = sigma_x^2 common to all.  The widths
            are drawn by coupled_family_1d, which targets the book's joint law.
            Defaults: dx = 0.01, dt = 0.0005, deltas 0.00625 0.05 0.0125,
            sigma_x = 0.05.

The sample is the FIRST seed of the run (seed 0); no other seed is drawn.  The
first width is the main picture, the second is drawn beside it in the two-width
figure; further widths are computed for the manifest only.  Writes
figures/<name>*.png (300 dpi), figures/<name>.manifest.json, and the arrays
under out/ (git-ignored):

    python3 scripts/m2_figure_1d.py --time-reg gaussian     # figures/u1d_gaussian*
    python3 scripts/m2_figure_1d.py --time-reg book         # figures/u1d_book_cutoff*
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from strwave.noise import (SmoothedRieszNoise1D, coupled_family_1d,  # noqa: E402
                           fourier_pair_cross_error, fourier_white)
from strwave.wave import box_halfwidth, leapfrog_1d  # noqa: E402
from strwave import provenance  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deck_fonts import deck_rc, deck_sizes, math_ticks  # noqa: E402

CM = 1 / 2.54
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def git(*args):
    """git in the repository that holds this script (not the current directory)."""
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True,
                          text=True).stdout.strip()


def simulate_gaussian(X, T, dx, sigmas, seed, a0, a, workers):
    """Gaussian mollifiers of standard deviation sigma in t and x; one Fourier
    white noise for every width; dt = dx/2 and the rigorous box X + 2T + 2dx."""
    dt = dx / 2
    H = box_halfwidth(X, T, dx, dt)
    half = int(np.ceil(H / dx))
    nx = 2 * half + 1
    x = dx * (np.arange(nx) - half)
    nt = int(round(T / dt)) + 1
    shown = np.abs(x) <= X + 1e-12
    xi, out, reports, samplers = None, {}, {}, {}
    for sig in sigmas:
        nz = SmoothedRieszNoise1D(nt, dt, nx, dx, a0, a, sig**2, sig**2, workers=workers,
                                  time_reg="heat")
        reports[sig] = nz.check_embedding(tol=1e-5)
        if xi is None:
            xi = fourier_white(seed, nz.shape_emb)
        W = nz.sample(xi)
        samplers[sig] = nz
        t, U = leapfrog_1d(np.ones(nx), W, dt, dx, save_every=1)
        out[sig] = (U[:, shown], W[:, shown])
        del W, U
    del xi
    cross = {f"{s1} with {s2}": fourier_pair_cross_error(samplers[s1], samplers[s2])
             for i, s1 in enumerate(sigmas) for s2 in sigmas[i + 1:]}
    return dict(t=t, x=x[shown], dt=dt, nt=nt, nx_box=nx, box_halfwidth=half * dx,
                box_check="rigorous: dt = dx/2, half-width >= X + 2T + 2dx",
                fields=out, embedding=reports, cross=cross)


def simulate(X, T, dx, sigmas, seed, a0, a, workers, dt=None, sigma_x=None, box_extra=2.0):
    """The book's regularisation.  sigmas: time cutoffs delta; eps = sigma_x^2
    (or delta^2 if sigma_x is None).

    With dt = dx/2 the box is the rigorous X + 2T + 2dx.  With a smaller dt the
    numerical domain of dependence is wider than the physical one (speed 1); the box is then
    X + T + box_extra and the caller measures the effect of the box directly."""
    if dt is None:
        dt = dx / 2
    H = box_halfwidth(X, T, dx, dt) if dt >= dx / 2 else X + T + box_extra
    half = int(np.ceil(H / dx))
    nx = 2 * half + 1
    x = dx * (np.arange(nx) - half)
    nt = int(round(T / dt)) + 1
    shown = np.abs(x) <= X + 1e-12
    out, reports, box_check = {}, {}, "rigorous: dt = dx/2, half-width >= X + 2T + 2dx"
    order = sorted(sigmas, reverse=True)            # smoothest first
    epsf = (lambda s: s * s) if sigma_x is None else (lambda s: sigma_x**2)
    fam = coupled_family_1d(seed, nt, dt, nx, dx, a0, a, [(s, epsf(s)) for s in order],
                            workers=workers)
    for (delta, eps, W, rep), sig in zip(fam, order):
        emb = rep.get("component_embedding")
        if emb is not None and max(emb["time_clip_cov_error"], emb["space_clip_cov_error"]) > 1e-5:
            raise RuntimeError(f"embedding error too large: {rep}")
        reports[sig] = rep
        t, U = leapfrog_1d(np.ones(nx), W, dt, dx, save_every=1)
        if sig == sigmas[0] and dt < dx / 2:
            # box check: the same noise on a box smaller by 1 on each side
            k = int(round(1.0 / dx))
            _, Us = leapfrog_1d(np.ones(nx - 2 * k), np.ascontiguousarray(W[:, k:-k]), dt, dx,
                                save_every=nt - 1)
            ref = U[-1][shown]
            box_check = {"scope": "certifies the final-time profile u(T) on the shown region, "
                                  "not every time of the plot",
                         "shrink_each_side": k * dx,
                         "max_rel_change_u_T_shown": float(
                             np.abs(Us[-1][shown[k:-k]] - ref).max() / np.abs(ref).max())}
        out[sig] = (U[:, shown], W[:, shown])
        del W, U
    return dict(t=t, x=x[shown], dt=dt, nt=nt, nx_box=nx, box_halfwidth=half * dx,
                box_check=box_check,
                fields=out, embedding=reports)


def signed_log(u, centre=1.0, scale=1.0):
    """asinh((u - centre) / scale): linear near the initial value, log far away."""
    return np.arcsinh((u - centre) / scale)


def draw_u(ax, t, x, U, vlim, cmap):
    g = signed_log(U)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=vlim[0], vmax=vlim[1])
    im = ax.imshow(g, origin="lower", aspect="auto", cmap=cmap, norm=norm,
                   extent=[x[0], x[-1], t[0], t[-1]], interpolation="nearest",
                   rasterized=True)
    return im


def u_ticks(vlim, compact=False):
    # 0 marks where u changes sign; 1 is the initial value (the centre of the map)
    vals = [-1000, -100, -10, 0, 1, 10, 100, 1000, 10**4, 10**5, 10**6]
    if compact:     # horizontal colour bars: every other decade
        vals = [-1000, -10, 0, 1, 10, 1000, 10**5]
    keep = [v for v in vals if vlim[0] <= signed_log(v) <= vlim[1]]
    labels = {0: "$0$", 1: "$1$", 10: "$10$", -10: "$-10$", 100: "$100$", -100: "$-100$",
              1000: "$10^3$", -1000: "$-10^3$", 10**4: "$10^4$",
              10**5: "$10^5$", 10**6: "$10^6$"}
    return [signed_log(v) for v in keep], [labels[v] for v in keep]


def crossing(t, A1, A2, w1, w2, level=0.10):
    """Relative L2 change over the shown x at every saved time, both references:
    the value at T and the last time below `level` before the first crossing."""
    fine, coarse = (A2, A1) if w2 < w1 else (A1, A2)
    out = {}
    for ref, R in (("narrower_width_ref", fine), ("wider_width_ref", coarse)):
        d = np.linalg.norm(A1 - A2, axis=1) / np.linalg.norm(R, axis=1)
        fail = np.where(d >= level)[0]
        out[ref] = {"at_T": float(d[-1]), "max_over_t": float(d.max()),
                    f"last_t_below_{level:g}": float(t[fail[0] - 1]) if fail.size else None,
                    "below_again_after_first_crossing": bool((d[fail[0]:] < level).any())
                    if fail.size else None}
    return {"change_over_time": out}


def noise_block(gauss, a0, a, sx, sim):
    common = {"covariance_unsmoothed_target": "|s-t|^(-alpha_0) |x-y|^(-alpha), amplitude 1 "
                                              "(the covariance before regularisation)",
              "alpha_0": a0, "alpha": a}
    if gauss:
        return {**common,
                "regularisation": "Gaussian mollifiers in t and in x, standard deviation sigma "
                                  "(variance sigma^2) in both; the covariance is "
                                  "|.|^(-alpha_0) and |.|^(-alpha) each convolved with the "
                                  "Gaussian of variance 2 sigma^2.  Gaussian in time and space; "
                                  "the book's regularisation in time is different (Laplace "
                                  "cutoff kappa_delta, see --time-reg book).",
                "coupling_across_widths": "one Fourier white noise weighted by the square roots "
                                          "of the embedding spectra at each width",
                "two_width_cross_covariance_error": {
                    "target": "in each coordinate the kernel smoothed by the Gaussian of "
                              "variance sigma_1^2 + sigma_2^2 (mollifier variances summed)",
                    "measure": "largest deviation on the used lags over the target's zero-lag "
                               "value, computed exactly from the embedding eigenvalues",
                    "pairs": sim["cross"]},
                "sampler": "circulant embedding, pad 2, smooth continuation beyond the used "
                           "lags; accuracy as in embedding_report (clipping error relative to "
                           "the variance)",
                "embedding_report": {str(k): v for k, v in sim["embedding"].items()}}
    return {**common,
            "regularisation": "the book's W_(eps, delta): in time the Laplace cutoff "
                              "kappa_delta(u) = Gamma(a)^-1 int_0^(1/delta) e^(-lambda|u|) "
                              "lambda^(a-1) d lambda (book, E:pairing-source-covariance); "
                              "in space W convolved with p_eps, the Gaussian density of "
                              "covariance eps (book convention), so spatial covariance "
                              "p_(2 eps) * |.|^(-alpha)",
            "widths_listed_are": "time cutoffs delta; eps = sigma_x^2 common to all"
                                 if sx else "delta = sigma, eps = sigma^2",
            "eps": (sx**2 if sx else None), "sigma_x": sx,
            "coupling_across_widths": "targets the book's joint law (strwave.noise."
                                      "coupled_family_1d): time by common-prefix increments, "
                                      "space by the heat semigroup; all widths listed are one "
                                      "coupled draw from the seed.  Accuracy: the embedding "
                                      "diagnostics per component below; with unequal spatial "
                                      "widths also the discretised heat convolution, which those "
                                      "diagnostics do not measure (here all widths share eps, so "
                                      "no convolution is applied)" if sx else
                                      "targets the book's joint law (coupled_family_1d); "
                                      "accuracy: embedding diagnostics below and the "
                                      "discretised heat convolution (not measured by them)",
            "sampler": "circulant embedding of each component covariance, pad 2, smooth "
                       "continuation beyond the used lags",
            "components": {str(k): v for k, v in sim["embedding"].items()}}


def style():
    plt.rcParams.update({
        "font.size": 10, "axes.labelsize": 11, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "axes.linewidth": 0.6,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-reg", dest="time_reg", choices=["gaussian", "book"], required=True)
    ap.add_argument("--X", type=float, default=10.0)
    ap.add_argument("--T", type=float, default=5.0)
    ap.add_argument("--dx", type=float, default=None)
    ap.add_argument("--deltas", "--sigmas", dest="sigmas", type=float, nargs="+", default=None,
                    help="widths (book: time cutoffs delta; gaussian: standard deviations "
                         "sigma); first is the main picture, second drawn beside it")
    ap.add_argument("--sigma_x", type=float, default=0.05,
                    help="book only: spatial width, eps = sigma_x^2 (0 means eps = delta^2)")
    ap.add_argument("--dt", type=float, default=None, help="book only (gaussian: dx/2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--outdir", default=REPO,
                    help="writes <outdir>/figures and <outdir>/out (default: the repository)")
    args = ap.parse_args()
    gauss = args.time_reg == "gaussian"
    defaults = ({"dx": 0.005, "sigmas": [0.05, 0.4, 0.025], "name": "u1d_gaussian"} if gauss
                else {"dx": 0.01, "dt": 0.0005, "sigmas": [0.00625, 0.05, 0.0125],
                      "name": "u1d_book_cutoff"})
    for k, v in defaults.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    os.chdir(args.outdir)
    prov = provenance.start()
    a0 = a = 0.5
    t0 = time.time()
    sx = args.sigma_x if (args.sigma_x > 0 and not gauss) else None
    if gauss:
        sim = simulate_gaussian(args.X, args.T, args.dx, args.sigmas, args.seed, a0, a,
                                args.workers)
    else:
        sim = simulate(args.X, args.T, args.dx, args.sigmas, args.seed, a0, a, args.workers,
                       dt=args.dt, sigma_x=sx)
    os.makedirs("out", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    sig_main = args.sigmas[0]
    t, x = sim["t"], sim["x"]
    U, W = sim["fields"][sig_main]
    digests = {}
    for sig, (Us, Ws) in sim["fields"].items():
        np.save(f"out/{args.name}_u_sigma{sig}.npy", Us.astype(np.float32))
        np.save(f"out/{args.name}_W_sigma{sig}.npy", Ws.astype(np.float32))
        digests[str(sig)] = hashlib.sha256(np.ascontiguousarray(Us).tobytes()).hexdigest()

    style()
    cmap = plt.get_cmap("RdBu_r")
    drawn = args.sigmas[:2]
    allg = [signed_log(sim["fields"][s][0]) for s in drawn]
    vlim = (min(g.min() for g in allg), max(g.max() for g in allg))
    vlim = (min(vlim[0], -1.0), vlim[1])
    ticks, labels = u_ticks(vlim)
    cticks, clabels = u_ticks(vlim, compact=True)

    # Figure 1: the main picture, u(t, x) at the main width.
    fig, ax = plt.subplots(figsize=(11 * CM, 6.2 * CM), constrained_layout=True)
    im = draw_u(ax, t, x, U, vlim, cmap)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$t$")
    cb = fig.colorbar(im, ax=ax, ticks=ticks, pad=0.02)
    cb.ax.set_yticklabels(labels)
    cb.set_label("$u(t,x)$")
    fig.savefig(f"figures/{args.name}.png", dpi=300)
    plt.close(fig)

    # Figure 2: noise sample beside u.
    # the Gaussian picture is shown on a slide: the deck's fonts at the deck's sizes
    # (scripts/deck_fonts.py); the book's keeps matplotlib's defaults
    rc2 = deck_rc("u1d_gaussian_with_noise", 11) if gauss else {}
    TL, TK = deck_sizes("u1d_gaussian_with_noise", 11) if gauss else (10, 8)
    with matplotlib.rc_context(rc2):
        fig, axs = plt.subplots(1, 2, figsize=(11 * CM, 5.4 * CM), constrained_layout=True,
                                sharey=True)
        wl = np.abs(W).max()
        imw = axs[0].imshow(W, origin="lower", aspect="auto", cmap="PuOr_r",
                            vmin=-wl, vmax=wl, extent=[x[0], x[-1], t[0], t[-1]],
                            interpolation="nearest", rasterized=True)
        axs[0].set_xlabel("$x$")
        axs[0].set_ylabel("$t$")
        # Gaussian run: the field is u_eps, eps the mollifier's standard deviation (no picture
        # of a simulated field is labelled u, which is reserved for the Stratonovich solution)
        eps_tag = f", $\\varepsilon = {sig_main:g}$"
        axs[0].set_title("noise $\\dot W_\\varepsilon$" + eps_tag if gauss
                         else "noise $\\dot W$ (regularised)", fontsize=TL)
        cbw = fig.colorbar(imw, ax=axs[0], location="bottom", shrink=0.8, pad=0.02)
        cbw.ax.tick_params(labelsize=TK)
        if gauss:
            math_ticks(axs[0], axs[1], cbw.ax)
        im = draw_u(axs[1], t, x, U, vlim, cmap)
        axs[1].set_xlabel("$x$")
        axs[1].set_title("solution $u_\\varepsilon$" + eps_tag if gauss else "solution $u$",
                         fontsize=TL)
        cb = fig.colorbar(im, ax=axs[1], location="bottom", ticks=cticks, shrink=0.8, pad=0.02)
        cb.ax.set_xticklabels(clabels, fontsize=TK)
        fig.savefig(f"figures/{args.name}_with_noise.png", dpi=300)
        plt.close(fig)

    # Figure 3: the same sample at two widths.
    if len(args.sigmas) > 1:
        s2 = args.sigmas[1]
        fig, axs = plt.subplots(1, 2, figsize=(11 * CM, 5.4 * CM), constrained_layout=True,
                                sharey=True)
        for ax_, s in zip(axs, [s2, sig_main]):
            im = draw_u(ax_, t, x, sim["fields"][s][0], vlim, cmap)
            ax_.set_xlabel("$x$")
            ax_.set_title(f"width {s:g}" if gauss else f"$\\delta = {s:g}$", fontsize=10)
        axs[0].set_ylabel("$t$")
        cb = fig.colorbar(im, ax=list(axs), location="bottom", ticks=cticks, shrink=0.6, pad=0.02)
        cb.ax.set_xticklabels(clabels, fontsize=8)
        cb.set_label("$u(t,x)$", fontsize=9)
        fig.savefig(f"figures/{args.name}_two_widths.png", dpi=300)
        plt.close(fig)

    shown_T = U[-1]
    width_diffs = []
    for i, s1 in enumerate(args.sigmas):
        for s2_ in args.sigmas[i + 1:]:
            A1, A2 = sim["fields"][s1][0], sim["fields"][s2_][0]
            width_diffs.append({
                "widths": [s1, s2_],
                "l2_rel_diff_at_T": float(np.linalg.norm(A1[-1] - A2[-1]) / np.linalg.norm(A2[-1])),
                "l2_rel_diff_spacetime": float(np.linalg.norm(A1 - A2) / np.linalg.norm(A2)),
                "max_abs_diff_asinh_scale": float(np.abs(signed_log(A1) - signed_log(A2)).max()),
                **crossing(t, A1, A2, s1, s2_),
            })
    manifest = {
        "equation": "u_tt = u_xx + u W_sigma, u(0,x)=1, u_t(0,x)=0, d=1",
        "noise": noise_block(gauss, a0, a, sx, sim),
        "time_regularisation": "gaussian" if gauss else "book",
        "sigma_x_over_dx": ({str(s_): s_ / args.dx for s_ in args.sigmas} if gauss
                            else (sx / args.dx if sx else {str(s_): s_ / args.dx for s_ in args.sigmas})),
        ("sigma_over_dt" if gauss else "delta_over_dt"): {str(s_): s_ / sim["dt"] for s_ in args.sigmas},
        "sigmas": args.sigmas, "main_sigma": sig_main,
        "drawn_sigmas": drawn,
        "width_differences_same_sample": width_diffs,
        "seed": args.seed,
        "seed_policy": "first seed of the run; no other seed was drawn for this figure",
        "same_randomness_across_widths": ("one Fourier white noise weighted by the square roots "
                                          "of the spectra at each width" if gauss else
                                          "one coupled draw targeting the book's joint law"),
        "grid": {"dx": args.dx, "dt": sim["dt"], "scheme": "leapfrog, 2nd order",
                 "X_shown": args.X, "T": args.T, "box_halfwidth": sim["box_halfwidth"],
                 "nx_box": sim["nx_box"], "nt": sim["nt"],
                 "boundary": "periodic",
                 "box_check": sim["box_check"]},
        "colour": "asinh(u - 1): linear near u = 1, logarithmic far from it; diverging map "
                  "RdBu_r centred at the initial value u = 1, so blue is below 1, not below 0; "
                  "colour bar ticks are values of u, with a tick at 0 where u changes sign",
        "u_range_shown": [float(U.min()), float(U.max())],
        "u_at_T": {"min": float(shown_T.min()), "median": float(np.median(shown_T)),
                   "max": float(shown_T.max())},
        "sha256_of_u_float64": digests,
        "files": [f"figures/{args.name}.png", f"figures/{args.name}_with_noise.png",
                  f"figures/{args.name}_two_widths.png"],
        "caption": ((f"One sample of the smoothed equation: noise smoothed by Gaussians of "
                     f"standard deviation {sig_main:g} in t and in x (not the book's "
                     "regularisation in time)" if gauss else
                     f"One sample of the regularised equation (the book's regularisation, "
                     f"time cutoff delta = {sig_main:g}"
                     + (f", spatial width eps = {sx**2:g})" if sx else f", eps = {sig_main**2:g})"))
                    + ", alpha = alpha_0 = 1/2, started from u = 1 at rest; colour asinh(u - 1), "
                    "linear near 1 and logarithmic far from it. It illustrates the model; it "
                    "does not test the theorem."),
        **provenance.finish(prov),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "host_cores_used": args.workers,
        "seconds": round(time.time() - t0),
    }
    # keep the movie record of an earlier run when the main field is the same, bit for bit
    old = f"figures/{args.name}.manifest.json"
    if os.path.exists(old):
        prev = json.load(open(old))
        if "movie" in prev and prev.get("sha256_of_u_float64", {}).get(str(sig_main)) == \
                digests[str(sig_main)]:
            manifest["movie"] = prev["movie"]
    with open(f"figures/{args.name}.manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(json.dumps({k: manifest[k] for k in ("u_range_shown", "u_at_T", "commit",
                                                "tree_dirty", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
