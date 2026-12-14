"""The time covariance of the noise under the two smoothings, from exact formulas (no wave solved).

The unsmoothed time covariance is |u|^(-a0), a0 = 1/2.

  book      the Laplace cutoff (strwave.covariance.laplace_cutoff_riesz)
                kappa_delta(u) = Gamma(a0)^-1 int_0^(1/delta) e^(-lambda|u|) lambda^(a0-1) d lambda
                               = |u|^(-a0) P(a0, |u|/delta),   kappa_delta(0) = delta^(-a0) / Gamma(a0+1);
  gaussian  the noise mollified in time by the Gaussian of standard deviation eps, so the
            covariance is |.|^(-a0) smoothed at standard deviation sqrt(2) eps
            (strwave.covariance.smoothed_riesz with var = eps^2): E|u + sqrt(2) eps Z|^(-a0).

Divided by |u|^(-a0), both are functions of |u|/width alone: P(a0, r) with r = |u|/delta, and
r^a0 E|r + sqrt(2) Z|^(-a0) with r = |u|/eps.  The script checks this on the widths of the two
series, and checks every closed form against direct quadrature of its defining integral.

Writes figures/time_kernel_book_cutoffs.png, figures/time_kernel_ratio.png and
figures/time_kernels.manifest.json, and the tables figures/time_kernel_book_cutoffs.dat and
figures/time_kernel_ratio.dat (for redrawing with pgfplots):

    python3 scripts/time_kernels.py
"""

import hashlib
import json
import os
import platform
import sys

import matplotlib
import numpy as np
import scipy
from scipy import integrate, optimize, special

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from strwave.covariance import laplace_cutoff_riesz, smoothed_riesz  # noqa: E402
from strwave import provenance  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, ".."))
CM = 1 / 2.54
A0 = 0.5
DELTAS = [0.1, 0.05, 0.025, 0.0125, 0.00625]       # the book series
EPSS = [0.4, 0.2, 0.1, 0.05, 0.025]                 # the Gaussian series
RMAX = 6.0
# set at half the text width of the slides (the series pictures, 11 cm, are set at about
# 10.4 cm), so the type sizes below are the sizes seen
W_CM = 5.2
H_CM = 5.4


def tag(v):
    return f"{v:g}".replace(".", "p")


def book_ratio(r):
    return special.gammainc(A0, np.asarray(r, float))


def gauss_ratio(r):
    """|u|^a0 E|u + sqrt2 eps Z|^-a0 at eps = 1, u = r (the value depends on r only)."""
    r = np.asarray(r, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = r**A0 * smoothed_riesz(r, A0, 1.0)
    return np.where(r == 0, 0.0, out)


def kappa_quad(u, delta):
    """Gamma(a0)^-1 int_0^(1/delta) e^(-lambda u) lambda^(-1/2) d lambda, lambda = s^2."""
    v, _ = integrate.quad(lambda s: 2 * np.exp(-s * s * u), 0, 1 / np.sqrt(delta),
                          epsabs=0, epsrel=1e-13, limit=200)
    return v / special.gamma(A0)


def gauss_cov_quad(u, eps):
    """E|u + sqrt2 eps Z|^(-1/2) = int |y|^(-1/2) phi_(u, 2 eps^2)(y) dy, y = +-s^2 on each side."""
    sd = np.sqrt(2) * eps
    dens = lambda y: np.exp(-0.5 * ((y - u) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    f = lambda s: 2 * (dens(s * s) + dens(-s * s))
    top = np.sqrt(abs(u) + 12 * sd)
    v, _ = integrate.quad(f, 0, top, epsabs=0, epsrel=1e-13, limit=400,
                          points=[np.sqrt(abs(u))] if u else None)
    tail, _ = integrate.quad(f, top, np.inf, epsabs=1e-300, limit=200)
    return v + tail


def style():
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.6,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})


def main():
    os.chdir(REPO)
    prov = provenance.start()

    # --- quadrature checks ------------------------------------------------------------------
    us = np.concatenate([[0.0], np.geomspace(1e-3, 1, 25)])
    q_book = max(abs(kappa_quad(u, d) - laplace_cutoff_riesz(np.array([u]), A0, d)[0])
                 / laplace_cutoff_riesz(np.array([u]), A0, d)[0] for d in DELTAS for u in us)
    q_gauss = max(abs(gauss_cov_quad(u, e) - smoothed_riesz(np.array([u]), A0, e * e)[0])
                  / smoothed_riesz(np.array([u]), A0, e * e)[0]
                  for e in EPSS for u in np.concatenate([us, [2.0, 5.0]]))

    # --- the ratios depend on |u|/width only --------------------------------------------------
    r = np.linspace(0, RMAX, 1201)
    rb, rg = book_ratio(r), gauss_ratio(r)
    sc_book = max(np.abs(np.where(r > 0, laplace_cutoff_riesz(r * d, A0, d) * (r * d) ** A0, 0)
                         - rb).max() for d in DELTAS)
    with np.errstate(divide="ignore", invalid="ignore"):
        sc_gauss = max(np.abs(np.where(r > 0, smoothed_riesz(r * e, A0, e * e) * (r * e) ** A0, 0)
                              - rg).max() for e in EPSS)

    # --- the numbers -------------------------------------------------------------------------
    i = int(np.argmax(rg))
    opt = optimize.minimize_scalar(lambda x: -gauss_ratio(np.array([x]))[0],
                                   bounds=(max(r[i] - 0.05, 1e-6), r[i] + 0.05), method="bounded",
                                   options={"xatol": 1e-10})
    gmax, gargmax = float(-opt.fun), float(opt.x)
    gmax_quad = gauss_cov_quad(gargmax, 1.0) * gargmax ** A0
    cross = float(optimize.brentq(lambda x: gauss_ratio(np.array([x]))[0] - 1, 1e-3, gargmax,
                                  xtol=1e-12))
    assert np.all(rg[r < cross] < 1) and np.all(rg[r > cross + 1e-9] > 1)
    rfine = np.linspace(0, 50, 200001)
    bfine = book_ratio(rfine)
    k0 = {str(d): float(laplace_cutoff_riesz(np.array([0.0]), A0, d)[0] * d ** A0) for d in DELTAS}
    k0_quad = {str(d): kappa_quad(0.0, d) * d ** A0 for d in DELTAS}

    style()
    # E1: the capped kernel at the five cutoffs
    fig, ax = plt.subplots(figsize=(W_CM * CM, H_CM * CM), constrained_layout=True)
    u = np.geomspace(1e-3, 1, 400)
    cols = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(DELTAS)))
    for d, c in zip(DELTAS, cols):
        ax.plot(u, laplace_cutoff_riesz(u, A0, d), color=c, lw=1.2, label=f"{d:g}")
    ax.plot(u, u ** -A0, "k--", lw=1.0, label="$|u|^{-1/2}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 1)
    ax.set_xlabel("time lag $|u|$")
    ax.set_ylabel("covariance $\\kappa_\\delta(u)$")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.30), ncol=3,
              title="cutoff $\\delta$", title_fontsize=8, handlelength=1.1,
              columnspacing=0.8, handletextpad=0.3, labelspacing=0.15, borderaxespad=0.0)
    fig.savefig("figures/time_kernel_book_cutoffs.png", dpi=300)
    plt.close(fig)

    # E2: the ratios against |u| / width
    fig, ax = plt.subplots(figsize=(W_CM * CM, H_CM * CM), constrained_layout=True)
    ax.axhline(1.0, color="0.4", ls="--", lw=0.9)
    ax.plot(r, rb, color="#b2182b", lw=1.4, label="book, width $\\delta$")
    ax.plot(r, rg, color="#2166ac", lw=1.4, label="Gaussian, width $\\varepsilon$")
    ax.set_xlim(0, RMAX)
    ax.set_ylim(0, 1.5)
    ax.set_xlabel("time lag over width")
    ax.set_ylabel("smoothed / $|u|^{-1/2}$")
    ax.legend(frameon=False, loc="lower right", handlelength=1.4, borderaxespad=0.2)
    fig.savefig("figures/time_kernel_ratio.png", dpi=300)
    plt.close(fig)

    # tables for redrawing the two pictures with pgfplots (same formulas)
    tables = {}
    ut = np.geomspace(1e-3, 1, 200)
    cols_b = {"u": ut, "full": ut ** -A0}
    for d in DELTAS:
        cols_b[f"d{tag(d)}"] = laplace_cutoff_riesz(ut, A0, d)
    xt = RMAX * np.linspace(0, 1, 301) ** 2       # sqrt(x) evenly spaced: fine near zero
    cols_r = {"x": xt, "book": book_ratio(xt), "gaussian": gauss_ratio(xt)}
    for name, cols in (("time_kernel_book_cutoffs", cols_b), ("time_kernel_ratio", cols_r)):
        path = f"figures/{name}.dat"
        np.savetxt(path, np.column_stack(list(cols.values())), fmt="%.10e",
                   header=" ".join(cols), comments="")
        back = np.loadtxt(path, skiprows=1)
        again = {"u": lambda v: v, "full": lambda v: v ** -A0,
                 "x": lambda v: v, "book": book_ratio, "gaussian": gauss_ratio,
                 **{f"d{tag(d)}": (lambda v, d=d: laplace_cutoff_riesz(v, A0, d)) for d in DELTAS}}
        arg = back[:, 0]
        rel = max(float(np.max(np.abs(back[:, k] - again[c](arg))
                               / np.maximum(np.abs(again[c](arg)), 1e-300)))
                  for k, c in enumerate(cols) if k > 0)
        tables[path] = {"columns": list(cols), "rows": int(back.shape[0]),
                        "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
                        "max_rel_diff_table_vs_formula_evaluated_again_at_the_table_argument": rel,
                        "format": "one header row, space separated, %.10e"}
    tables["figures/time_kernel_book_cutoffs.dat"]["grid"] = \
        "|u| from 0.001 to 1, 200 points evenly spaced in log|u|; column d0p1 is the cutoff delta = 0.1 (p for the decimal point), and so on"
    tables["figures/time_kernel_ratio.dat"]["grid"] = \
        "x = |u|/width = 6 s^2, s = 0, 1/300, ..., 1 (301 points, x = 0 included, fine near 0)"

    man = {
        "what": "time covariance of the noise, alpha_0 = 1/2, under the book's Laplace cutoff and "
                "under the Gaussian mollifier, from exact formulas; no wave is solved",
        "formulas": {
            "book": "kappa_delta(u) = |u|^(-1/2) P(1/2, |u|/delta) = erf(sqrt(|u|/delta)) / "
                    "sqrt(|u|); kappa_delta(0) = delta^(-1/2) / Gamma(3/2)",
            "gaussian": "E|u + sqrt(2) eps Z|^(-1/2) (noise mollified at standard deviation eps, "
                        "covariance smoothed at sqrt(2) eps), closed form through 1F1"},
        "book_cutoffs": DELTAS, "gaussian_widths": EPSS,
        "gaussian_ratio_max": round(gmax, 6),
        "gaussian_ratio_argmax_u_over_eps": round(gargmax, 6),
        "gaussian_ratio_max_by_quadrature": round(gmax_quad, 6),
        "gaussian_ratio_crosses_one_at_u_over_eps": round(cross, 6),
        "gaussian_ratio_above_one": f"on |u|/eps in [0, {RMAX:g}] the Gaussian ratio is below one "
                                    "before gaussian_ratio_crosses_one_at_u_over_eps and above it "
                                    "after, with largest value gaussian_ratio_max",
        "book_ratio_increasing": bool(np.all(np.diff(rb) > 0)),
        "book_ratio_nondecreasing_to_50": bool(np.all(np.diff(bfine) >= 0)),
        "book_ratio_at_most_one": bool(bfine.max() <= 1.0),
        "book_ratio_checked_on": "strictly increasing on |u|/delta in [0, 6] (1201 points); "
                                 "non-decreasing and at most 1 on [0, 50] (200001 points), where "
                                 "it reaches 1 to double precision; analytically P(1/2, r) = "
                                 "erf(sqrt r) increases strictly to 1",
        "book_ratio_at_u_over_delta_1_2_6": [round(float(book_ratio(v)), 6) for v in (1, 2, 6)],
        "kappa_delta_0_times_sqrt_delta": round(1 / special.gamma(1.5), 6),
        "kappa_delta_0_times_sqrt_delta_exact": "1/Gamma(3/2) = 2/sqrt(pi)",
        "kappa_delta_0_times_sqrt_delta_per_cutoff": k0,
        "kappa_delta_0_times_sqrt_delta_per_cutoff_by_quadrature": k0_quad,
        "quadrature_check": {
            "book_max_rel_diff": q_book,
            "gaussian_max_rel_diff": q_gauss,
            "how": "book: Gamma(1/2)^-1 int_0^(1/delta) e^(-lambda u) lambda^(-1/2) d lambda with "
                   "lambda = s^2; Gaussian: int |y|^(-1/2) times the normal density of mean u and "
                   "variance 2 eps^2, y = +-s^2; scipy quad, relative tolerance 1e-13; at |u| = 0 "
                   "and 25 lags from 0.001 to 1 (Gaussian also 2 and 5), every width of the series"},
        "depends_on_scaled_variable_only": {
            "book_max_abs_diff_across_cutoffs": float(sc_book),
            "gaussian_max_abs_diff_across_widths": float(sc_gauss),
            "on": f"|u|/width in [0, {RMAX:g}], 1201 points, the five widths of each series"},
        "files": ["figures/time_kernel_book_cutoffs.png", "figures/time_kernel_ratio.png",
                  "figures/time_kernel_book_cutoffs.dat", "figures/time_kernel_ratio.dat"],
        "tables": tables,
        **provenance.finish(prov),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
    }
    with open("figures/time_kernels.manifest.json", "w") as fh:
        json.dump(man, fh, indent=1)
    print(json.dumps({k: v for k, v in man.items() if k not in ("formulas", "versions")},
                     indent=1))


if __name__ == "__main__":
    main()
