"""One sample of the equation driven by the book's regularised noise, at time cutoffs that halve.

    u_tt = u_xx + u W_(eps, delta),   u(0, x) = 1,   u_t(0, x) = 0,   d = 1,

W_(eps, delta) the book's regularisation (scripts/m2_figure_1d.py --time-reg book): the Laplace
cutoff kappa_delta in time, convolution with p_eps in space.  The run of figures/u1d_book_cutoff
and nothing else changed: seed 0, dx = 0.01, dt = 0.0005, |x| <= 10, 0 <= t <= 5, eps = 0.0025
(sigma_x = 0.05) common to all cutoffs, one coupled draw (strwave.noise.coupled_family_1d) of the
time cutoffs delta = 0.1, 0.05, 0.025, 0.0125, 0.00625.

Only the time cutoff varies.  The family draws one SeedSequence child per component, so this list
of cutoffs is a different realisation from the three-cutoff picture figures/u1d_book_cutoff*, and
a different sample from the Gaussian series (another construction): the two series are two
samples.  The figure shows five solutions for one noise sample and the differences computed here;
it shows no limit and no rate.

Writes figures/u1d_book_eps_series.png, one file per cutoff (figures/u1d_book_eps_0p1.png, ...),
figures/u1d_book_eps_series.manifest.json and the arrays under out/ (git-ignored):

    python3 scripts/m2_book_series_1d.py
"""

import hashlib
import json
import os
import platform
import sys
import time

import matplotlib
import numpy as np
import scipy

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from m2_figure_1d import CM, draw_u, noise_block, signed_log, simulate, style, u_ticks  # noqa: E402
from m2_eps_series_1d import rel, tag  # noqa: E402
from deck_fonts import deck_rc, deck_sizes, math_ticks  # noqa: E402
from strwave import provenance  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, ".."))
DELTAS = [0.1, 0.05, 0.025, 0.0125, 0.00625]       # largest first, as drawn
BOOK = "figures/u1d_book_cutoff.manifest.json"
GSERIES = "figures/u1d_gaussian_eps_series.manifest.json"
X, T, DX, DT, SX, SEED = 10.0, 5.0, 0.01, 0.0005, 0.05, 0
A0 = A = 0.5
SYM = "u^{\\varepsilon,\\delta}"
# the series picture, shown on a slide, prints the book's glyph epsilon (lunate) for the spatial
# variance, as the slide text does; varepsilon is the Gaussian's standard deviation in the deck.
# It is set in the deck's Computer Modern mathematics, where \epsilon is the lunate glyph
# (matplotlib's default mathtext draws \epsilon and \varepsilon alike).  The single-cutoff
# files, used on no slide, keep their first labels.
SYM_DECK = "u^{\\epsilon,\\delta}"


def pct(v):
    return round(100 * v, 2)


def main():
    os.chdir(REPO)
    prov = provenance.start()
    t0 = time.time()
    book = json.load(open(BOOK))
    g = book["grid"]
    assert (g["dx"], g["dt"], g["X_shown"], g["T"], book["seed"], book["noise"]["sigma_x"]) == \
        (DX, DT, X, T, SEED, SX), "parameters of figures/u1d_book_cutoff differ"
    # the roughest cutoff first: simulate() checks the box on its first width
    order = [DELTAS[-1]] + DELTAS[:-1]
    sim = simulate(X, T, DX, order, SEED, A0, A, workers=16, dt=DT, sigma_x=SX)
    t, x = sim["t"], sim["x"]
    U = {d: sim["fields"][d][0] for d in DELTAS}
    digests = {str(d): hashlib.sha256(np.ascontiguousarray(U[d]).tobytes()).hexdigest()
               for d in DELTAS}
    known = book["sha256_of_u_float64"]
    reproduced = {k: digests.get(k) == v for k, v in known.items()}
    os.makedirs("out", exist_ok=True)
    for d in DELTAS:
        np.save(f"out/u1d_book_eps_series_u_delta{d}.npy", U[d].astype(np.float32))

    consecutive = [{**rel(U[d1], U[d2], t), "widths": [d1, d2],
                    "l2_rel_diff_at_T_wider_ref": float(np.linalg.norm(U[d1][-1] - U[d2][-1])
                                                        / np.linalg.norm(U[d1][-1]))}
                   for d1, d2 in zip(DELTAS, DELTAS[1:])]
    against = [{**rel(U[d], U[DELTAS[-1]], t), "widths": [d, DELTAS[-1]]} for d in DELTAS[:-1]]
    key = lambda c: f"{c['widths'][0]:g} vs {c['widths'][1]:g}"

    # colour: frame 6's map; the Gaussian series' limits if at most 1% of the pixels lie
    # outside them at every cutoff, otherwise this series' own limits
    gl = tuple(json.load(open(GSERIES))["colour"]["limits_asinh"])
    frac = lambda lim: {str(d): float(np.mean((signed_log(U[d]) < lim[0])
                                              | (signed_log(U[d]) > lim[1]))) for d in DELTAS}
    out_g = frac(gl)
    if max(out_g.values()) <= 0.01:
        vlim, which = gl, "the Gaussian series' limits (at most 1% of the pixels outside at every cutoff)"
    else:
        allg = [signed_log(U[d]) for d in DELTAS]
        vlim = (min(min(v.min() for v in allg), -1.0), max(v.max() for v in allg))
        which = "this series' own limits (more than 1% of the pixels outside the Gaussian series' limits at some cutoff)"
    outside = frac(vlim)
    ticks, labels = u_ticks(vlim)
    cmap = plt.get_cmap("RdBu_r")
    style()

    # the series, in the layout of figures/u1d_gaussian_eps_series.png
    # shown on a slide: the deck's fonts at the deck's sizes (scripts/deck_fonts.py)
    TL, TK = deck_sizes("u1d_book_eps_series", 11)
    with matplotlib.rc_context(deck_rc("u1d_book_eps_series", 11)):
        fig = plt.figure(figsize=(11 * CM, 5.5 * CM))
        left, right, bottom, top = 0.085, 0.985, 0.135, 0.915   # bottom: room for x at the deck's size
        gw, gh = 0.035, 0.20
        w = (right - left - 2 * gw) / 3
        h = (top - bottom - gh) / 2
        for k, d in enumerate(DELTAS):
            r, c = divmod(k, 3)
            ax = fig.add_axes([left + c * (w + gw), bottom + (1 - r) * (h + gh), w, h])
            im = draw_u(ax, t, x, U[d], vlim, cmap)
            ax.set_title(f"${SYM_DECK}$, $\\delta = {d:g}$", fontsize=TL, pad=3)
            ax.set_xticks([-5, 0, 5])
            ax.set_yticks([0, 5])
            ax.tick_params(labelsize=TK, length=2, pad=1.5)
            math_ticks(ax)
            if c == 0:
                ax.set_ylabel("$t$", fontsize=TL, labelpad=1)
            else:
                ax.set_yticklabels([])
            if r == 1 or c == 2:
                ax.set_xlabel("$x$", fontsize=TL, labelpad=0)
        x6 = left + 2 * (w + gw)
        fig.text(x6 + 0.5 * w, bottom + 0.85 * h, f"$\\epsilon = {SX**2:g}$", ha="center",
                 va="center", fontsize=TL)
        cax = fig.add_axes([x6 + 0.06 * w, bottom + 0.42 * h, 0.88 * w, 0.09 * h])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=u_ticks(vlim, True)[0])
        cb.ax.set_xticklabels(u_ticks(vlim, True)[1], fontsize=TK)
        cb.ax.tick_params(length=2, pad=1)
        cb.set_label(f"${SYM_DECK}(t,x)$", fontsize=TL, labelpad=1)
        fig.savefig("figures/u1d_book_eps_series.png", dpi=300)
        plt.close(fig)

    singles = []
    for d in DELTAS:
        fig = plt.figure(figsize=(11 * CM, 6.2 * CM))
        ax = fig.add_axes([0.10, 0.17, 0.70, 0.72])
        cax = fig.add_axes([0.83, 0.17, 0.025, 0.72])
        im = draw_u(ax, t, x, U[d], vlim, cmap)
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_xlabel("$x$")
        ax.set_ylabel("$t$")
        ax.set_title(f"${SYM}$, $\\varepsilon = {SX**2:g}$, $\\delta = {d:g}$", fontsize=10)
        cb = fig.colorbar(im, cax=cax, ticks=ticks)
        cb.ax.set_yticklabels(labels)
        cb.set_label(f"${SYM}(t,x)$")
        name = f"figures/u1d_book_eps_{tag(d)}.png"
        fig.savefig(name, dpi=300)
        plt.close(fig)
        singles.append(name)

    old = {frozenset(c["widths"]): c for c in book["width_differences_same_sample"]}
    old_pair = old.get(frozenset((0.0125, 0.00625)))
    manifest = {
        "what": "one sample of u_tt = u_xx + u W_(eps,delta), u(0)=1, u_t(0)=0, d = 1, with the "
                "book's regularised noise at five time cutoffs delta of one coupled draw and one "
                "spatial width eps",
        "symbol": "u^{eps,delta}, the book's regularised solution",
        "alpha_0": A0, "alpha": A, "seed": SEED, "deltas": DELTAS, "eps": SX**2, "sigma_x": SX,
        "only_the_time_cutoff_varies": "the spatial width eps = sigma_x^2 = 0.0025 (sigma_x = 0.05, "
                                       "five cells) is held fixed to isolate the time cutoff",
        "realisation": {
            "statement": "coupled_family_1d draws one SeedSequence child per component (the field "
                         "at the largest cutoff and one band increment per further cutoff), so "
                         "this list of five cutoffs is NOT the realisation of "
                         "figures/u1d_book_cutoff (three cutoffs); it is also not the sample of "
                         "the Gaussian series (another construction): the two series are two "
                         "samples",
            "fields_of_u1d_book_cutoff_reproduced": reproduced,
            "pair_0.0125_vs_0.00625": {
                "this_series_percent_narrower_ref": pct(consecutive[3]["l2_rel_diff_at_T"]),
                "this_series_percent_wider_ref": pct(consecutive[3]["l2_rel_diff_at_T_wider_ref"]),
                "u1d_book_cutoff_percent_narrower_ref":
                    pct(old_pair["change_over_time"]["narrower_width_ref"]["at_T"])
                    if old_pair else None,
                "u1d_book_cutoff_percent_wider_ref":
                    pct(old_pair["change_over_time"]["wider_width_ref"]["at_T"])
                    if old_pair else None}},
        "successive_percent_at_t5": {key(c): pct(c["l2_rel_diff_at_T"]) for c in consecutive},
        "successive_percent_spacetime": {key(c): pct(c["l2_rel_diff_spacetime"])
                                         for c in consecutive},
        "successive_percent_max_over_t": {key(c): pct(c["max_over_t_of_l2_rel_diff"])
                                          for c in consecutive},
        "successive_percent_at_t5_wider_ref": {key(c): pct(c["l2_rel_diff_at_T_wider_ref"])
                                               for c in consecutive},
        "against_0.00625_percent_at_t5": {key(c): pct(c["l2_rel_diff_at_T"]) for c in against},
        "differences": {
            "convention": "relative L2 difference over |x| <= 10, the NARROWER cutoff as "
                          "reference unless the key says wider_ref: at t = 5, over the whole "
                          "space-time window, and the largest over the saved times",
            "consecutive": consecutive, "against_0.00625": against,
            "scope": "one seed, one grid, the spatial width fixed; successive differences of one "
                     "sample, not a limit and not a rate"},
        "noise": noise_block(False, A0, A, SX, sim),
        "delta_over_dt": {str(d): d / DT for d in DELTAS},
        "sigma_x_over_dx": SX / DX,
        "grid": {"dx": DX, "dt": DT, "X_shown": X, "T": T, "box_halfwidth": sim["box_halfwidth"],
                 "nx_box": sim["nx_box"], "nt": sim["nt"], "boundary": "periodic",
                 "box_check": {**sim["box_check"], "at_delta": DELTAS[-1]},
                 "scheme": "leapfrog, 2nd order"},
        "colour": {"map": "frame 6's: asinh(u - 1), RdBu_r centred at u = 1",
                   "limits": which, "limits_asinh": list(vlim),
                   "fraction_outside_gaussian_series_limits": out_g,
                   "fraction_of_pixels_outside_the_scale": outside},
        "sha256_of_u_float64": digests,
        "files": {"series": "figures/u1d_book_eps_series.png", "single": singles},
        **provenance.finish(prov),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "host_cores_used": 16,
        "seconds": round(time.time() - t0),
    }
    with open("figures/u1d_book_eps_series.manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(json.dumps({k: manifest[k] for k in manifest if "percent" in k or k in
                      ("realisation", "colour", "tree_dirty", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
