"""One sample of the Gaussian-smoothed equation in dimension one at smoothing widths that halve.

    u_tt = u_xx + u W_eps,   u(0, x) = 1,   u_t(0, x) = 0,

with W_eps the noise of covariance |s-t|^(-1/2) |x-y|^(-1/2) smoothed by Gaussian mollifiers
of standard deviation eps in t and in x (scripts/m2_figure_1d.py --time-reg gaussian; not the
book's regularisation in time).  The run of the frame-6 picture (figures/u1d_gaussian*) and
nothing else changed: seed 0, dx = 0.005, dt = dx/2, |x| <= 10, 0 <= t <= 5, the same Fourier
white noise for every width.  The fields at the widths already in
figures/u1d_gaussian.manifest.json must reproduce its hashes; the run stops otherwise.

The figure shows the five solutions u_eps of the smoothed equation for one noise sample and the
successive relative L2 differences computed here.  It does not test the book's theorem, which is
about the book's regularisation, and it shows no rate and no limit.

Writes figures/u1d_gaussian_eps_series.png, one file per width
(figures/u1d_gaussian_eps_0p4.png, ...), figures/u1d_gaussian_eps_series.manifest.json and the
arrays under out/ (git-ignored):

    python3 scripts/m2_eps_series_1d.py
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
from m2_figure_1d import (CM, draw_u, signed_log, simulate_gaussian, style,  # noqa: E402
                          u_ticks)
from deck_fonts import deck_rc, deck_sizes, math_ticks  # noqa: E402
from strwave import provenance  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, ".."))
WIDTHS = [0.4, 0.2, 0.1, 0.05, 0.025]        # largest first, as drawn
FRAME6 = "figures/u1d_gaussian.manifest.json"
X, T, DX, SEED = 10.0, 5.0, 0.005, 0
A0 = A = 0.5


def tag(s):
    return f"{s:g}".replace(".", "p")


def rel(Awide, Anarrow, t):
    """Relative L2 differences, the narrower width as reference."""
    per_t = np.linalg.norm(Awide - Anarrow, axis=1) / np.linalg.norm(Anarrow, axis=1)
    return {"widths": None,
            "l2_rel_diff_at_T": float(per_t[-1]),
            "l2_rel_diff_spacetime": float(np.linalg.norm(Awide - Anarrow)
                                           / np.linalg.norm(Anarrow)),
            "max_over_t_of_l2_rel_diff": float(per_t.max()),
            "t_of_max": float(t[per_t.argmax()])}


def main():
    os.chdir(REPO)
    prov = provenance.start()
    t0 = time.time()
    frame6 = json.load(open(FRAME6))
    g6 = frame6["grid"]
    assert (g6["dx"], g6["dt"], g6["X_shown"], g6["T"], frame6["seed"]) == \
        (DX, DX / 2, X, T, SEED), "frame-6 run parameters differ"
    sim = simulate_gaussian(X, T, DX, WIDTHS, SEED, A0, A, workers=16)
    ms = {(r["time_M"], r["space_M"]) for r in sim["embedding"].values()}
    assert len(ms) == 1, f"embedding sizes differ across widths: {ms}"
    t, x = sim["t"], sim["x"]
    U = {s: sim["fields"][s][0] for s in WIDTHS}
    digests = {str(s): hashlib.sha256(np.ascontiguousarray(U[s]).tobytes()).hexdigest()
               for s in WIDTHS}
    known = frame6["sha256_of_u_float64"]
    same = {k: digests[k] == v for k, v in known.items()}
    if not all(same.values()):
        raise SystemExit(f"STOP: a frame-6 field changed: {same}")
    os.makedirs("out", exist_ok=True)
    for s in WIDTHS:
        np.save(f"out/u1d_gaussian_eps_series_u_eps{s}.npy", U[s].astype(np.float32))

    consecutive = []
    for s1, s2 in zip(WIDTHS, WIDTHS[1:]):
        consecutive.append({**rel(U[s1], U[s2], t), "widths": [s1, s2]})
    against = [{**rel(U[s], U[WIDTHS[-1]], t), "widths": [s, WIDTHS[-1]]}
               for s in WIDTHS[:-1]]

    # frame 6's colour scale: the range of its two drawn widths (m2_figure_1d.py)
    drawn = frame6["drawn_sigmas"]
    allg = [signed_log(U[s]) for s in drawn]
    vlim = (min(g.min() for g in allg), max(g.max() for g in allg))
    vlim = (min(vlim[0], -1.0), vlim[1])
    outside = {str(s): float(np.mean((signed_log(U[s]) < vlim[0])
                                     | (signed_log(U[s]) > vlim[1]))) for s in WIDTHS}
    ticks, labels = u_ticks(vlim)
    cmap = plt.get_cmap("RdBu_r")
    style()

    # the series: 2 x 3, the colour bar in the sixth place; height half the width
    # shown on a slide: the deck's fonts at the deck's sizes (scripts/deck_fonts.py)
    TL, TK = deck_sizes("u1d_gaussian_eps_series", 11)
    with matplotlib.rc_context(deck_rc("u1d_gaussian_eps_series", 11)):
        fig = plt.figure(figsize=(11 * CM, 5.5 * CM))
        axs = []
        left, right, bottom, top = 0.085, 0.985, 0.135, 0.915   # bottom: room for x at the deck's size
        gw, gh = 0.035, 0.20
        w = (right - left - 2 * gw) / 3
        h = (top - bottom - gh) / 2
        for k, s in enumerate(WIDTHS):
            r, c = divmod(k, 3)
            ax = fig.add_axes([left + c * (w + gw), bottom + (1 - r) * (h + gh), w, h])
            im = draw_u(ax, t, x, U[s], vlim, cmap)
            ax.set_title(f"$\\varepsilon = {s:g}$", fontsize=TL, pad=3)
            ax.set_xticks([-5, 0, 5])         # +-10 labels of neighbours would touch
            ax.set_yticks([0, 5])
            ax.tick_params(labelsize=TK, length=2, pad=1.5)
            math_ticks(ax)
            if c == 0:
                ax.set_ylabel("$t$", fontsize=TL, labelpad=1)
            else:
                ax.set_yticklabels([])
            if r == 1 or c == 2:
                ax.set_xlabel("$x$", fontsize=TL, labelpad=0)
            axs.append(ax)
        cax = fig.add_axes([left + 2 * (w + gw) + 0.06 * w, bottom + 0.42 * h, 0.88 * w, 0.09 * h])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=u_ticks(vlim, True)[0])
        cb.ax.set_xticklabels(u_ticks(vlim, True)[1], fontsize=TK)
        cb.ax.tick_params(length=2, pad=1)
        cb.set_label("$u_\\varepsilon(t,x)$", fontsize=TL, labelpad=1)
        fig.savefig("figures/u1d_gaussian_eps_series.png", dpi=300)
        plt.close(fig)

    # each width alone: the same pixel size and the same axes position in every file
    singles = []
    for s in WIDTHS:
        fig = plt.figure(figsize=(11 * CM, 6.2 * CM))
        ax = fig.add_axes([0.10, 0.17, 0.70, 0.72])
        cax = fig.add_axes([0.83, 0.17, 0.025, 0.72])
        im = draw_u(ax, t, x, U[s], vlim, cmap)
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_xlabel("$x$")
        ax.set_ylabel("$t$")
        ax.set_title(f"$u_\\varepsilon$, $\\varepsilon = {s:g}$", fontsize=10)
        cb = fig.colorbar(im, cax=cax, ticks=ticks)
        cb.ax.set_yticklabels(labels)
        cb.set_label("$u_\\varepsilon(t,x)$")
        name = f"figures/u1d_gaussian_eps_{tag(s)}.png"
        fig.savefig(name, dpi=300)
        plt.close(fig)
        singles.append(name)

    emb = sim["embedding"]
    manifest = {
        "what": "one sample of the Gaussian-smoothed equation u_tt = u_xx + u W_eps, u(0)=1, "
                "u_t(0)=0, d = 1, at five widths eps of one coupled draw; the run of the "
                "frame-6 picture (figures/u1d_gaussian.manifest.json) with two widths added",
        "eps_is": "the standard deviation of the Gaussian mollifier in t and in x (the "
                  "'sigma' of figures/u1d_gaussian.manifest.json); not the book's "
                  "regularisation in time",
        "alpha_0": A0, "alpha": A, "seed": SEED, "widths": WIDTHS,
        "same_randomness_across_widths": "one Fourier white noise weighted by the square "
                                         "roots of the embedding spectra at each width",
        "frame6_fields_reproduced": {"hashes_compared": same,
                                     "sha256_of_u_float64": digests},
        "grid": {"dx": DX, "dt": sim["dt"], "X_shown": X, "T": T,
                 "box_halfwidth": sim["box_halfwidth"], "nx_box": sim["nx_box"],
                 "nt": sim["nt"], "boundary": "periodic", "box_check": sim["box_check"],
                 "scheme": "leapfrog, 2nd order"},
        "differences": {
            "convention": "relative L2 difference with the NARROWER width as reference, over "
                          "|x| <= 10: at t = 5 (l2_rel_diff_at_T, the convention of "
                          "figures/u1d_gaussian.manifest.json), over the whole space-time "
                          "window, and the largest over the saved times of the per-time value",
            "consecutive": consecutive,
            "against_0.025": against,
            "scope": "one seed, one grid, Gaussian regularisation; successive differences of "
                     "one sample, not a limit and not a rate",
        },
        # the four successive differences again, in plain keys (percent, narrower width as
        # reference), for whoever writes the frame from this file
        "successive_percent_at_t5": {f"{c['widths'][0]:g} vs {c['widths'][1]:g}":
                                     round(100 * c["l2_rel_diff_at_T"], 2) for c in consecutive},
        "successive_percent_spacetime": {f"{c['widths'][0]:g} vs {c['widths'][1]:g}":
                                         round(100 * c["l2_rel_diff_spacetime"], 2)
                                         for c in consecutive},
        "successive_percent_max_over_t": {f"{c['widths'][0]:g} vs {c['widths'][1]:g}":
                                          round(100 * c["max_over_t_of_l2_rel_diff"], 2)
                                          for c in consecutive},
        "against_0.025_percent_at_t5": {f"{c['widths'][0]:g} vs 0.025":
                                        round(100 * c["l2_rel_diff_at_T"], 2) for c in against},
        "embedding_report": {str(k): v for k, v in emb.items()},
        "two_width_cross_covariance_error": {
            "target": "in each coordinate the kernel smoothed by the Gaussian of variance "
                      "sigma_1^2 + sigma_2^2",
            "pairs": sim["cross"]},
        "sigma_x_over_dx": {str(s): s / DX for s in WIDTHS},
        "sigma_over_dt": {str(s): s / sim["dt"] for s in WIDTHS},
        "colour": {"scale": "frame 6's: asinh(u - 1), TwoSlopeNorm centred at u = 1, limits "
                            "from the two widths drawn in frame 6 (0.05 and 0.4)",
                   "limits_asinh": list(vlim),
                   "fraction_of_pixels_outside_the_scale": outside},
        "files": {"series": "figures/u1d_gaussian_eps_series.png", "single": singles},
        "u_at_T": {str(s): {"min": float(U[s][-1].min()), "max": float(U[s][-1].max())}
                   for s in WIDTHS},
        **provenance.finish(prov),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "host_cores_used": 16,
        "seconds": round(time.time() - t0),
    }
    with open("figures/u1d_gaussian_eps_series.manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(json.dumps({"same": same, "consecutive": consecutive, "against": against,
                      "outside": outside, "dirty": manifest["tree_dirty"]}, indent=1))


if __name__ == "__main__":
    main()
