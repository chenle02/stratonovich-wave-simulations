"""Movie of the profiles at the five widths of a 1-d series, one line per width (no sound).

Two series, each one coupled draw (the same randomness at every width):

  gaussian  the Gaussian eps series: widths eps = 0.4 ... 0.025 (m2_eps_series_1d.py)
  book      the book's regularisation, five time cutoffs delta = 0.1 ... 0.00625 at one fixed
            spatial width (m2_book_series_1d.py)

Reads the series' arrays out/<series>_u_<eps|delta><width>.npy (float32) and, before drawing,
recomputes from them the four successive relative L2 differences at t = T recorded in the
series' manifest (and, for the Gaussian series, the final-time minimum and maximum of every
width), so the movie shows the run of the still picture figures/<series>.png. The vertical axis
is asinh(u - 1), labelled with values of u, as in the single-width movie (m2_movie_1d.py).

    python3 scripts/m2_eps_series_movie_1d.py --series gaussian
    python3 scripts/m2_eps_series_movie_1d.py --series book

Writes figures/<series>_profile.mp4, its last frame figures/<series>_profile_still.png and the
record figures/<series>_profile.manifest.json. The series' own manifest is not changed.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deck_fonts import deck_rc  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SERIES = {
    "gaussian": {"name": "u1d_gaussian_eps_series", "widths_key": "widths", "file": "eps",
                 "sym": "\\varepsilon", "noun": "widths",
                 "ylabel": "$u_\\varepsilon(t,x)$, asinh$(u_\\varepsilon - 1)$ scale"},
    "book": {"name": "u1d_book_eps_series", "widths_key": "deltas", "file": "delta",
             "sym": "\\delta", "noun": "time cutoffs",
             "ylabel": "$u^{\\varepsilon,\\delta}(t,x)$, asinh$(u^{\\varepsilon,\\delta} - 1)$ scale"},
}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True, choices=sorted(SERIES))
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    os.chdir(REPO)
    S = SERIES[args.series]
    NAME = S["name"]
    man_path = f"figures/{NAME}.manifest.json"
    man = json.load(open(man_path))
    widths = sorted(man[S["widths_key"]], reverse=True)   # widest first: drawn underneath
    U = {e: np.load(f"out/{NAME}_u_{S['file']}{e}.npy") for e in widths}   # float32
    # the run's recorded successive differences at t = T (percent, narrower width as reference)
    checked = {}
    for w1, w2 in zip(widths, widths[1:]):
        a, b = U[w1][-1].astype(np.float64), U[w2][-1].astype(np.float64)
        pct = 100 * np.linalg.norm(a - b) / np.linalg.norm(b)
        rec = man["successive_percent_at_t5"][f"{w1:g} vs {w2:g}"]
        assert abs(pct - rec) <= 0.01, (w1, w2, pct, rec)    # recorded to two decimals
        checked[f"{w1:g} vs {w2:g}"] = {"recomputed": round(float(pct), 4), "recorded": rec}
    if "u_at_T" in man:
        for e in widths:
            rec = man["u_at_T"][f"{e:g}"]
            for key, val in (("max", U[e][-1].max()), ("min", U[e][-1].min())):
                assert abs(val - rec[key]) <= 1e-3 * abs(rec[key]), (e, key, val, rec[key])
    g = man["grid"]
    X, T = g["X_shown"], g["T"]
    nt, nx = U[widths[0]].shape
    assert all(U[e].shape == (nt, nx) for e in widths)
    x = np.linspace(-X, X, nx)
    t = np.linspace(0, T, nt)
    nframes = int(args.seconds * args.fps)
    idx = np.unique(np.linspace(0, nt - 1, nframes).round().astype(int))

    f = lambda u: np.arcsinh(u - 1.0)
    lo = min(f(float(U[e].min())) for e in widths)
    hi = max(f(float(U[e].max())) for e in widths)
    tick_u = [v for v in [-100, -10, 0, 1, 10, 100, 1000, 10**4] if lo <= f(v) <= hi]
    tick_l = {-100: "$-100$", -10: "$-10$", 0: "$0$", 1: "$1$", 10: "$10$", 100: "$100$",
              1000: "$10^3$", 10**4: "$10^4$"}
    # a ramp that changes hue as well as lightness, light for the widest width to dark for the
    # narrowest, so that neighbouring widths stay apart where their lines lie close
    cmap = plt.get_cmap("plasma")
    shades = np.linspace(0.85, 0.05, len(widths))
    colours = {e: cmap(s) for e, s in zip(widths, shades)}

    plt.rcParams.update({"font.size": 13, "figure.facecolor": "white"})
    # lettering as in the single-width movie, so the two movies look alike
    plt.rcParams.update(deck_rc("u1d_gaussian_profile_still", 1280 / 160 * 2.54))
    fig, ax = plt.subplots(figsize=(1280 / 160, 720 / 160), dpi=160, constrained_layout=True)
    ax.axhline(0, color="0.6", lw=0.8)                 # u = 1, the initial value
    ax.axhline(f(0.0), color="0.6", lw=0.8, ls=":")    # u = 0: the sign change
    lines = {}
    for e in widths:
        (lines[e],) = ax.plot(x, f(U[e][0].astype(np.float64)), color=colours[e], lw=1.3,
                              label=f"${S['sym']} = {e:g}$")
    ax.set_xlim(-X, X)
    ax.set_ylim(lo - 0.3, hi + 0.3)
    ax.set_yticks([f(v) for v in tick_u])
    ax.set_yticklabels([tick_l[v] for v in tick_u])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}$"))
    ax.set_xlabel("$x$")
    ax.set_ylabel(S["ylabel"])
    # one row below the axes, where it covers no line at any time
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=len(widths), frameon=False,
              handlelength=1.6, columnspacing=1.4)
    head = f"one sample, five {S['noun']} ${S['sym']}$"
    if args.series == "book":
        head += f" ($\\varepsilon = {man['eps']:.4g}$ fixed)"
    head += ",   "
    title = ax.set_title(head + "$t = 0.00$")

    out = f"figures/{NAME}_profile.mp4"
    writer = FFMpegWriter(fps=args.fps, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-an"])
    with writer.saving(fig, out, dpi=160):     # 1280 x 720 frames
        for i in idx:
            for e in widths:
                lines[e].set_ydata(f(U[e][i].astype(np.float64)))
            title.set_text(head + f"$t = {t[i]:.2f}$")
            writer.grab_frame()
    still = f"figures/{NAME}_profile_still.png"
    fig.savefig(still, dpi=160)                # the last frame, 1280 x 720
    plt.close(fig)

    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", out], capture_output=True, text=True).stdout.strip()
    git = lambda *a: subprocess.run(["git", "-C", REPO, *a], capture_output=True,
                                    text=True).stdout.strip()
    rec = {
        "what": f"movie of the profiles for |x| <= X at the five {S['noun']} of the series "
                f"{NAME}, one line per width, all from one coupled draw",
        "run": {"manifest": man_path, "sha256": sha(man_path), "commit": man["commit"]},
        "checked_against_run": {
            "successive_percent_at_t5": checked,
            "rule": "recomputed from the float32 arrays, within 0.01 percentage points of the "
                    "recorded value" + ("; and the final-time min and max of every width within "
                                        "1e-3 relative of the manifest's u_at_T"
                                        if "u_at_T" in man else "")},
        "box_check_scope": g["box_check"]["scope"] if isinstance(g.get("box_check"), dict)
                           else g.get("box_check"),
        "widths": widths,
        "scale": "asinh(u - 1), common to all widths, limits from all five arrays",
        "colours": "matplotlib 'plasma' at " + ", ".join(f"{s:.2f}" for s in shades)
                   + " (widest to narrowest)",
        "movie": {"file": out, "seconds": float(dur), "fps": args.fps, "audio": False,
                  "frames": int(len(idx)), "sha256": sha(out)},
        "still": {"file": still, "frame": "the last (t = T)", "sha256": sha(still)},
        "made_by": "scripts/m2_eps_series_movie_1d.py",
        "commit": git("rev-parse", "HEAD"),
        # as in the run records: local changes under strwave/ or scripts/ at the time of the movie
        "tree_dirty": bool(git("status", "--porcelain", "--", "strwave", "scripts")),
    }
    json.dump(rec, open(f"figures/{NAME}_profile.manifest.json", "w"), indent=1)
    print(json.dumps(rec["movie"]))


if __name__ == "__main__":
    main()
