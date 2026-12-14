"""Movie of the profile u(t, .) for the M2 sample (no sound, at most 20 s).

Reads out/<name>_u_sigma<width>.npy written by m2_figure_1d.py (float32) and
checks its final-time maximum against the manifest, so the movie shows the
sample of the still picture.  The vertical axis is asinh(u - 1), labelled with values of u,
as in the still.

    python3 scripts/m2_movie_1d.py --name u1d_gaussian        # main width of the manifest

Also writes the last frame as figures/<name>_profile_still.png.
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
CM = 1 / 2.54


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="u1d_gaussian or u1d_book_cutoff")
    ap.add_argument("--sigma", type=float, default=None,
                    help="width label of the arrays (default: the manifest's main width)")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    os.chdir(REPO)
    man = json.load(open(f"figures/{args.name}.manifest.json"))
    if args.sigma is None:
        args.sigma = man["main_sigma"]
    U = np.load(f"out/{args.name}_u_sigma{args.sigma}.npy").astype(np.float64)
    g = man["grid"]
    X, T = g["X_shown"], g["T"]
    nt = U.shape[0]
    x = np.linspace(-X, X, U.shape[1])
    t = np.linspace(0, T, nt)
    assert abs(U[-1].max() - man["u_at_T"]["max"]) < 1e-3 * abs(man["u_at_T"]["max"])
    nframes = int(args.seconds * args.fps)
    idx = np.unique(np.linspace(0, nt - 1, nframes).round().astype(int))
    f = lambda u: np.arcsinh(u - 1.0)
    lo, hi = f(U.min()), f(U.max())
    tick_u = [v for v in [-100, -10, 0, 1, 10, 100, 1000, 10**4] if lo <= f(v) <= hi]
    tick_l = {-100: "$-100$", -10: "$-10$", 0: "$0$", 1: "$1$", 10: "$10$", 100: "$100$",
              1000: "$10^3$", 10**4: "$10^4$"}
    plt.rcParams.update({"font.size": 13, "figure.facecolor": "white"})
    gauss = man.get("time_regularisation") == "gaussian"
    if gauss:      # shown on a slide (its still): the deck's fonts at the deck's sizes
        plt.rcParams.update(deck_rc("u1d_gaussian_profile_still", 1280 / 160 * 2.54))
    fig, ax = plt.subplots(figsize=(1280 / 160, 720 / 160), dpi=160, constrained_layout=True)
    ax.axhline(0, color="0.6", lw=0.8)        # u = 1, the initial value
    ax.axhline(f(0.0), color="0.6", lw=0.8, ls=":")   # u = 0: the sign change
    (line,) = ax.plot(x, f(U[0]), color="#b2182b", lw=1.6)
    ax.set_xlim(-X, X)
    ax.set_ylim(lo - 0.3, hi + 0.3)
    ax.set_yticks([f(v) for v in tick_u])
    ax.set_yticklabels([tick_l[v] for v in tick_u])
    if gauss:      # x tick numbers as mathematics (the y ticks are already)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}$"))
    ax.set_xlabel("$x$")
    # Gaussian run: the field is u_eps, eps the mollifier's standard deviation
    ax.set_ylabel("$u_\\varepsilon(t,x)$, asinh$(u_\\varepsilon - 1)$ scale" if gauss
                  else "$u(t,x)$, asinh$(u - 1)$ scale")
    head = f"$\\varepsilon = {args.sigma:g}$,   " if gauss else ""
    title = ax.set_title(head + "$t = 0.00$")
    writer = FFMpegWriter(fps=args.fps, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-an"])
    out = f"figures/{args.name}_profile.mp4"
    with writer.saving(fig, out, dpi=160):     # 1280 x 720 frames
        for i in idx:
            line.set_ydata(f(U[i]))
            title.set_text(head + f"$t = {t[i]:.2f}$")
            writer.grab_frame()
    still = f"figures/{args.name}_profile_still.png"
    fig.savefig(still, dpi=160)                # the last frame, 1280 x 720
    plt.close(fig)
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", out], capture_output=True, text=True).stdout.strip()
    sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
    man["movie"] = {"file": out, "seconds": float(dur), "fps": args.fps, "audio": False,
                    "frames": int(len(idx)), "width_label": args.sigma, "sha256": sha,
                    "still": {"file": still, "frame": "the last (t = T)",
                              "sha256": hashlib.sha256(open(still, "rb").read()).hexdigest()},
                    "made_by": "scripts/m2_movie_1d.py",
                    "commit": subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"],
                                             capture_output=True, text=True).stdout.strip()}
    json.dump(man, open(f"figures/{args.name}.manifest.json", "w"), indent=1)
    print(man["movie"])


if __name__ == "__main__":
    main()
