"""Monte Carlo first and second moments at small times against the book's
order-two coefficients (d = 1, Riesz, alpha = alpha_0 = 1/2, amplitude 1).

What is compared.  For the regularised equation at width sigma (delta = sigma, eps = sigma^2),

    E u(t, x) - 1   = E X_2^sigma(t)                    + O(t^6),
    E u(t, x)^2 - 1 = E (X_1^sigma)^2(t) + 2 E X_2^sigma(t) + O(t^6),

with the order-two coefficients computed exactly at width sigma
(strwave/moments.py).  As sigma -> 0 they tend to the book's E:riesz-two
values (t^3/3 and 1.71386 t^3 here); the table gives both.  The O(t^6)
remainder (order four) is not computed; it is why the ratios may move away from
1 as t grows.

Estimator.  One draw gives two independent noise fields (real and imaginary
parts of one transform); each is used with its antithetic copy -W, which has
the same law.  Averaging u(W) and u(-W) removes every odd order exactly and so
most of the variance of E u.  The values are averaged over |x| <= X
(stationarity), then over draws; the standard error is the spread across
draws over sqrt(number of draws).  All draws are used; none is discarded.

    python3 scripts/m3_small_time_1d.py --sigma 0.05 --draws 400
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import scipy

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from strwave import moments as Mo  # noqa: E402
from strwave.noise import SmoothedRieszNoise1D, fourier_white  # noqa: E402
from strwave.wave import box_halfwidth, leapfrog_1d  # noqa: E402
from strwave import provenance  # noqa: E402


def git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--dx", type=float, default=None, help="default sigma / 5")
    ap.add_argument("--T", type=float, default=0.5)
    ap.add_argument("--X", type=float, default=20.0)
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--seed0", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    prov = provenance.start()
    a0 = a = 0.5
    sig = args.sigma
    dx = args.dx or sig / 5
    dt = dx / 2
    T, X = args.T, args.X
    nt = int(round(T / dt)) + 1
    H = box_halfwidth(X, T, dx, dt)
    half = int(np.ceil(H / dx))
    nx = 2 * half + 1
    x = dx * (np.arange(nx) - half)
    shown = np.abs(x) <= X + 1e-12
    times = np.round(np.arange(0.1, T + 1e-9, 0.05), 10)
    steps = np.round(times / dt).astype(int)
    nz = SmoothedRieszNoise1D(nt, dt, nx, dx, a0, a, sig, sig**2, workers=args.workers)  # book: delta = sigma, eps = sigma^2
    emb = nz.check_embedding(tol=1e-6)
    m1 = np.zeros((args.draws, len(times)))
    m2 = np.zeros((args.draws, len(times)))
    t0 = time.time()
    for d in range(args.draws):
        w1, w2 = nz.sample_pair(fourier_white(args.seed0 + d, nz.shape_emb))
        V = np.stack([w1, -w1, w2, -w2], axis=1)           # (nt, 4, nx)
        _, U = leapfrog_1d(np.ones((4, nx)), V, dt, dx, save_every=1)
        Us = U[steps][:, :, shown]                         # (ntimes, 4, nshown)
        m1[d] = Us.mean(axis=(1, 2)) - 1.0
        m2[d] = (Us**2).mean(axis=(1, 2)) - 1.0
        if d % 50 == 0:
            print(f"draw {d} at {time.time() - t0:.0f}s", flush=True)

    rows = []
    for k, t in enumerate(times):
        ex2s = Mo.ex2_smoothed(t, a0, a, sig, sig**2)
        ex1s = Mo.ex1sq_smoothed(t, a0, a, sig, sig**2)
        ex2b, ex1b = Mo.ex2_book(t, a0, a), Mo.ex1sq_book(t, a0, a)
        e1, s1 = m1[:, k].mean(), m1[:, k].std(ddof=1) / np.sqrt(args.draws)
        e2, s2 = m2[:, k].mean(), m2[:, k].std(ddof=1) / np.sqrt(args.draws)
        rows.append({
            "t": float(t),
            "mc_Eu_minus_1": float(e1), "mc_Eu_minus_1_se": float(s1),
            "order2_width_sigma_EX2": ex2s, "order2_book_EX2": ex2b,
            "ratio_mc_to_width_sigma_first": float(e1 / ex2s),
            "ratio_se_first": float(s1 / ex2s),
            "mc_Eu2_minus_1": float(e2), "mc_Eu2_minus_1_se": float(s2),
            "order2_width_sigma_M2": ex1s + 2 * ex2s, "order2_book_M2": ex1b + 2 * ex2b,
            "ratio_mc_to_width_sigma_second": float(e2 / (ex1s + 2 * ex2s)),
            "ratio_se_second": float(s2 / (ex1s + 2 * ex2s)),
        })
    out = {
        "what": "MC moments of the regularised equation vs order-two coefficients (book E:riesz-two)",
        "alpha_0": a0, "alpha": a, "c_alpha": 1.0, "sigma": sig, "dx": dx, "dt": dt,
        "regularisation": "book: time Laplace cutoff delta = sigma, space p_eps with eps = sigma^2",
        "X_averaged": X, "box_halfwidth": half * dx, "draws": args.draws,
        "fields_per_draw": "2 independent (Re, Im) x antithetic pair",
        "seeds": f"{args.seed0}..{args.seed0 + args.draws - 1}",
        "embedding": emb, "rows": rows,
        **provenance.finish(prov),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "seconds": round(time.time() - t0),
    }
    os.makedirs(os.path.join(REPO, "results"), exist_ok=True)
    name = f"m3_small_time_1d_sigma{sig}{args.tag}.json"
    with open(os.path.join(REPO, "results", name), "w") as fh:
        json.dump(out, fh, indent=1)
    np.savez(os.path.join(REPO, "out", name.replace(".json", ".npz")), m1=m1, m2=m2, times=times)
    for r in rows:
        print(f"t={r['t']:.2f}  E u-1: {r['mc_Eu_minus_1']:.5f}+-{r['mc_Eu_minus_1_se']:.5f} "
              f"vs {r['order2_width_sigma_EX2']:.5f} (book {r['order2_book_EX2']:.5f}) "
              f"ratio {r['ratio_mc_to_width_sigma_first']:.4f}+-{r['ratio_se_first']:.4f} | "
              f"E u^2-1: {r['mc_Eu2_minus_1']:.5f}+-{r['mc_Eu2_minus_1_se']:.5f} vs "
              f"{r['order2_width_sigma_M2']:.5f} (book {r['order2_book_M2']:.5f}) ratio "
              f"{r['ratio_mc_to_width_sigma_second']:.4f}+-{r['ratio_se_second']:.4f}")


if __name__ == "__main__":
    main()
