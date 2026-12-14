"""How fast does one sample converge as the book's TIME cutoff delta shrinks?

Fixed spatial width eps = 0.05^2, dx = 0.01; temporal cutoffs delta in a
halving sequence, drawn as one coupled family (targeting the book's joint law), with a
common small time step dt = 0.0005 (delta / dt >= 12.5).  Because dt << dx/2
the numerical domain of dependence is wide, so the shown region is not
bit-for-bit free of the boundary; we use a box of half-width X + T + 1 and
report the change of u when the box grows by 2 on each side (same noise).

    python3 scripts/delta_convergence_1d.py --seeds 0 1 2
"""

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import scipy

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from strwave import provenance  # noqa: E402
from strwave.noise import coupled_family_1d  # noqa: E402
from strwave.wave import leapfrog_1d  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--X", type=float, default=4.0)
    ap.add_argument("--dx", type=float, default=0.01)
    ap.add_argument("--dt", type=float, default=0.0005)
    ap.add_argument("--sigma_x", type=float, default=0.05)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.1, 0.05, 0.025, 0.0125, 0.00625])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--blocked", action="store_true",
                    help="memory-blocked sampling (same law; different rounding)")
    ap.add_argument("--out", default="delta_convergence_1d.json", help="file name under results/")
    args = ap.parse_args()
    prov = provenance.start()
    a0 = a = 0.5
    T, X, dx, dt = args.T, args.X, args.dx, args.dt
    nt = int(round(T / dt)) + 1
    extra = int(round(2.0 / dx))
    half = int(np.ceil((X + T + 1.0) / dx)) + extra
    nx = 2 * half + 1
    x = dx * (np.arange(nx) - half)
    shown = np.abs(x) <= X + 1e-12
    eps = args.sigma_x**2
    widths = [(d, eps) for d in sorted(args.deltas, reverse=True)]
    t0 = time.time()
    runs = []
    for seed in args.seeds:
        sols, box = {}, None
        for k, (delta, _, W, rep) in enumerate(coupled_family_1d(seed, nt, dt, nx, dx, a0, a,
                                                                widths, workers=args.workers,
                                                                blocked=args.blocked)):
            _, U = leapfrog_1d(np.ones(nx), W, dt, dx, save_every=nt - 1)
            sols[delta] = U[-1][shown]
            if k == len(widths) - 1:       # box check on the roughest field
                _, Us = leapfrog_1d(np.ones(nx - 2 * extra), W[:, extra:-extra], dt, dx,
                                    save_every=nt - 1)
                small = Us[-1][np.abs(x[extra:-extra]) <= X + 1e-12]
                box = float(np.abs(small - sols[delta]).max() / np.abs(sols[delta]).max())
            del W
        ds = [w[0] for w in widths]
        rows = [{"deltas": [p, q],
                 "l2_rel_diff_at_T": float(np.linalg.norm(sols[p] - sols[q]) / np.linalg.norm(sols[q])),
                 "l2_rel_diff_at_T_coarser_ref": float(np.linalg.norm(sols[p] - sols[q])
                                                       / np.linalg.norm(sols[p])),
                 "l2_abs_diff_at_T": float(np.linalg.norm(sols[p] - sols[q]) * np.sqrt(dx)),
                 "max_rel_diff_at_T": float(np.abs(sols[p] - sols[q]).max() / np.abs(sols[q]).max())}
                for p, q in zip(ds, ds[1:])]
        runs.append({"seed": seed, "rows": rows, "box_change_rel": box,
                     "u_T_range": {str(d): [float(v.min()), float(v.max())] for d, v in sols.items()}})
        print(seed, [round(r["l2_rel_diff_at_T"], 3) for r in rows], "box", box, flush=True)
    # exponent p in |u_delta - u_(delta/2)| ~ delta^p, from consecutive halvings
    absd = np.array([[r["l2_abs_diff_at_T"] for r in run["rows"]] for run in runs])
    slopes = np.log2(absd[:, :-1] / absd[:, 1:])
    fit = {"per_halving_exponent_mean_over_seeds": slopes.mean(0).tolist(),
           "per_halving_exponent_se": (slopes.std(0, ddof=1) / np.sqrt(len(runs))).tolist()
           if len(runs) > 1 else None,
           "exponent_of_geometric_mean_differences": np.log2(
               np.exp(np.log(absd).mean(0))[:-1] / np.exp(np.log(absd).mean(0))[1:]).tolist(),
           "reading_to_test": "delta^((1 - alpha_0)/2) = delta^(1/4), i.e. exponent 0.25 "
                              "(factor 0.84 per halving)"}
    out = {"what": "pathwise change of u(T) as the book's time cutoff delta halves, eps fixed",
           "exponent_fit": fit, "blocked_sampling": args.blocked,
           "alpha_0": a0, "alpha": a, "eps": eps, "dx": dx, "dt": dt, "T": T, "X": X,
           "box_halfwidth": float(x[-1]), "deltas": [w[0] for w in widths], "runs": runs,
           **provenance.finish(prov),
           "versions": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__},
           "seconds": round(time.time() - t0)}
    with open(os.path.join(REPO, "results", args.out), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
