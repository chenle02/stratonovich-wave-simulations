"""Is the sensitivity to the time cutoff a property of the grid?  (Matched checks.)

The book's regularisation, the plotted seed (0) and the plotted cutoffs
delta = 0.0125 and 0.00625 with eps = 0.05^2, alpha = alpha_0 = 1/2, X = 10,
T = 5.  The two widths are one coupled draw on the FINE grid
(dx = 0.005, dt = 0.00025, box half-width X + T + 2); every coarser grid takes
the restriction of that same noise:

    fine           dx = 0.005, dt = 0.00025
    dt doubled     dx = 0.005, dt = 0.0005     (W[::2, :])
    dx doubled     dx = 0.01,  dt = 0.00025    (W[:, ::2])
    both doubled   dx = 0.01,  dt = 0.0005     (W[::2, ::2]; the plotted grid)

For each grid: the relative L2 change of u(t, .) on |x| <= 10 between the two
cutoffs (reference: delta = 0.00625, and also delta = 0.0125), at T and the
last time it is below 10%; and for each cutoff the change of u(T) between
grids.  The noise realisation is not the one of the plotted figure (the
embedding sizes differ with the grid), only the same seed and parameters.

    python3 scripts/cutoff_grid_check_1d.py     # results/cutoff_grid_check_1d.json
"""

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


def main(seed=0, X=10.0, T=5.0, dxf=0.005, dtf=0.00025, deltas=(0.0125, 0.00625),
         eps=0.05**2, workers=16, save_dt=0.005):
    prov = provenance.start()
    t0 = time.time()
    half = 2 * int(np.ceil((X + T + 2.0) / (2 * dxf)))      # even, so x[::2] nests
    nx = 2 * half + 1
    x = dxf * (np.arange(nx) - half)
    nt = int(round(T / dtf)) + 1
    assert (nt - 1) % 2 == 0
    grids = {"fine": (1, 1), "dt doubled": (2, 1), "dx doubled": (1, 2), "both doubled": (2, 2)}
    prof = {g: {} for g in grids}       # prof[grid][delta] = (times, u on |x| <= X)
    reps = {}
    for delta, _, W, rep in coupled_family_1d(seed, nt, dtf, nx, dxf, 0.5, 0.5,
                                              [(d, eps) for d in deltas], workers=workers,
                                              blocked=True):
        reps[str(delta)] = rep
        for g, (st, sx) in grids.items():
            Wg = np.ascontiguousarray(W[::st, ::sx])
            dt, dx = dtf * st, dxf * sx
            xg = x[::sx]
            every = int(round(save_dt / dt))
            ts, U = leapfrog_1d(np.ones(Wg.shape[1]), Wg, dt, dx, save_every=every)
            prof[g][delta] = (np.asarray(ts), U[:, np.abs(xg) <= X + 1e-12])
            del Wg, U
        del W
    d1, d2 = deltas
    out_rows = {}
    for g in grids:
        ts, A = prof[g][d1]
        _, B = prof[g][d2]
        rows = {}
        for ref, R in (("finer cutoff", B), ("coarser cutoff", A)):
            d = np.linalg.norm(A - B, axis=1) / np.linalg.norm(R, axis=1)
            fail = np.where(d >= 0.10)[0]
            rows[ref] = {"rel_l2_at_T": float(d[-1]),
                         "last_t_below_10pc_before_first_crossing":
                             float(ts[fail[0] - 1]) if fail.size else None,
                         "below_10pc_again_after_first_crossing":
                             bool((d[fail[0]:] < 0.10).any()) if fail.size else None}
        out_rows[g] = rows
    grid_diff = {}
    for delta in deltas:
        ref = prof["fine"][delta][1][-1]
        grid_diff[str(delta)] = {}
        for g in grids:
            if g == "fine":
                continue
            v = prof[g][delta][1][-1]
            # coarse-in-x profiles live on every other point of the fine one
            r = ref[::2] if grids[g][1] == 2 else ref
            grid_diff[str(delta)][g] = float(np.linalg.norm(v - r) / np.linalg.norm(r))
    out = {"what": "cutoff sensitivity on four grids, one noise realisation restricted from the "
                   "finest grid",
           "seed": seed, "deltas": list(deltas), "eps": eps, "alpha_0": 0.5, "alpha": 0.5,
           "X": X, "T": T, "fine_grid": {"dx": dxf, "dt": dtf, "nx_box": nx, "nt": nt,
                                         "box_halfwidth": float(x[-1])},
           "note": "same seed and parameters as figures/u1d_book_cutoff*, not the same noise "
                   "realisation (the embedding sizes depend on the grid)",
           "cutoff_change": out_rows, "grid_change_of_u_T": grid_diff,
           "components": reps, **provenance.finish(prov),
           "versions": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__},
           "seconds": round(time.time() - t0)}
    with open(os.path.join(REPO, "results", "cutoff_grid_check_1d.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({"cutoff_change": out_rows, "grid_change_of_u_T": grid_diff}, indent=1))


if __name__ == "__main__":
    main()
