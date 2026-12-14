"""Does the empirical covariance deviation shrink like 1/sqrt(N)?

The grid and estimator of M1 section (b): sigma = 0.1 (delta = 0.1, eps = 0.01),
dx = dt = 0.025, n_t = 201, n_x = 801; for each sample the covariance at a lag
is the average of W * W(shifted) over all pairs on the grid.  Seeds
10000, 10001, ... (the first 200 are M1's samples).  Reports, for nested
N = 200, 1000, 4000, the relative deviation, its standard error and the
deviation in standard errors, at every time and space lag of M1.

    python3 scripts/covariance_sample_size.py      # writes results/covariance_sample_size.json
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
from strwave.noise import SmoothedRieszNoise1D, fourier_white  # noqa: E402


def main(N=(200, 1000, 4000), workers=8):
    prov = provenance.start()
    t0 = time.time()
    dx = dt = 0.025
    nt, nx, sig = 201, 801, 0.1
    nz = SmoothedRieszNoise1D(nt, dt, nx, dx, 0.5, 0.5, sig, sig**2, workers=workers)
    lags_t = [0, 1, 2, 4, 8, 16, 40, 100]
    lags_x = [0, 1, 2, 4, 8, 16, 40, 100, 400]
    ns = max(N)
    est_t = np.zeros((ns, len(lags_t)))
    est_x = np.zeros((ns, len(lags_x)))
    for s in range(ns):
        W = nz.sample(fourier_white(10_000 + s, nz.shape_emb))
        for j, l in enumerate(lags_t):
            est_t[s, j] = (W[: nt - l] * W[l:]).mean()
        for j, l in enumerate(lags_x):
            est_x[s, j] = (W[:, : nx - l] * W[:, l:]).mean()
    c0x = nz.target_cov_x(np.array([0]))[0]
    c0t = nz.target_cov_t(np.array([0]))[0]
    targets = {"time": nz.target_cov_t(np.array(lags_t)) * c0x,
               "space": nz.target_cov_x(np.array(lags_x)) * c0t}
    ests = {"time": est_t, "space": est_x}
    lags = {"time": np.array(lags_t) * dt, "space": np.array(lags_x) * dx}
    out = {}
    for kind in ("time", "space"):
        rows = []
        for j, lag in enumerate(lags[kind]):
            g = float(targets[kind][j])
            row = {"lag": float(lag), "target": g}
            for n in N:
                e = ests[kind][:n, j]
                m, se = e.mean(), e.std(ddof=1) / np.sqrt(n)
                row[f"N{n}"] = {"rel_dev": float((m - g) / g), "rel_se": float(se / g),
                                "dev_in_se": float((m - g) / se)}
            rows.append(row)
        out[kind + "_lags"] = rows
    out["corr_between_space_lag_estimates_N4000"] = np.corrcoef(est_x.T).round(3).tolist()
    out["setup"] = {"sigma": sig, "delta": sig, "eps": sig**2, "dx": dx, "dt": dt, "nt": nt,
                    "nx": nx, "N": list(N), "seeds": f"10000..{10000 + ns - 1}, nested"}
    out.update(provenance.finish(prov))
    out["versions"] = {"python": platform.python_version(), "numpy": np.__version__,
                       "scipy": scipy.__version__}
    out["seconds"] = round(time.time() - t0)
    with open(os.path.join(REPO, "results", "covariance_sample_size.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for kind in ("time", "space"):
        print(kind)
        for r in out[kind + "_lags"]:
            print(f"  lag {r['lag']:7.3f}", "  ".join(
                f"N={n}: {r[f'N{n}']['rel_dev']:+.4f} ({r[f'N{n}']['dev_in_se']:+.2f} se)" for n in N))


if __name__ == "__main__":
    main()
