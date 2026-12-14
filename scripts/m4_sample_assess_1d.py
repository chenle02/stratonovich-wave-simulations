"""Assessment (not a result for a slide): can a SAMPLE of the Skorohod solution be
computed next to the Stratonovich sample driven by the same noise?

Route: Wick ordering is an average over an independent copy,
:P:(W) = E'[P(W + i W')] (the multivariate form of H_n(x) = E[(x + i Y)^n]), so for
the regularised equation u_Sk(W) = E'[u(W + i W')], u the pathwise solution.  For one
draw W we estimate this by an inner Monte Carlo over M copies W' and compare its
standard error with the difference u_Str(W) - u_Sk(W) it is meant to show.

    python3 scripts/m4_sample_assess_1d.py    # results/m4_sample_assess_1d.json

Same model and grid as the comparison (results/m4_skorohod_1d_plan.json), window
|x| <= 10, T = 2.  W is the real part of seed 6_000_000; the copies W' are the real and
imaginary parts of seeds 6_000_001, 6_000_002, ...
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from strwave import moments as Mo  # noqa: E402
from strwave import provenance  # noqa: E402
from strwave.noise import SmoothedRieszNoise1D, fourier_white  # noqa: E402
from strwave.wave import box_halfwidth, leapfrog_1d  # noqa: E402

SIG, DX, X, T, M = 0.05, 0.01, 10.0, 2.0, 1024
TIMES = [0.5, 1.0, 1.5, 2.0]


def main():
    prov = provenance.start()
    t0 = time.time()
    dt = DX / 2
    nt = int(round(T / dt)) + 1
    half = int(np.ceil(box_halfwidth(X, T, DX, dt) / DX))
    nx = 2 * half + 1
    x = DX * (np.arange(nx) - half)
    shown = np.abs(x) <= X + 1e-12
    nz = SmoothedRieszNoise1D(nt, dt, nx, DX, 0.5, 0.5, SIG**2, SIG**2, workers=16,
                              time_reg="heat")
    emb = nz.check_embedding(1e-6)
    every = int(round(0.1 / dt))
    W, _ = nz.sample_pair(fourier_white(6_000_000, nz.shape_emb))
    ts, Us = leapfrog_1d(np.ones(nx), W, dt, DX, save_every=every)
    Us = Us[:, shown]
    S1 = np.zeros((len(ts), shown.sum()), complex)
    S2 = np.zeros((len(ts), shown.sum()))
    checkpoints, out = {64, 256, 1024}, {}
    m, seed = 0, 6_000_001
    while m < M:
        P1, P2 = nz.sample_pair(fourier_white(seed, nz.shape_emb))
        seed += 1
        V = np.stack([W + 1j * P1, W + 1j * P2], axis=1)
        _, U = leapfrog_1d(np.ones((2, nx), dtype=complex), V, dt, DX, save_every=every)
        U = U[..., shown]
        S1 += U.sum(axis=1)
        S2 += (np.abs(U)**2).sum(axis=1)
        m += 2
        if m in checkpoints:
            mean = S1 / m
            var = S2 / m - np.abs(mean)**2
            se = np.sqrt(np.maximum(var, 0) / m)          # pointwise inner s.e. of |mean|
            rows = []
            for s in TIMES:
                k = int(np.argmin(np.abs(ts - s)))
                diff = Us[k] - mean[k].real
                rows.append({
                    "t": s,
                    "L2_inner_se_over_L2_diff": float(np.linalg.norm(se[k]) / np.linalg.norm(diff)),
                    "median_pointwise_inner_se_over_abs_diff": float(np.median(se[k] / np.abs(diff))),
                    "rms_diff": float(np.sqrt(np.mean(diff**2))),
                    "mean_diff": float(diff.mean()),
                    "rms_inner_se": float(np.sqrt(np.mean(se[k]**2))),
                    "rms_imag_part_of_inner_mean": float(np.sqrt(np.mean(mean[k].imag**2))),
                    "E_X2_at_width": Mo.ex2_smoothed(s, 0.5, 0.5, SIG**2, SIG**2, time_reg="heat"),
                })
            out[str(m)] = rows
            print(m, [(r["t"], round(r["L2_inner_se_over_L2_diff"], 3)) for r in rows], flush=True)
    rec = provenance.finish({
        "what": "assessment of the inner Monte Carlo for one Skorohod sample; not a result",
        "model": "as results/m4_skorohod_1d_plan.json (Gaussian smoothing 0.05, alpha = alpha_0 = 1/2)",
        "grid": {"dx": DX, "dt": dt, "X": X, "T": T}, "embedding": emb,
        "seeds": {"W": "real part of 6_000_000", "copies": f"6_000_001..{seed - 1}, both parts"},
        "inner_draws": out,
        "reading": "u_Sk(W) estimated by the mean of u(W + i W') over M copies; its pointwise "
                   "standard error from the spread over copies (the imaginary part of the mean is "
                   "a further check: it is zero in expectation); the difference shown is "
                   "u_Str(W) - u_Sk(W) on the window. Second order predicts a mean difference "
                   "E X_2(t).",
        **prov, "seconds": round(time.time() - t0, 1)})
    json.dump(rec, open(os.path.join(provenance.REPO, "results", "m4_sample_assess_1d.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
