"""Second moments of the ordinary (Stratonovich) and Wick (Skorohod) products, d = 1.

    python3 scripts/m4_skorohod_1d.py plan        # results/m4_skorohod_1d_plan.json
    python3 scripts/m4_skorohod_1d.py batch A     # results/m4_skorohod_1d_batch_A.json
    python3 scripts/m4_skorohod_1d.py batch B
    python3 scripts/m4_skorohod_1d.py gridcheck   # results/m4_skorohod_1d_gridcheck.json

Method (strwave/wick.py): one seed group is one draw (W1, W2) of two independent
copies of the regularised noise.  Ordinary moments come from the pathwise solution
driven by W1, -W1, W2, -W2; the Wick (Skorohod) second moment from |u|^2 of the
pathwise solution in complex arithmetic driven by eta, -eta, i eta, -i eta,
eta = (W1 + i W2)/sqrt 2, since E |u(eta)|^2 = E u_Sk^2 at fixed positive width.
The complex field is a device for the second moment, not a sample of the Skorohod
solution; everything refers to the regularised equation.

Every choice is in PLAN, written to the plan file and committed BEFORE the
reported runs.  A failed embedding check stops the run.
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from strwave import moments as Mo  # noqa: E402
from strwave import provenance  # noqa: E402
from strwave.noise import SmoothedRieszNoise1D, fourier_white  # noqa: E402
from strwave.wave import box_halfwidth  # noqa: E402
from strwave.wick import group_observations  # noqa: E402

REPO = provenance.REPO
OUT = os.path.join(REPO, "out", "m4")
RES = os.path.join(REPO, "results")

PLAN = {
    "model": {
        "equation": "u_tt = u_xx + u W_sigma in d = 1, u(0, x) = 1, u_t(0, x) = 0",
        "products": "ordinary (Stratonovich, pathwise) and Wick (Skorohod) products of the "
                    "same regularised noise",
        "alpha_0": 0.5, "alpha": 0.5,
        "regularisation": "Gaussian (the deck's picture, figures/u1d_gaussian.png): W "
                          "convolved with Gaussian mollifiers of standard deviation sigma "
                          "in t and in x; covariance (p_(2 sigma^2) * |.|^(-1/2))(s - t) "
                          "(p_(2 sigma^2) * |.|^(-1/2))(x - y). Not the book's regularisation "
                          "in time.",
        "sigma": 0.05,
    },
    "grid": {"dx": 0.01, "dt": 0.005, "X": 10.0, "T": 3.0,
             "box": "rigorous: dt = dx/2, half-width >= X + 2T + 2dx (no wrap reaches the window)",
             "window": "|x| <= X; observations are averages over the window"},
    "sampler": {"method": "2-D circulant embedding (pad 2, smooth continuation), "
                          "W1 and W2 the real and imaginary parts of one transform",
                "embedding_tolerance": 1e-6,
                "on_failure": "the run stops (a failed run, not a warning)"},
    "unit": "one seed group = one draw of (W1, W2); its observation averages over the window "
            "and over the copies of the draw: u^2 and u over W1, -W1, W2, -W2; |u|^2 over eta, "
            "-eta, i eta, -i eta; u(eta) alone (no rotation) for the check E u(eta) = 1. "
            "Standard errors are across seed groups only.",
    "report_times": [round(0.1 * k, 1) for k in range(1, 31)],
    "table_times": [0.5, 1.0, 1.5, 2.0],
    "estimates": {"a(t)": "E u_Str^2 - 1", "b(t)": "E u_Sk^2 - 1",
                  "a(t) - b(t)": "from the per-group differences (paired)",
                  "E u_Str - 1": "ordinary mean minus 1",
                  "E u(eta) - 1": "check of E u_Sk = 1 without rotations"},
    "batches": {"A": {"groups": 1000, "seeds": [3_000_000, 3_000_999]},
                "B": {"groups": 1000, "seeds": [4_000_000, 4_000_999]}},
    "shown_batch": "A",
    "diagnostic": {
        "rule": "in time order over report_times, on a and b together: the relative standard "
                "error of the EXCESS (standard error of a over a, of b over b) is below 0.05; "
                "stop at the first time at which either fails and show nothing past the last "
                "passing time. Applied to each batch separately; the figure uses batch A.",
        "threshold": 0.05,
        "descriptive": "at each shown time the largest share of one seed group in the sum of the "
                       "per-group excesses (not a condition; a relative standard error below "
                       "5 percent already bounds it by about 5.1 percent at 1000 groups)",
        "what_it_is": "a prespecified diagnostic on the observed sample and no more: a tail that "
                      "no draw has seen passes it; nothing is called reliable because it passed",
    },
    "separation": "said only at shown times where a - b exceeds two standard errors in both "
                  "batches, and where a, b and a - b of the two batches agree within their "
                  "standard errors (difference below 2 combined standard errors)",
    "gridcheck": {"groups": 200, "seeds": [5_000_000, 5_000_199],
                  "fine": {"dx": 0.005, "dt": 0.0025},
                  "method": "noise drawn on the fine grid (same box), run there, and restricted "
                            "to the base grid (every second point and time level), run there; "
                            "paired per-group differences fine minus base of a, b and a - b "
                            "at the table times"},
    "order_two": "E X_1^2 and 2 E X_2 at this width by quadrature (strwave/moments.py, "
                 "time_reg heat): order-two approximations of b and of a, not the moments",
    "figure": {"file": "figures/skorohod_vs_stratonovich_1d.png",
               "quantity": "the excess E u^2 - 1 on a logarithmic axis, chosen BEFORE the "
                           "reported runs from the pilot below: from t = 0.1 to t = 2.5 the "
                           "excess spans about five decades, so on a linear axis of E u^2 the "
                           "curves and the order-two approximations are indistinguishable "
                           "before t of about 1.5",
               "bands": "pointwise, two estimated standard errors",
               "panel": "one panel, 1299 px wide at 300 dpi (11 cm), 8 pt ticks"},
    "pilot": "60 groups, seeds 9_000_000 to 9_000_059, T = 4, same model and grid; used only to "
             "choose T, the time grid and the axis (relative standard error of the excess about "
             "11 percent at t = 2 with 60 groups); its numbers are not reported",
}


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def setup(dx, dt, X, T, sigma):
    nt = int(round(T / dt)) + 1
    half = int(np.ceil(box_halfwidth(X, T, dx, dt) / dx))
    return nt, half


def run_groups(seeds, dx, dt, X, T, sigma, half=None, restrict=False, workers=16):
    """Observations of every group.  With restrict=True the noise is drawn on the grid
    (dx, dt) and both that grid and its restriction to (2 dx, 2 dt) are run."""
    nt, h = setup(dx, dt, X, T, sigma)
    half = h if half is None else half
    nx = 2 * half + 1
    x = dx * (np.arange(nx) - half)
    shown = np.abs(x) <= X + 1e-12
    nz = SmoothedRieszNoise1D(nt, dt, nx, dx, 0.5, 0.5, sigma**2, sigma**2,
                              workers=workers, time_reg="heat")
    emb = nz.check_embedding(PLAN["sampler"]["embedding_tolerance"])
    every = int(round(0.1 / dt))
    obs, obs_c = [], []
    for s in seeds:
        W1, W2 = nz.sample_pair(fourier_white(s, nz.shape_emb))
        obs.append(group_observations(W1, W2, dt, dx, shown, every))
        if restrict:
            obs_c.append(group_observations(W1[::2, ::2], W2[::2, ::2], 2 * dt, 2 * dx,
                                            shown[::2], every // 2))
    stack = lambda O: {k: np.array([o[k] for o in O]) for k in O[0] if k != "t"} | {"t": O[0]["t"]}
    return (stack(obs), stack(obs_c) if restrict else None,
            {"nt": nt, "nx_box": nx, "box_halfwidth": half * dx, "embedding": emb,
             "shape_emb": list(nz.shape_emb)})


def summarise(O, times):
    t = O["t"]
    idx = [int(np.argmin(np.abs(t - s))) for s in times]
    G = O["str_m2"].shape[0]
    se = lambda A: A.std(axis=0, ddof=1) / np.sqrt(G)
    a, b = O["str_m2"] - 1, O["sk_m2"] - 1
    d, m1, e1 = a - b, O["str_m1"] - 1, O["eta_m1"] - 1
    rows = []
    for s, k in zip(times, idx):
        rows.append({"t": s,
                     "a": float(a[:, k].mean()), "a_se": float(se(a[:, k])),
                     "b": float(b[:, k].mean()), "b_se": float(se(b[:, k])),
                     "a_minus_b": float(d[:, k].mean()), "a_minus_b_se": float(se(d[:, k])),
                     "E_u_str_minus_1": float(m1[:, k].mean()), "E_u_str_minus_1_se": float(se(m1[:, k])),
                     "E_u_eta_minus_1": [float(e1[:, k].real.mean()), float(e1[:, k].imag.mean())],
                     "E_u_eta_minus_1_se": [float(se(e1[:, k].real)), float(se(e1[:, k].imag))],
                     "rse_a": float(se(a[:, k]) / abs(a[:, k].mean())),
                     "rse_b": float(se(b[:, k]) / abs(b[:, k].mean())),
                     "max_share_a": float(a[:, k].max() / a[:, k].sum()),
                     "max_share_b": float(b[:, k].max() / b[:, k].sum())})
    last = None
    for r in rows:
        if max(r["rse_a"], r["rse_b"]) >= PLAN["diagnostic"]["threshold"]:
            break
        last = r["t"]
    return rows, last


def order_two(times):
    v = PLAN["model"]["sigma"]**2
    return [{"t": s, "E_X1_sq": Mo.ex1sq_smoothed(s, 0.5, 0.5, v, v, time_reg="heat"),
             "two_E_X2": 2 * Mo.ex2_smoothed(s, 0.5, 0.5, v, v, time_reg="heat")} for s in times]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["plan", "batch", "gridcheck"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    if args.what == "plan":
        json.dump(PLAN, open(os.path.join(RES, "m4_skorohod_1d_plan.json"), "w"), indent=1)
        return
    prov = provenance.start()
    if prov["tree_dirty"] and not args.allow_dirty:
        raise SystemExit("tree dirty: commit first")
    plan_file = json.load(open(os.path.join(RES, "m4_skorohod_1d_plan.json")))
    if plan_file != json.loads(json.dumps(PLAN)):
        raise SystemExit("PLAN differs from the committed plan file")
    os.makedirs(OUT, exist_ok=True)
    g, m = PLAN["grid"], PLAN["model"]
    t0 = time.time()
    if args.what == "batch":
        bp = PLAN["batches"][args.name]
        seeds = range(bp["seeds"][0], bp["seeds"][1] + 1)
        O, _, info = run_groups(seeds, g["dx"], g["dt"], g["X"], g["T"], m["sigma"],
                                workers=args.workers)
        np.savez(os.path.join(OUT, f"batch_{args.name}.npz"), **O)
        rows, last = summarise(O, PLAN["report_times"])
        rec = {"batch": args.name, "groups": len(seeds), "seeds": bp["seeds"], **info,
               "rows": rows, "diagnostic_last_passing_time": last,
               "diagnostic_first_failing_time": next((r["t"] for r in rows if r["t"] > (last or 0)), None),
               "order_two": order_two(PLAN["report_times"]),
               "sha256_of_arrays": {k: sha(v) for k, v in O.items()}}
        path = os.path.join(RES, f"m4_skorohod_1d_batch_{args.name}.json")
    else:
        gc = PLAN["gridcheck"]
        seeds = range(gc["seeds"][0], gc["seeds"][1] + 1)
        _, half_c = setup(g["dx"], g["dt"], g["X"], g["T"], m["sigma"])
        Of, Oc, info = run_groups(seeds, gc["fine"]["dx"], gc["fine"]["dt"], g["X"], g["T"],
                                  m["sigma"], half=2 * half_c, restrict=True, workers=args.workers)
        np.savez(os.path.join(OUT, "gridcheck_fine.npz"), **Of)
        np.savez(os.path.join(OUT, "gridcheck_base.npz"), **Oc)
        times = PLAN["report_times"]
        tf, tc = Of["t"], Oc["t"]
        G = len(seeds)
        se = lambda A: float(A.std(ddof=1) / np.sqrt(G))
        rows = []
        for s in times:
            kf, kc = int(np.argmin(np.abs(tf - s))), int(np.argmin(np.abs(tc - s)))
            af, bf = Of["str_m2"][:, kf] - 1, Of["sk_m2"][:, kf] - 1
            ac, bc = Oc["str_m2"][:, kc] - 1, Oc["sk_m2"][:, kc] - 1
            r = {"t": s}
            for nm, f_, c_ in (("a", af, ac), ("b", bf, bc), ("a_minus_b", af - bf, ac - bc)):
                r[nm + "_base"] = float(c_.mean())
                r[nm + "_fine_minus_base"] = float((f_ - c_).mean())
                r[nm + "_fine_minus_base_se"] = se(f_ - c_)
                r[nm + "_rel_change"] = float((f_ - c_).mean() / c_.mean())
            rows.append(r)
        rec = {"groups": G, "seeds": gc["seeds"], "fine_grid": gc["fine"],
               "base_grid": {"dx": g["dx"], "dt": g["dt"]}, **info, "rows": rows,
               "sha256_of_arrays": {**{"fine_" + k: sha(v) for k, v in Of.items()},
                                    **{"base_" + k: sha(v) for k, v in Oc.items()}}}
        path = os.path.join(RES, "m4_skorohod_1d_gridcheck.json")
    rec = provenance.finish({**rec, **prov, "seconds": round(time.time() - t0, 1)})
    json.dump(rec, open(path, "w"), indent=1)
    print(path, rec["seconds"], "s")


if __name__ == "__main__":
    main()
