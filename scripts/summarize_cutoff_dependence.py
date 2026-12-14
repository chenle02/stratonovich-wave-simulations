"""results/cutoff_dependence.md: how one sample depends on the regularisation width.

Reads the manifests of the four pictures and results/delta_scaling_1d_T{4,2}.json,
results/cutoff_grid_check_1d.json, results/m3_d2_checks.json.  A record for the
repository, not a slide.
"""
import json
import os

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
J = lambda *p: json.load(open(os.path.join(REPO, *p)))
pc = lambda v: f"{100 * v:.2f}%"

L = ["# Dependence of one sample on the regularisation width\n",
     "A record of what was computed. The book's regularisation cuts the Laplace "
     "frequencies of the time covariance at 1/delta; the Gaussian variant convolves with "
     "Gaussians in t and x. All differences are relative L2 norms of u over the shown window, "
     "between two widths of ONE coupled noise realisation; 'narrower reference' divides by "
     "the profile at the smaller width, 'wider reference' by the other one.\n"]

# ---------------------------------------------------------------- the 1-D pictures
L.append("## 1. The two 1-D pictures (seed 0, |x| <= 10, T = 5)\n")
L.append("| variant | widths | change at T (narrower ref) | (wider ref) | last t below 10% (narrower ref) | (wider ref) | max over t (narrower ref) |")
L.append("|---|---|---|---|---|---|---|")
for name, lab in (("u1d_gaussian", "Gaussian, sigma in t and x"),
                  ("u1d_book_cutoff", "book, time cutoff delta, eps = 0.05^2")):
    m = J("figures", f"{name}.manifest.json")
    for r in m["width_differences_same_sample"]:
        c = r["change_over_time"]
        n, w = c["narrower_width_ref"], c["wider_width_ref"]
        f = lambda v: "never crosses" if v is None else f"{v:.4g}"
        L.append(f"| {lab} | {r['widths'][0]} vs {r['widths'][1]} | {pc(n['at_T'])} | "
                 f"{pc(w['at_T'])} | {f(n['last_t_below_0.1'])} | {f(w['last_t_below_0.1'])} | "
                 f"{pc(n['max_over_t'])} |")
    L.append("")
L.append("Commits recorded in the released manifests: " + ", ".join(
    f"{n} `{J('figures', n + '.manifest.json')['commit'][:12]}`"
    for n in ("u1d_gaussian", "u1d_book_cutoff")) + ".\n")

# ---------------------------------------------------------------- scaling in delta
fits = {}
L.append("## 2. Scaling in the time cutoff (d = 1, book's regularisation)\n")
for T in (4, 2):
    d = J("results", f"delta_scaling_1d_T{T}.json")
    ds = d["deltas"]
    L.append(f"### T = {d['T']:g}, |x| <= {d['X']:g}, eps = {d['eps']:g}, dx = {d['dx']}, "
             f"dt = {d['dt']}, seeds {[r['seed'] for r in d['runs']]} (commit "
             f"`{d['commit'][:12]}`, tree dirty {d['tree_dirty']})\n")
    L.append("Relative L2 change of u(T) when delta halves (narrower reference / wider reference):\n")
    L.append("| seed | " + " | ".join(f"{p:g} -> {q:g}" for p, q in zip(ds, ds[1:])) + " |")
    L.append("|---|" + "---|" * (len(ds) - 1))
    for run in d["runs"]:
        L.append(f"| {run['seed']} | " + " | ".join(
            f"{100 * r['l2_rel_diff_at_T']:.1f}% / {100 * r['l2_rel_diff_at_T_coarser_ref']:.1f}%"
            for r in run["rows"]) + " |")
    f = d["exponent_fit"]
    L.append("\nExponent p in |u_delta - u_(delta/2)| ~ delta^p from consecutive halvings "
             "(absolute L2 differences; mean over seeds +- s.e.):\n")
    L.append("| halvings | " + " | ".join(f"{a:g}/{b:g} vs {b:g}/{c:g}" for a, b, c in
                                          zip(ds, ds[1:], ds[2:])) + " |")
    L.append("|---|" + "---|" * (len(ds) - 2))
    L.append("| p (mean +- s.e.) | " + " | ".join(
        f"{m_:.2f} +- {s_:.2f}" for m_, s_ in zip(f["per_halving_exponent_mean_over_seeds"],
                                                  f["per_halving_exponent_se"])) + " |")
    L.append("| slope of the geometric mean over seeds of the positive differences | " + " | ".join(
        f"{v:.2f}" for v in f["exponent_of_geometric_mean_differences"]) + " |")
    A = np.array([[r["l2_abs_diff_at_T"] for r in run["rows"]] for run in d["runs"]])
    x = np.log2(np.array(ds[:-1]))
    for k0, lab in ((0, "all halvings"), (2, f"halvings from delta = {ds[2]:g}")):
        sl = np.array([np.polyfit(x[k0:], np.log2(a[k0:]), 1)[0] for a in A])
        fits[(T, k0)] = (sl.mean(), sl.std(ddof=1) / np.sqrt(len(sl)), len(sl))
        L.append(f"| p, least-squares slope per seed over {lab} (mean +- s.e. over "
                 f"{len(sl)} seeds) | {sl.mean():.3f} +- {sl.std(ddof=1) / np.sqrt(len(sl)):.3f} |")
    L.append("")
fs = lambda T, k0: f"{fits[(T, k0)][0]:.3f} +- {fits[(T, k0)][1]:.3f}"
L.append("A heuristic reading, for comparison only: the cutoff removes the exponentials with "
         "lambda > 1/delta, each with a flat spectrum below lambda, so it changes the LOW "
         "frequencies of the noise by order delta^(1 - alpha_0) in variance, and the solution "
         "would move like delta^((1 - alpha_0)/2) = delta^(1/4), i.e. p = 0.25 (factor 0.84 per "
         "halving). The fitted slopes over the tested cutoffs (least-squares slope per seed, "
         f"mean +- s.e. over {fits[(2, 0)][2]} seeds) are {fs(2, 0)} at T = 2 and {fs(4, 0)} at "
         f"T = 4 over all halvings, and {fs(2, 2)} and {fs(4, 2)} over the halvings from "
         f"delta = {J('results', 'delta_scaling_1d_T2.json')['deltas'][2]:g}. They summarise "
         "absolute differences over the tested widths; they are compatible with 1/4 over that "
         "range, do not establish a rate, do not exclude any limiting exponent, and say nothing "
         "about the existence or failure of a width-zero limit.\n")

# ---------------------------------------------------------------- grid
g = J("results", "cutoff_grid_check_1d.json")
L.append("## 3. Is it the grid? Matched checks (d = 1, seed 0, delta 0.0125 vs 0.00625)\n")
L.append(f"{g['note']}. Fine grid dx = {g['fine_grid']['dx']}, dt = {g['fine_grid']['dt']}; "
         f"commit `{g['commit'][:12]}`, tree dirty {g['tree_dirty']}. The cutoff "
         "sensitivity persists across the tested grids (the table below: dt halved alone, dx "
         "halved alone, both); four grids of one seed, not a bound against the continuum.\n")
L.append("| grid | cutoff change at T (narrower ref) | (wider ref) | last t below 10% (narrower ref) |")
L.append("|---|---|---|---|")
for k, v in g["cutoff_change"].items():
    n, w = v["finer cutoff"], v["coarser cutoff"]
    L.append(f"| {k} | {pc(n['rel_l2_at_T'])} | {pc(w['rel_l2_at_T'])} | "
             f"{n['last_t_below_10pc_before_first_crossing']} |")
L.append("\nChange of u(T) between grids at fixed cutoff (relative L2, reference: fine grid):\n")
L.append("| delta | " + " | ".join(g["grid_change_of_u_T"][str(g["deltas"][0])]) + " |")
L.append("|---|" + "---|" * len(g["grid_change_of_u_T"][str(g["deltas"][0])]))
for dl, row in g["grid_change_of_u_T"].items():
    L.append(f"| {dl} | " + " | ".join(pc(v) for v in row.values()) + " |")
L.append("")

# ---------------------------------------------------------------- d = 2
c = J("results", "m3_d2_checks.json")["d_widths"]
L.append(f"## 4. d = 2\n")
L.append(f"Book's regularisation (results/M3_d2.md, d): T = {c['T']}, |x_i| <= {c['X']}, "
         f"dx = {c['dx']} (a smaller window than the picture):\n")
L.append("| seed | widths | change at T |")
L.append("|---|---|---|")
for run in c["runs"]:
    for r in run["rows"]:
        L.append(f"| {run['seed']} | {r['sigma_pair'][0]} vs {r['sigma_pair'][1]} | "
                 f"{pc(r['l2_rel_diff_at_T'])} |")
gm = J("figures", "u2d_gaussian.manifest.json")
L.append(f"\nGaussian variant (figures/u2d_gaussian.manifest.json; seed 0; widths "
         f"{gm['sigmas'][0]} vs {gm['sigmas'][1]}; |x_i| <= 4; narrower reference): " + ", ".join(
             f"{pc(r['l2_rel_change'])} at t = {r['t']:g}" for r in gm["gate"]["rows"]) + ".\n")
open(os.path.join(REPO, "results", "cutoff_dependence.md"), "w").write("\n".join(L))
print("\n".join(L))
