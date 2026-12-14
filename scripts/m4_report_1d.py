"""Figure, manifest and summary of the Skorohod / Stratonovich comparison, d = 1.

    python3 scripts/m4_report_1d.py

Reads results/m4_skorohod_1d_plan.json, results/m4_skorohod_1d_batch_{A,B}.json,
results/m4_skorohod_1d_gridcheck.json; writes figures/skorohod_vs_stratonovich_1d.png
with its manifest and results/M4_skorohod_1d.md.  Every choice of what is shown was
fixed in the plan before the runs.
"""

import hashlib
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from strwave import provenance  # noqa: E402

REPO = provenance.REPO
CM = 1 / 2.54
J = lambda *p: json.load(open(os.path.join(REPO, *p)))
# Okabe-Ito vermillion and blue: distinct for the common colour-vision deficiencies
# and on a projector.
C_STR, C_SK = "#D55E00", "#0072B2"
CAPTION = ("Second moments of the ordinary and Wick products of the same Gaussian-smoothed "
           "model (u_tt = u_xx + u W, u = 1 at rest, alpha = alpha_0 = 1/2, smoothing of "
           "standard deviation 0.05 in t and x), d = 1: the excess E u^2 - 1 on a logarithmic "
           "axis, Monte Carlo estimates over 1000 independent seed groups with pointwise bands "
           "of two estimated standard errors. At order two in the noise amplitude, the ordinary "
           "moment has the additional inside-chain term 2 E X_2; dashed: order-two "
           "approximations at this width. The Wick moment is estimated through the squared "
           "modulus of the solution driven by a complex noise, which gives second moments only. "
           "It shows the model; it does not test the theorem.")


def by_t(rows):
    return {round(r["t"], 6): r for r in rows}


ANALYSIS = {
    "name": "analysis rules of 2026-12-13",
    "source": "the block ANALYSIS in scripts/m4_report_1d.py, which states the rules; they "
              "were fixed in writing on 2026-12-13 before any result and audited; applied here "
              "to the stored per-group arrays, no new run. The data design is "
              "results/m4_skorohod_1d_plan.json (commit 56cb317), unchanged.",
    "screen": "the plan's screen (relative standard error of each excess "
              "below 0.05, in time order, stop at the first failure of either), and a "
              "non-positive estimated excess at a positive time fails",
    "concentration": "largest share of one seed group in the sum of the "
                     "per-group second-moment observations (group averages of u^2 and of "
                     "|u|^2, not negative), at the shown times, both batches; reported, not a "
                     "condition",
    "agreement": "discrepancy between the batches over sqrt(SE_A^2 + SE_B^2) "
                 "for a, b, a - b; below 2 governs the word 'separate' (with a - b above 2 of its "
                 "standard errors in both batches); at most 3 at every shown time is reported "
                 "with its largest ratio; both are prespecified descriptive screens, not adjusted "
                 "for the many times and quantities; a zero combined standard error gives ratio "
                 "0 for a zero discrepancy and fails otherwise",
    "grid": "at each time, (|shift of a - b| + 2 SE of the shift) over the "
            "smaller of the two batches' estimates of a - b, pass if at most 1/5; a non-positive "
            "smaller estimate fails; prespecified at the table times, reported at every shown "
            "time; any sentence keeps a finite-grid scope",
    "log_axis": "no band endpoint may be clipped silently",
}


def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def ratio(x, y, k):
    c = float(np.hypot(x[k + "_se"], y[k + "_se"]))
    d = x[k] - y[k]
    if c == 0:
        return 0.0 if d == 0 else float("inf")
    return float(d / c)


def analysis(plan, A, B, G, rA, rB, rG, shown, stop):
    """The analysis rules (ANALYSIS) on the stored data."""
    out = {"rules": ANALYSIS}
    # stored per-group arrays, checked against the hashes recorded by the runs
    npz = {}
    for n, R in (("A", A), ("B", B)):
        O = np.load(os.path.join(REPO, "out", "m4", f"batch_{n}.npz"))
        for k, h in R["sha256_of_arrays"].items():
            if sha_arr(O[k]) != h:
                raise SystemExit(f"batch {n}: array {k} does not match its recorded sha256")
        npz[n] = O
    out["per_group_arrays"] = "out/m4/batch_{A,B}.npz (not versioned), every array matched " \
                              "its sha256 in the batch JSON"

    def screen(rows):
        last, first_fail = None, None
        for r in rows:
            if r["a"] <= 0 or r["b"] <= 0 or max(r["rse_a"], r["rse_b"]) >= 0.05:
                first_fail = r["t"]
                break
            last = r["t"]
        return last, first_fail
    sA, sB = screen(A["rows"]), screen(B["rows"])
    if sA[0] != stop:
        raise SystemExit("screen with the non-positive rule changes the shown range")
    out["screen"] = {"A_last_pass": sA[0], "A_first_fail": sA[1], "B_last_pass": sB[0],
                     "B_first_fail": sB[1],
                     "non_positive_excess_at_a_positive_time": bool(any(
                         r["a"] <= 0 or r["b"] <= 0 for R in (A, B) for r in R["rows"]))}
    # agreement
    R2 = {s: {k: ratio(rA[s], rB[s], k) for k in ("a", "b", "a_minus_b")} for s in shown}
    allr = [(abs(v), s, k) for s, d in R2.items() for k, v in d.items()]
    mx = max(allr)
    out["agreement"] = {"ratios_A_minus_B_over_combined_se": R2,
                        "largest_abs_ratio": {"value": mx[0], "t": mx[1], "quantity": mx[2]},
                        "check_at_3_passes_at_every_shown_time": bool(mx[0] <= 3),
                        "times_failing_the_condition_at_2": [s for s in shown
                                                              if max(abs(v) for v in R2[s].values()) >= 2]}
    gap = [min(R[s]["a_minus_b"] / R[s]["a_minus_b_se"] for R in (rA, rB)) for s in shown]
    out["smallest_gap_in_its_standard_errors_both_batches"] = float(min(gap))
    # concentration of the second-moment observations
    conc = {}
    for n, O in npz.items():
        t = O["t"]
        rows = {}
        for s in shown:
            k = int(np.argmin(np.abs(t - s)))
            rows[s] = {key: float(O[f][:, k].max() / O[f][:, k].sum())
                       for key, f in (("ordinary", "str_m2"), ("wick", "sk_m2"))}
        conc[n] = {"per_time": rows,
                   "max": {key: max(r[key] for r in rows.values()) for key in ("ordinary", "wick")}}
    out["concentration_second_moment_observations"] = conc
    # grid criterion
    grows = {}
    for s in shown:
        g = rG[s]
        small = min(rA[s]["a_minus_b"], rB[s]["a_minus_b"])
        crit = (abs(g["a_minus_b_fine_minus_base"]) + 2 * g["a_minus_b_fine_minus_base_se"]) / small \
            if small > 0 else float("inf")
        grows[s] = {"criterion": float(crit), "pass": bool(small > 0 and crit <= 0.2),
                    "rel_shift_a_minus_b": g["a_minus_b_rel_change"],
                    "rel_shift_a": g["a_rel_change"], "rel_shift_b": g["b_rel_change"]}
    tt = [s for s in plan["table_times"] if s in grows]
    out["grid"] = {"per_shown_time": grows,
                   "max_criterion_table_times": max(grows[s]["criterion"] for s in tt),
                   "max_criterion_shown_times": max(r["criterion"] for r in grows.values()),
                   "passes_at_every_shown_time": all(r["pass"] for r in grows.values()),
                   "largest_abs_rel_shift": {k: max(abs(r["rel_shift_" + k]) for r in grows.values())
                                             for k in ("a", "b", "a_minus_b")}}
    # log axis: band endpoints and band widths (batch A, the plotted one)
    lo = [rA[s][k] - 2 * rA[s][k + "_se"] for s in shown for k in ("a", "b")]
    width = {key: max(float(np.log10((rA[s][k] + 2 * rA[s][k + "_se"])
                                     / (rA[s][k] - 2 * rA[s][k + "_se"]))) for s in shown)
             for key, k in (("ordinary", "a"), ("wick", "b"))}
    out["log_axis"] = {"all_band_endpoints_positive": bool(min(lo) > 0),
                       "smallest_lower_endpoint": float(min(lo)), "truncated": "nothing",
                       "largest_full_band_width_decades": width}
    return out


def main():
    plan = J("results", "m4_skorohod_1d_plan.json")
    A, B = J("results", "m4_skorohod_1d_batch_A.json"), J("results", "m4_skorohod_1d_batch_B.json")
    G = J("results", "m4_skorohod_1d_gridcheck.json")
    stop = A["diagnostic_last_passing_time"]
    if stop is None:
        raise SystemExit("the diagnostic fails at the first time: no picture")
    shown = [t for t in plan["report_times"] if t <= stop + 1e-9]
    rA, rB, rG = by_t(A["rows"]), by_t(B["rows"]), by_t(G["rows"])
    o2 = by_t(A["order_two"])
    an = analysis(plan, A, B, G, rA, rB, rG, shown, stop)

    # batch agreement and separation at every shown time
    def agree(x, y, k):
        return abs(x[k] - y[k]) < 2 * np.hypot(x[k + "_se"], y[k + "_se"])
    per_time = []
    for t in shown:
        a, b = rA[t], rB[t]
        ag = {k: bool(agree(a, b, k)) for k in ("a", "b", "a_minus_b")}
        sepA = a["a_minus_b"] > 2 * a["a_minus_b_se"]
        sepB = b["a_minus_b"] > 2 * b["a_minus_b_se"]
        per_time.append({"t": t, "batches_agree": ag,
                         "a_minus_b_over_2se": [a["a_minus_b"] / (2 * a["a_minus_b_se"]),
                                                b["a_minus_b"] / (2 * b["a_minus_b_se"])],
                         "separate": bool(sepA and sepB and all(ag.values()))})
    sep_times = [p["t"] for p in per_time if p["separate"]]

    # ---------------------------------------------------------------- figure
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 7.5})
    def draw(png, height_px, legend_loc, ylabel):
        fig, ax = plt.subplots(figsize=(11 * CM, 11 * CM * height_px / 1299))
        t = np.array(shown)
        for key, col, lab in (("a", C_STR, "ordinary product (Stratonovich), Monte Carlo"),
                              ("b", C_SK, "Wick product (Skorohod), Monte Carlo")):
            m = np.array([rA[s][key] for s in shown])
            se = np.array([rA[s][key + "_se"] for s in shown])
            ax.fill_between(t, m - 2 * se, m + 2 * se, color=col, alpha=0.35, lw=0)
            ax.plot(t, m, color=col, lw=0.9, label=lab)
        tt = np.array(shown)
        l1, = ax.plot(tt, [o2[s]["E_X1_sq"] + o2[s]["two_E_X2"] for s in shown], ls="--",
                      color=C_STR, alpha=0.55, lw=1.0)
        l2, = ax.plot(tt, [o2[s]["E_X1_sq"] for s in shown], ls="--", color=C_SK, alpha=0.55, lw=1.0)
        h, lb = ax.get_legend_handles_labels()
        grey = Line2D([], [], ls="--", color="0.45", lw=1.0)
        ax.legend(h + [grey], lb + ["order two at this width"], loc=legend_loc, frameon=False)
        ax.set_yscale("log")
        ax.set_xlabel("$t$")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, stop)
        fig.tight_layout(pad=0.3)
        fig.savefig(png, dpi=300)
        plt.close(fig)

    png = os.path.join(REPO, "figures", "skorohod_vs_stratonovich_1d.png")
    draw(png, 732, "upper left", r"$\mathbb{E}\,u(t,x)^2 - 1$")
    png_slide = os.path.join(REPO, "figures", "skorohod_vs_stratonovich_1d_slide.png")
    # the slide variant names the simulated field u_eps (the smoothed equation's solution)
    draw(png_slide, 543, "lower right", r"$\mathbb{E}\,u_\varepsilon(t,x)^2 - 1$")

    # ---------------------------------------------------------------- table of the picture
    # exactly the values drawn above (batch A, bands of two standard errors), for pgfplots
    tcols = {"t": np.array(shown, float)}
    for key, name in (("a", "ordinary"), ("b", "wick")):
        m = np.array([rA[s][key] for s in shown])
        se = np.array([rA[s][key + "_se"] for s in shown])
        tcols[name], tcols[name + "_lo"], tcols[name + "_hi"] = m, m - 2 * se, m + 2 * se
    tcols["ordinary_order2"] = np.array([o2[s]["E_X1_sq"] + o2[s]["two_E_X2"] for s in shown])
    tcols["wick_order2"] = np.array([o2[s]["E_X1_sq"] for s in shown])
    dat = os.path.join(REPO, "figures", "skorohod_vs_stratonovich_1d.dat")
    np.savetxt(dat, np.column_stack(list(tcols.values())), fmt="%.10e",
               header=" ".join(tcols), comments="")
    back = np.loadtxt(dat, skiprows=1)
    table_info = {
        "file": "figures/skorohod_vs_stratonovich_1d.dat", "columns": list(tcols),
        "rows": int(back.shape[0]),
        "sha256": hashlib.sha256(open(dat, "rb").read()).hexdigest(),
        "values": "the values drawn in both pictures: batch A means of E u^2 - 1 (ordinary and "
                  "Wick products), the band edges mean -+ 2 standard errors, and the order-two "
                  "approximations E X_1^2 + 2 E X_2 (ordinary) and E X_1^2 (Wick) at this width",
        "max_rel_diff_table_vs_values_drawn": float(max(
            np.max(np.abs(back[:, k] - v) / np.abs(v)) for k, v in enumerate(tcols.values())
            if k > 0)),
        "format": "one header row, space separated, %.10e"}

    # ---------------------------------------------------------------- manifest
    prov = provenance.start()
    keys = ("a", "a_se", "b", "b_se", "a_minus_b", "a_minus_b_se", "E_u_str_minus_1",
            "E_u_str_minus_1_se", "E_u_eta_minus_1", "E_u_eta_minus_1_se", "rse_a", "rse_b",
            "max_share_a", "max_share_b")
    table = [{"t": s, "batch_A": {k: rA[s][k] for k in keys}, "batch_B": {k: rB[s][k] for k in keys},
              "order_two": {"E_X1_sq": o2[s]["E_X1_sq"], "two_E_X2": o2[s]["two_E_X2"]},
              "gridcheck": {k: v for k, v in rG[s].items() if k != "t"}}
             for s in plan["table_times"] if s <= stop + 1e-9]
    man = {
        "figure": "figures/skorohod_vs_stratonovich_1d.png",
        "plan": "results/m4_skorohod_1d_plan.json (committed before the runs)",
        "model": plan["model"], "grid": plan["grid"], "unit": plan["unit"],
        "sampler": {**plan["sampler"], "embedding_errors_batch_A": A["embedding"],
                    "embedding_errors_gridcheck_fine": G["embedding"]},
        "batches": {n: {"groups": R["groups"], "seeds": R["seeds"], "commit": R["commit"],
                        "tree_dirty": R["tree_dirty"], "seconds": R["seconds"],
                        "diagnostic_last_passing_time": R["diagnostic_last_passing_time"],
                        "diagnostic_first_failing_time": R["diagnostic_first_failing_time"],
                        "sha256_of_arrays": R["sha256_of_arrays"]}
                    for n, R in (("A", A), ("B", B))},
        "shown_batch": "A",
        "diagnostic": {**plan["diagnostic"], "stopped_after": stop,
                       "shown_times": shown,
                       "max_share_at_shown_times_A": {"a": max(rA[s]["max_share_a"] for s in shown),
                                                       "b": max(rA[s]["max_share_b"] for s in shown)}},
        "bands": "pointwise: two estimated standard errors across seed groups at each t; full "
                 f"widths at most {an['log_axis']['largest_full_band_width_decades']['ordinary']:.4f} "
                 f"decade (ordinary) and {an['log_axis']['largest_full_band_width_decades']['wick']:.4f} "
                 "(Wick), so at early times they are hardly wider than the line; no band endpoint "
                 "is non-positive and nothing is truncated",
        "analysis": an,
        "legend": "the dashed curve in the colour of each product is its order-two "
                  "approximation; the legend shows one grey dashed handle for both",
        "axis": "the excess E u^2 - 1 on a logarithmic axis: " + plan["figure"]["quantity"],
        "order_two_curves": "dashed, lighter: E X_1^2 + 2 E X_2 (ordinary) and E X_1^2 (Wick) "
                            "at this width by quadrature (strwave/moments.py); approximations, "
                            "not the moments",
        "E_u_str": "E u_Str - 1 is in the table below and not in the picture",
        "separation": {"rule": plan["separation"], "per_time": per_time,
                       "times_where_separate": sep_times},
        "table": table,
        "gridcheck": {"groups": G["groups"], "seeds": G["seeds"], "fine_grid": G["fine_grid"],
                      "base_grid": G["base_grid"], "commit": G["commit"],
                      "tree_dirty": G["tree_dirty"], "method": plan["gridcheck"]["method"],
                      "sha256_of_arrays": G["sha256_of_arrays"]},
        "what_the_diagnostic_is": plan["diagnostic"]["what_it_is"],
        "not_shown": "the complex field is not a sample of the Skorohod solution; everything "
                     "refers to the regularised equation at width 0.05; no limit of vanishing "
                     "width is computed",
        "slide_variant": {"file": "figures/skorohod_vs_stratonovich_1d_slide.png",
                          "sha256": hashlib.sha256(open(png_slide, "rb").read()).hexdigest(),
                          "size_px": [1299, 543],
                          "note": "differs from the first picture only in its height and the "
                                  "legend's position (lower right)"},
        "table_of_the_picture": table_info,
        "proposed_caption": CAPTION,
        "commit_of_this_figure": prov["commit"], "tree_dirty": prov["tree_dirty"],
    }
    json.dump(man, open(os.path.join(REPO, "figures", "skorohod_vs_stratonovich_1d.manifest.json"),
                        "w"), indent=1)

    # ---------------------------------------------------------------- summary
    f = lambda x, s: f"{x:.4g} ± {s:.2g}"
    L = ["# Skorohod beside Stratonovich: second moments in d = 1\n",
         "Generated by `scripts/m4_report_1d.py` from `results/m4_skorohod_1d_batch_A.json`, "
         "`..._batch_B.json`, `..._gridcheck.json`; the plan `results/m4_skorohod_1d_plan.json` "
         "was committed before the runs. Picture: `figures/skorohod_vs_stratonovich_1d.png` "
         "with its manifest.\n",
         "## Method\n",
         "Ordinary (Stratonovich) and Wick (Skorohod) products of the same regularised noise: "
         "Gaussian smoothing of standard deviation 0.05 in t and x, alpha = alpha_0 = 1/2, "
         "u = 1 at rest, d = 1. With W1, W2 independent copies and eta = (W1 + i W2)/sqrt 2, "
         "E |u(eta)|^2 = E u_Sk^2 and E u(eta) = 1 (docs/method.pdf, section 5). One seed group "
         "is one draw of (W1, W2); its observation averages over |x| <= 10 and over the copies "
         "(u^2 over W1, -W1, W2, -W2; |u|^2 over eta, -eta, i eta, -i eta). Standard errors are "
         "across groups. Grid dx = 0.01, dt = 0.005, rigorous box.\n",
         "## What is proved, what is computed, what is an approximation\n",
         "- Proved (at fixed positive width, reviewed): the identity E |u(eta)|^2 = E u_Sk^2, "
         "the L^2 convergence of both series, that the Wick series is the Skorohod mild solution "
         "of the regularised equation; on the grid the identity is algebraic.\n"
         "- Computed (Monte Carlo): a(t) = E u_Str^2 - 1, b(t) = E u_Sk^2 - 1, a - b (paired), "
         "E u_Str - 1, E u(eta) - 1.\n"
         "- Approximations: the order-two values E X_1^2 + 2 E X_2 and E X_1^2 at this width "
         "(quadrature); they are not the moments.\n",
         "## Diagnostic\n",
         f"Rule fixed in advance: {plan['diagnostic']['rule']} Batch A passes up to t = {stop} "
         f"and first fails at t = {A['diagnostic_first_failing_time']}; batch B passes up to "
         f"t = {B['diagnostic_last_passing_time']} (first failure "
         f"{B['diagnostic_first_failing_time']}). {plan['diagnostic']['what_it_is'].capitalize()}. "
         f"No estimated excess is non-positive at a positive time.\n",
         "## Analysis rules\n",
         "Rules: " + ANALYSIS["source"] + "\n",
         "- Concentration (reported, not a condition): largest share of one seed group in the "
         "sum of the per-group second-moment observations at the shown times: batch A "
         f"{100 * an['concentration_second_moment_observations']['A']['max']['ordinary']:.4f}% "
         f"(ordinary), {100 * an['concentration_second_moment_observations']['A']['max']['wick']:.4f}% "
         f"(Wick); batch B {100 * an['concentration_second_moment_observations']['B']['max']['ordinary']:.4f}%, "
         f"{100 * an['concentration_second_moment_observations']['B']['max']['wick']:.4f}%. "
         f"(Shares of the per-group excesses, batch A: "
         f"{man['diagnostic']['max_share_at_shown_times_A']['a']:.3f}, "
         f"{man['diagnostic']['max_share_at_shown_times_A']['b']:.3f}; an excess can be negative, "
         "so these are not the measure.)\n"
         f"- Agreement of the batches: largest |discrepancy| "
         f"{an['agreement']['largest_abs_ratio']['value']:.3f} combined standard errors "
         f"({an['agreement']['largest_abs_ratio']['quantity']} at t = "
         f"{an['agreement']['largest_abs_ratio']['t']}); the check at 3 "
         f"{'passes' if an['agreement']['check_at_3_passes_at_every_shown_time'] else 'FAILS'}; "
         f"the condition at 2, which governs the word 'separate', fails at t = "
         f"{an['agreement']['times_failing_the_condition_at_2']}. Both are prespecified "
         "descriptive screens, not adjusted for the many times and quantities. In both batches "
         f"a - b is at least {an['smallest_gap_in_its_standard_errors_both_batches']:.1f} of its "
         "standard errors at every shown time.\n"
         f"- Grid: (|shift of a - b| + 2 SE) over the smaller batch estimate of a - b is at most "
         f"{an['grid']['max_criterion_table_times']:.2e} at the table times and "
         f"{an['grid']['max_criterion_shown_times']:.4f} at the shown times, against 1/5; "
         f"largest relative shifts {100 * an['grid']['largest_abs_rel_shift']['a']:.4f}% (a), "
         f"{100 * an['grid']['largest_abs_rel_shift']['b']:.4f}% (b), "
         f"{100 * an['grid']['largest_abs_rel_shift']['a_minus_b']:.4f}% (a - b). On this grid "
         "pair: the tested refinement changes the difference by less than 0.2 percent; one "
         "matched refinement is not a bound against the continuum.\n"
         f"- Logarithmic axis: smallest lower band endpoint "
         f"{an['log_axis']['smallest_lower_endpoint']:.3g} (positive); nothing is truncated.\n",
         "## Numbers at the table times (one standard error)\n",
         "| t | batch | a = E u_Str^2 - 1 | b = E u_Sk^2 - 1 | a - b | E u_Str - 1 | E u(eta) - 1 (re, im) | order two: E X_1^2 + 2 E X_2 | E X_1^2 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for row in table:
        for nm in ("A", "B"):
            r = row["batch_" + nm]
            L.append(f"| {row['t']} | {nm} | {f(r['a'], r['a_se'])} | {f(r['b'], r['b_se'])} | "
                     f"{f(r['a_minus_b'], r['a_minus_b_se'])} | "
                     f"{f(r['E_u_str_minus_1'], r['E_u_str_minus_1_se'])} | "
                     f"{r['E_u_eta_minus_1'][0]:+.2g} ± {r['E_u_eta_minus_1_se'][0]:.1g}, "
                     f"{r['E_u_eta_minus_1'][1]:+.2g} ± {r['E_u_eta_minus_1_se'][1]:.1g} | "
                     f"{row['order_two']['E_X1_sq'] + row['order_two']['two_E_X2']:.4g} | "
                     f"{row['order_two']['E_X1_sq']:.4g} |")
    L.append("\n## Separation and batch agreement at every shown time\n")
    L.append("| t | a, b, a - b of the batches agree (within 2 combined s.e.) | (a - b)/(2 s.e.) A, B | separate |")
    L.append("|---|---|---|---|")
    for p in per_time:
        ag = ", ".join("yes" if p["batches_agree"][k] else "NO" for k in ("a", "b", "a_minus_b"))
        L.append(f"| {p['t']} | {ag} | {p['a_minus_b_over_2se'][0]:.1f}, "
                 f"{p['a_minus_b_over_2se'][1]:.1f} | {'yes' if p['separate'] else 'no'} |")
    L.append(f"\nOn this grid, the estimated curves are said to separate at t in {sep_times if sep_times else 'no shown time'}.\n")
    L.append(f"## Grid (paired; {G['groups']} groups, seeds {G['seeds'][0]}..{G['seeds'][1]})\n")
    L.append(f"{plan['gridcheck']['method']}. Fine grid dx = {G['fine_grid']['dx']}, "
             f"dt = {G['fine_grid']['dt']}.\n")
    L.append("| t | a (base) | fine - base of a | rel. | b (base) | fine - base of b | rel. | fine - base of a - b | rel. |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for s in shown:
        g = rG[s]
        L.append(f"| {s} | {g['a_base']:.4g} | {f(g['a_fine_minus_base'], g['a_fine_minus_base_se'])} | "
                 f"{100 * g['a_rel_change']:+.2f}% | {g['b_base']:.4g} | "
                 f"{f(g['b_fine_minus_base'], g['b_fine_minus_base_se'])} | {100 * g['b_rel_change']:+.2f}% | "
                 f"{f(g['a_minus_b_fine_minus_base'], g['a_minus_b_fine_minus_base_se'])} | "
                 f"{100 * g['a_minus_b_rel_change']:+.2f}% |")
    L.append("\n## Files and provenance\n")
    for n, R in (("A", A), ("B", B), ("grid check", G)):
        L.append(f"- {n}: commit `{R['commit'][:12]}`, tree dirty {R['tree_dirty']}, "
                 f"{R['seconds']:.0f} s; embedding errors (time, space) "
                 f"{R['embedding']['time_clip_cov_error']:.1e}, "
                 f"{R['embedding']['space_clip_cov_error']:.1e}; sha256 of the arrays in the JSON.")
    zab = [[(rA[s][k] - rB[s][k]) / np.hypot(rA[s][k + "_se"], rB[s][k + "_se"])
            for k in ("a", "b", "a_minus_b")] for s in shown]
    zeta = {n: max(max(abs(R[s]["E_u_eta_minus_1"][j]) / R[s]["E_u_eta_minus_1_se"][j]
                       for j in (0, 1)) for s in shown) for n, R in (("A", rA), ("B", rB))}
    man["batch_difference_in_combined_se"] = {"per_time": dict(zip(shown, zab)),
                                              "range": [float(np.min(zab)), float(np.max(zab))]}
    man["E_u_eta_check_max_abs_z"] = zeta
    json.dump(man, open(os.path.join(REPO, "figures", "skorohod_vs_stratonovich_1d.manifest.json"),
                        "w"), indent=1)
    L.append("\n## What is unsure\n")
    L.append(f"- Batch B lies above batch A at every shown time: (A - B) over the combined "
             f"standard error ranges from {np.min(zab):.2f} to {np.max(zab):.2f} for a, b and "
             f"a - b. The same groups enter every time, so this is essentially one fluctuation "
             f"of about two standard errors, not many; by the rule fixed in advance the batches "
             f"do not agree at the times marked NO above, and separation is not said there.\n"
             f"- The check E u(eta) = 1 (no rotations): largest |deviation|/s.e. over the shown "
             f"times and the real and imaginary parts {zeta['A']:.2f} in batch A and "
             f"{zeta['B']:.2f} in batch B. The batch B value is explained by an independent "
             f"review: the mean of the W2 fields of batch B over the window and "
             f"up to t = 0.5 is about 2.66 standard errors below zero, and the linear response to "
             f"that mean gives -0.01243 and -0.01707 at t = 0.5 and 0.6, against the observed "
             f"-0.01285 and -0.01787.")
    L.append("- The diagnostic is a statement about the observed sample, not a tail bound: the "
             "second moment can be governed by draws no group has seen, and the excess grows by "
             "orders of magnitude over the shown times.\n"
             "- Everything is at width 0.05 with the Gaussian regularisation, which is not the "
             "book's in time; nothing is said about the limit of vanishing width.\n"
             "- The complex field gives second moments only; it is not a Skorohod sample.\n"
             "- The grid check uses 200 groups on one refinement step.")
    L.append(f"\nProposed caption: {CAPTION}\n")
    open(os.path.join(REPO, "results", "M4_skorohod_1d.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
