"""Plot and tabulate the small-time comparison (d = 1) from results/m3_small_time_1d_*.json.

    python3 scripts/m3_plot_small_time.py

Writes figures/small_time_moments_1d.pdf (vector) and results/M3_small_time_1d.md.
Both quantities are divided by t^3 = t^beta (beta = 4 - alpha - alpha_0 = 3), so
the book's order-two coefficients (E:riesz-two) are horizontal lines.
"""

import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
from strwave import moments as Mo  # noqa: E402

CM = 1 / 2.54
A0 = A = 0.5


def load(sig):
    return json.load(open(os.path.join(REPO, "results", f"m3_small_time_1d_sigma{sig}.json")))


def main():
    runs = {s: load(s) for s in (0.05, 0.025)}
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 7.5,
                         "figure.facecolor": "white", "savefig.facecolor": "white",
                         "axes.linewidth": 0.6})
    fig, axs = plt.subplots(1, 2, figsize=(11 * CM, 6.6 * CM))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.36, wspace=0.28)
    tt = np.linspace(0.08, 0.52, 45)
    colours = {0.05: "#1b6ca8", 0.025: "#c0392b"}
    marks = {0.05: "o", 0.025: "s"}
    for k, (key, se, fn, book, title) in enumerate([
            ("mc_Eu_minus_1", "mc_Eu_minus_1_se",
             lambda t, s: Mo.ex2_smoothed(t, A0, A, s, s * s),
             Mo.ex2_book(1.0, A0, A), r"$(\mathbb{E}\,u-1)/t^3$"),
            ("mc_Eu2_minus_1", "mc_Eu2_minus_1_se",
             lambda t, s: Mo.ex1sq_smoothed(t, A0, A, s, s * s) + 2 * Mo.ex2_smoothed(t, A0, A, s, s * s),
             Mo.ex1sq_book(1.0, A0, A) + 2 * Mo.ex2_book(1.0, A0, A),
             r"$(\mathbb{E}\,u^2-1)/t^3$")]):
        ax = axs[k]
        ax.axhline(book, color="0.2", ls="--", lw=0.9, label="book (width 0)")
        for s, run in runs.items():
            ax.plot(tt, [fn(t, s) / t**3 for t in tt], color=colours[s], lw=0.9,
                    label=f"order two, width {s:g}")
            t = np.array([r["t"] for r in run["rows"]])
            y = np.array([r[key] for r in run["rows"]]) / t**3
            e = np.array([r[se] for r in run["rows"]]) / t**3
            ax.errorbar(t, y, yerr=2 * e, fmt=marks[s], ms=2.8, color=colours[s], mfc="white",
                        mew=0.8, elinewidth=0.8, capsize=1.5,
                        label=f"Monte Carlo, width {s:g} ($\\pm 2$ s.e.)")
        ax.set_xlabel("$t$")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlim(0.07, 0.53)
    h, lab = axs[0].get_legend_handles_labels()
    order = [0, 1, 3, 2, 4]          # book; then width 0.05 curve, MC; width 0.025 curve, MC
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, columnspacing=1.5,
               handlelength=1.8)
    path = os.path.join(REPO, "figures", "small_time_moments_1d.pdf")
    fig.savefig(path)
    plt.close(fig)

    L = ["# Small-time moments in dimension one against the book's order-two coefficients\n"]
    for s, run in runs.items():
        L.append(f"## Width {s:g}\n")
        L.append(f"{run['draws']} draws (seeds {run['seeds']}), {run['fields_per_draw']}; "
                 f"dx = {run['dx']:g}, dt = {run['dt']:g}, average over |x| <= {run['X_averaged']:g}; "
                 f"commit `{run['commit'][:12]}` ({run.get('commit_read', 'commit read at the end of the run')}), tree dirty "
                 f"{run['tree_dirty']}. Embedding covariance error (time, space): "
                 f"{run['embedding']['time_clip_cov_error']:.1e}, "
                 f"{run['embedding']['space_clip_cov_error']:.1e}.\n")
        L.append("| t | MC E u - 1 | order two, width | book | MC / order two | "
                 "MC E u^2 - 1 | order two, width | book | MC / order two |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for r in run["rows"]:
            L.append(f"| {r['t']:.2f} | {r['mc_Eu_minus_1']:.5f} ± {r['mc_Eu_minus_1_se']:.5f} | "
                     f"{r['order2_width_sigma_EX2']:.5f} | {r['order2_book_EX2']:.5f} | "
                     f"{r['ratio_mc_to_width_sigma_first']:.4f} ± {r['ratio_se_first']:.4f} | "
                     f"{r['mc_Eu2_minus_1']:.5f} ± {r['mc_Eu2_minus_1_se']:.5f} | "
                     f"{r['order2_width_sigma_M2']:.5f} | {r['order2_book_M2']:.5f} | "
                     f"{r['ratio_mc_to_width_sigma_second']:.4f} ± {r['ratio_se_second']:.4f} |")
        L.append("")
    L.append("Errors are one standard error across draws (the plot shows two). The order-two "
             "values at width sigma are exact quadratures (strwave/moments.py) for the book's "
             "regularisation at width sigma (time cutoff delta = sigma, space eps = sigma^2); "
             "'book' is E:riesz-two with c_alpha = 1.\n")
    open(os.path.join(REPO, "results", "M3_small_time_1d.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
