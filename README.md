# Stratonovich wave simulations

*Pictures and movies of the hyperbolic Anderson model, with the method and its checks*

[![Release v1.0.3](https://img.shields.io/badge/release-v1.0.3-blue)](CHANGELOG.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25214827.svg)](https://doi.org/10.5281/zenodo.25214827)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)
[![Website](https://img.shields.io/badge/website-pictures%20and%20movies-blue)](https://chenle02.github.io/stratonovich-wave-simulations/)
[![Method note](https://img.shields.io/badge/method%20note-PDF-blue)](docs/method.pdf)
[![Book: arXiv:2611.23014](https://img.shields.io/badge/book-arXiv%3A2611.23014-b31b1b)](https://arxiv.org/abs/2611.23014)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue)](#rerunning-from-a-clean-clone)

**Contents:**
[Status](#status) ·
[Gallery](#gallery) ·
[Movies](#movies) ·
[Ground rules](#ground-rules) ·
[The regularised noise](#the-regularised-noise-two-variants) ·
[Layout](#layout) ·
[Rerunning](#rerunning-from-a-clean-clone) ·
[AI use](#ai-use) ·
[Citation](#citation) ·
[License](#license)

<p align="center">
  <img src="figures/u1d_gaussian_with_noise.png" width="88%"
       alt="Left: a smoothed space-time Gaussian noise. Right: the simulated solution, with cone-shaped features.">
</p>
<p align="center"><sub>One sample in dimension one: the smoothed noise (left) and the wave it drives (right).
Gaussian smoothing of standard deviation 0.05 in t and x; the solution is coloured by asinh(u - 1), white at the initial value 1,
and the noise has its own scale centred at zero.</sub></p>

Numerical simulations of the wave equation with multiplicative Gaussian noise,
read in the Stratonovich sense (the hyperbolic Anderson model):

```math
\partial_t^2 u = \Delta u + u\,\dot W, \qquad u(0,x) = 1, \qquad \partial_t u(0,x) = 0,
```

in space dimension one, and two when feasible. The driving noise `Ẇ` is centred
Gaussian with amplitude one and covariance `|s - t|^(-alpha_0)` in time and a
Riesz kernel `|x - y|^(-alpha)` in space, with `alpha = alpha_0 = 1/2`.

The model and its second-moment asymptotics are the subject of the book
*Stratonovich Waves Driven by Space-Time Gaussian Noise* (arXiv:2611.23014,
<https://chenle02.github.io/stratonovich-ham-second-moment/>). The simulations
here illustrate the model. They are not evidence for the book's theorems, which
are long-time statements about the second moment (one motivation for not reading
too much into single samples: such moments can be governed by rare large
values, which one sample is unlikely to show).

## Status

The public repository is a snapshot of this project with a new, short history. The results,
manifests and method note name commits of the development history; [`docs/COMMITS.md`](docs/COMMITS.md)
says what was done at each of them and whether the code that did it is unchanged.

The method, the checks with their numbers, and what is not established are
written up for a reader who has not seen the code in
[`docs/method.pdf`](docs/method.pdf) (source `docs/method.tex`).

`docs/` is also a static website, ready for GitHub Pages (publish the committed `docs/`
folder; the LaTeX build files there are git-ignored and not part of it):
`docs/index.html` is the front page with the pictures and the movies, and
`docs/methodology.html` is the method note as a web page, generated from
`docs/method.tex` by `scripts/build_site.py`.

Several pictures were first made for the slides of a talk (December 2026). Where a manifest or a
script mentions "the deck" or "the slide", it means that use; the slides themselves are not part
of this repository.

## Gallery

Each heat map shows one realisation of the *regularised* equation, the first seed of its run, not
selected; the second-moment plot is a Monte Carlo estimate over 1000 seed groups. Each figure's
manifest in `figures/` records how it was made. The width-comparison percentages are relative L²
differences, with the narrower width as reference. The pictures illustrate the model; they do not test the book's theorems.

<table>
<tr>
<td width="50%"><img src="figures/u1d_gaussian_eps_series.png" alt="One realisation at five Gaussian smoothing widths"><br>
<sub><b>One realisation, five widths</b> (Gaussian, ε = 0.4 to 0.025). At t = 5, over |x| ≤ 10,
the profiles at consecutive widths differ by 23.92%, 7.10%, 3.99% and 1.91%: differences of one sample on one grid,
not a limit.</sub></td>
<td width="50%"><img src="figures/u1d_book_eps_series.png" alt="One realisation under the book's regularisation at five time cutoffs"><br>
<sub><b>The book's time cutoff, five δ</b> (0.1 to 0.00625; spatial variance 0.0025, standard
deviation 0.05). At t = 5, over |x| ≤ 10, the profiles at consecutive cutoffs differ by 26.83%, 40.55%, 6.03% and
46.30%: not monotone over these cutoffs.</sub></td>
</tr>
<tr>
<td><img src="figures/u2d_gaussian.png" alt="The solution in the plane at t = 1, 2, 3"><br>
<sub><b>In the plane</b> (Gaussian, standard deviation 0.1), t = 1, 2, 3 on |x_i| ≤ 4. Against the
same draw at width 0.05, u changes over the square by 6.70%, 4.93% and 5.54% (divided by the norm of
the width-0.05 profile). The times were fixed before the run, with the display to stop at the first one
where this change reaches 10%; all three passed.</sub></td>
<td><img src="figures/skorohod_vs_stratonovich_1d.png" alt="Log-scale second-moment excess for the ordinary and Wick products against time"><br>
<sub><b>Stratonovich against Skorohod</b>: the second-moment excess of the ordinary and the Wick
product of the same Gaussian-smoothed model (standard deviation 0.05), 1000 seed groups of batch A
on the grid h = 0.01, Δt = 0.005, each averaged over |x| ≤ 10, bands of ±2 estimated standard
errors across seed groups. The display stops at the first report time at which either estimated
excess is non-positive or has a relative standard error of at least 5% (fixed in advance); for batch A
that is t = 2.7, so the curves end at t = 2.6; dashed, the
order-two terms. The Wick moment comes from a complex-noise identity, which gives second moments and
the mean, not a Skorohod sample.</sub></td>
</tr>
</table>

## Movies

Each movie shows profiles `x ↦ u(t, x)` on `|x| ≤ 10` as t runs from 0 to 5, on the scale
asinh(u - 1) (linear near the initial value 1, logarithmic far from it), 15 s without sound. The
pictures below are their last frames (t = 5); click one to watch the movies on the
[website](https://chenle02.github.io/stratonovich-wave-simulations/#movies), or open the `.mp4` file in `figures/`.

<table>
<tr>
<td width="50%"><a href="https://chenle02.github.io/stratonovich-wave-simulations/#movies"><img src="figures/u1d_gaussian_eps_series_profile_still.png" alt="Last frame of the movie: the same sample at five Gaussian widths, five nearly coinciding profiles at the three narrowest widths"></a><br>
<sub><b>One sample, five Gaussian widths</b> (ε = 0.4 to 0.025): the run of the five-width series
above, one line per width. The script first recomputes from the run's arrays the differences between
consecutive widths at t = 5 (23.92%, 7.10%, 3.99%, 1.91%) and checks them against the run's manifest.
One sample on one grid, not a limit. <code>figures/u1d_gaussian_eps_series_profile.mp4</code></sub></td>
<td width="50%"><a href="https://chenle02.github.io/stratonovich-wave-simulations/#movies"><img src="figures/u1d_book_eps_series_profile_still.png" alt="Last frame of the movie: one sample under the book's time cutoff at five values of delta, profiles that do not line up"></a><br>
<sub><b>The book's time cutoff, five δ</b> (0.1 to 0.00625; spatial variance 0.0025 fixed): the run
of the time-cutoff series above, checked in the same way (26.83%, 40.55%, 6.03%, 46.30% at t = 5):
not monotone over these cutoffs. That run checked its periodic box for the final-time profile
only, not for every time of the movie. <code>figures/u1d_book_eps_series_profile.mp4</code></sub></td>
</tr>
</table>

The movie `figures/u1d_gaussian_profile.mp4` shows the profile of the first sample of the gallery
(width 0.05) alone; `figures/u1d_book_cutoff_profile.mp4` does the same for the book's cutoff.

## Ground rules

1. **Simulate the construction, and say so.** The book constructs the Stratonovich solution
   by taking its stated regularisation widths to zero. Here we solve equations at positive
   widths, including a separate Gaussian regularisation. Every reported simulation of the
   Riesz-noise model solves the regularised equation at stated widths (below); the time-covariance pictures are evaluated from
   formulas.
2. **Every figure in `figures/` has a manifest** with the fields that apply to it (parameters,
   grid, smoothing width, seeds, the commit that produced it; all but the Wick comparison's
   also list package versions), except
   `small_time_moments_1d.pdf`, whose provenance is in `results/M3_small_time_1d.md`.
3. **No picking.** Each sample-picture run uses one seed, the first of its run, and its
   manifest records that seed.
4. **Checks before pictures**: the solver against exact solutions, the sampled
   noise against its target covariance, matched refinement in space and time, and the
   sensitivity to the smoothing width on a fixed grid, each with numbers in the repository.
5. **No claim beyond what was computed.** A caption states what the picture
   shows and what it does not test.

## The regularised noise: two variants

Each run uses one of two regularisations, named by what they do in **time**
(`--time-reg` in `scripts/m2_figure_1d.py`; `scripts/m2_eps_series_1d.py` and the M4
Skorohod scripts use the Gaussian one, the other one-dimensional scripts the book's):

**Gaussian** (`--time-reg gaussian`; figures `u1d_gaussian*`): the noise is
convolved with Gaussian mollifiers of standard deviation `sigma` in `t` and in
`x`. This is Gaussian in time and space; **it is not the book's
regularisation in time.** Widths are coupled by one Fourier white noise
weighted by the square roots of the spectra at each width; the manifest gives
the error of the implied two-width cross covariance against its continuum
target (the kernel smoothed at the sum of the two mollifier variances).

**The book's** (`--time-reg book`; figures `u1d_book_cutoff*`, `u2d_*` unless
named otherwise), `W_(eps, delta)` of the book, equation
`E:pairing-source-covariance`:

- **time**: the Laplace representation `|u|^(-a) = Gamma(a)^(-1) int_0^inf e^(-lambda|u|) lambda^(a-1) d lambda`
  cut at `lambda = 1/delta`, which gives `kappa_delta(u) = |u|^(-a) P(a, |u|/delta)`
  (`P` the regularised incomplete gamma function). This is a mixture of
  exponential covariances, so the time path is continuous but rough at every
  `delta`;
- **space**: convolution with `p_eps`, the Gaussian density of covariance
  `eps I` (the book's convention), so the spatial covariance is
  `p_(2 eps) * |.|^(-alpha)`.

A run at several widths draws them as one coupled sample that **targets the
book's joint law** `Cov(W_i(s,x), W_j(t,y)) = kappa_(max(delta_i, delta_j))(s-t) (p_(eps_i+eps_j) * |.|^(-alpha))(x-y)`.
In time the sample is built from independent increments (the field at the
largest cutoff plus independent bands between consecutive cutoffs). In space,
the smallest-`eps` sample is convolved further with the heat kernel
(`strwave.noise.coupled_family_1d`, `coupled_family_2d`). The accuracy is that
of the embedding diagnostics of each component and, when the spatial widths
differ, that of the discretised convolution, which the diagnostics do not
measure. `alpha = alpha_0 = 1/2` and the amplitude is 1 throughout.

## Layout

| path | content |
|---|---|
| `strwave/covariance.py` | the regularised kernels (time cutoff `kappa_delta`, heat-smoothed Riesz kernel in d = 1, 2) |
| `strwave/noise.py` | samplers: circulant embedding (exact on the used lags up to the clipping error recorded in each manifest: up to 1.3e-7 of the variance in the figures, at most 3e-11 for the 1-D book-cutoff picture; two-width cross-covariance errors of the Gaussian coupling are recorded separately, up to 2.3e-4 for pairs with width 0.4; smooth continuation beyond the used lags), the coupled families |
| `strwave/wave.py` | leapfrog solvers in d = 1, 2 |
| `strwave/moments.py` | the book's order-two coefficients (`E:riesz-two`) and the same coefficients at finite width, by quadrature |
| `strwave/wick.py` | Wick (Skorohod) second moments through the complex-noise identity, which gives the second moments and the mean of the complex-noise solution (not a Skorohod sample) |
| `strwave/provenance.py` | the commit, and whether `strwave/` or `scripts/` had local changes, read at the start of every simulation run |
| `tests/` | `python3 -m pytest -q tests` (about 5 min) |
| `scripts/` | one script for each set of numbers or figures below |
| `results/` | numbers (JSON) and their summaries (Markdown) |
| `figures/` | figures, each with a `.manifest.json` except `small_time_moments_1d.pdf` (see `results/M3_small_time_1d.md`) |
| `CHANGELOG.md`, `CITATION.cff`, `llms.txt` | releases with their DOIs, citation metadata, a guide for language models |
| `docs/` | the method note (`method.tex`, `method.pdf`) and the website (`index.html`, `methodology.html`, `assets/`, built by `scripts/build_site.py`) |
| `out/` | raw arrays (git-ignored) |

## Rerunning from a clean clone

Python 3.10 with numpy 1.25, scipy 1.9 and matplotlib 3.6; the tests also need pytest and
mpmath. The movies need FFmpeg with the
`libx264` encoder and `ffprobe`; the figures that use the talk's typography (`scripts/deck_fonts.py`)
need the TeX Gyre Heros font to reproduce their lettering (matplotlib falls back to another font
without it).

The times below are those recorded in the run files; the memory figures are peak estimates.
FFT workers: the four one-dimensional figure manifests record 16 in their field
`host_cores_used` (from `--workers` in `m2_figure_1d.py`; fixed at 16 in `m2_eps_series_1d.py`
and `m2_book_series_1d.py`). The other run records give no count; there the script settings
apply: 16 in the other one-dimensional runs, 8 in `covariance_sample_size.py` and `m3_d2.py`,
and in `m1_checks.py` 4 for the joint-covariance check of the coupled family and 16 elsewhere.
Set `OMP_NUM_THREADS` to match.

```sh
python3 -m pytest -q tests                          # solver, sampler, moments
python3 scripts/m1_checks.py                        # results/m1_checks.json, 4 min
python3 scripts/summarize_m1.py                     # results/M1.md
python3 scripts/covariance_sample_size.py           # results/covariance_sample_size.json, 8 min
python3 scripts/delta_convergence_1d.py             # results/delta_convergence_1d.json, 3 min, ~14 GB
python3 scripts/m2_figure_1d.py --time-reg gaussian # figures/u1d_gaussian*, 38 s on 16 FFT workers, ~20 GB
python3 scripts/m2_movie_1d.py --name u1d_gaussian  # figures/u1d_gaussian_profile.mp4
python3 scripts/m2_eps_series_1d.py                # figures/u1d_gaussian_eps_*, the width series of the same sample, 1 min on 16 FFT workers
python3 scripts/m2_eps_series_movie_1d.py --series gaussian  # figures/u1d_gaussian_eps_series_profile*, the movie of that series, under 1 min
python3 scripts/time_kernels.py                    # figures/time_kernel_*, the two time covariances (exact formulas), seconds (estimated, not recorded)
python3 scripts/m2_figure_1d.py --time-reg book     # figures/u1d_book_cutoff*, 2 min 50 s on 16 FFT workers, ~27 GB
python3 scripts/m2_movie_1d.py --name u1d_book_cutoff
python3 scripts/m2_book_series_1d.py               # figures/u1d_book_eps_*, the time-cutoff series (book), 3 min 36 s on 16 FFT workers, ~28 GB;
                                                    # reads figures/u1d_book_cutoff.manifest.json (run settings) and
                                                    # figures/u1d_gaussian_eps_series.manifest.json (colour limits)
python3 scripts/m2_eps_series_movie_1d.py --series book      # figures/u1d_book_eps_series_profile*, its movie, under 1 min
python3 scripts/m3_small_time_1d.py --sigma 0.05 --draws 1000    # results/m3_small_time_1d_sigma0.05.json, 6 min
python3 scripts/m3_small_time_1d.py --sigma 0.025 --draws 400     # 11 min
python3 scripts/m3_plot_small_time_1d.py            # figures/small_time_moments_1d.pdf, results/M3_small_time_1d.md
python3 scripts/m3_d2.py checks                     # results/m3_d2_checks.json, 44 min
python3 scripts/summarize_m3_d2.py                  # results/M3_d2.md
python3 scripts/m3_d2.py figure                     # figures/u2d_book_cutoff*, 5 min 26 s
python3 scripts/m3_d2.py gaussian-pair              # figures/u2d_gaussian*, Gaussian pair with its gate, 24 min
python3 scripts/summarize_covariance_sample_size.py # results/covariance_sample_size.md
python3 scripts/cutoff_grid_check_1d.py             # results/cutoff_grid_check_1d.json, 3 min 50 s, ~25 GB
python3 scripts/delta_convergence_1d.py --seeds 0 1 2 3 4 5 6 7 --deltas 0.2 0.1 0.05 0.025 0.0125 0.00625 0.003125 \
    --dt 0.0003125 --blocked --out delta_scaling_1d_T4.json        # 20 min
python3 scripts/delta_convergence_1d.py --seeds 0 1 2 3 4 5 6 7 --deltas 0.2 0.1 0.05 0.025 0.0125 0.00625 0.003125 \
    --dt 0.0003125 --blocked --T 2 --out delta_scaling_1d_T2.json  # 7 min
python3 scripts/summarize_cutoff_dependence.py      # results/cutoff_dependence.md
python3 scripts/m4_skorohod_1d.py plan              # results/m4_skorohod_1d_plan.json (fixed before the runs)
python3 scripts/m4_skorohod_1d.py batch A           # 25 min
python3 scripts/m4_skorohod_1d.py batch B           # 25 min
python3 scripts/m4_skorohod_1d.py gridcheck         # 21 min
python3 scripts/m4_report_1d.py                     # figures/skorohod_vs_stratonovich_1d*, results/M4_skorohod_1d.md
python3 scripts/m4_sample_assess_1d.py              # results/m4_sample_assess_1d.json (assessment, one outer draw), 7 min
(cd docs && latexmk -pdf method.tex)                # docs/method.pdf
python3 scripts/build_site.py                       # docs/methodology.html, docs/assets/ (needs pandoc)
```

Every simulation run record (the result JSON files of the runs and the figure manifests) gives the
commit it ran at and whether `strwave/` or `scripts/` had local changes (`tree_dirty`); the plan
file `results/m4_skorohod_1d_plan.json` is a design fixed before the runs and records neither. No agreement across thread counts has been
measured, so reruns with a different thread count are not claimed to be
bit-identical.

## AI use

Most of this work was done by Amy, Le Chen's AI research system, under Le Chen's
instructions. Amy is described in the Preface of the book *Stratonovich Waves Driven by
Space-Time Gaussian Noise* ([arXiv:2611.23014](https://arxiv.org/abs/2611.23014), section
"How this book was written"): she is not a single language model but a research
environment, with written rules for how the work is done, a research library, and
interfaces through which a language model can use them. She is model-agnostic: in the
Preface's picture, Le Chen built the car and keeps it up, the models are the fuel, and he
is the driver.

Here the models working within Amy wrote the code and the tests, ran the simulations, drew
the pictures and the movies, and wrote the method note, the website and this README.
Anthropic Claude models did this work; OpenAI GPT-6.2 Sol, run through Codex, reviewed the
documentation against the manifests and run records, and a separate review read the release
candidate before publication. Le Chen drove the work: he chose what to simulate and how to
present it, set and revised the ground rules, decided which results to keep, and authorised
each publication step. The checks and their limits are stated in
[`docs/method.pdf`](docs/method.pdf).

Amy is not an author, because she cannot be held responsible for what she produces; that
responsibility rests with Le Chen, who set up and ran the work and is responsible for what
it reports.

## Citation

Please cite the archived release: Le Chen, *Stratonovich wave simulations*, Zenodo,
[doi:10.5281/zenodo.25214827](https://doi.org/10.5281/zenodo.25214827) (all versions; each
release also has its own version DOI). [`CITATION.cff`](CITATION.cff) holds the same
metadata for GitHub's "Cite this repository" and for reference managers.

## License

MIT License, copyright (c) 2026 Le Chen: see [`LICENSE`](LICENSE).
