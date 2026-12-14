# Dependence of one sample on the regularisation width

A record of what was computed. The book's regularisation cuts the Laplace frequencies of the time covariance at 1/delta; the Gaussian variant convolves with Gaussians in t and x. All differences are relative L2 norms of u over the shown window, between two widths of ONE coupled noise realisation; 'narrower reference' divides by the profile at the smaller width, 'wider reference' by the other one.

## 1. The two 1-D pictures (seed 0, |x| <= 10, T = 5)

| variant | widths | change at T (narrower ref) | (wider ref) | last t below 10% (narrower ref) | (wider ref) | max over t (narrower ref) |
|---|---|---|---|---|---|---|
| Gaussian, sigma in t and x | 0.05 vs 0.4 | 29.00% | 37.73% | 0.2175 | 0.22 | 30.15% |
| Gaussian, sigma in t and x | 0.05 vs 0.025 | 1.91% | 1.89% | never crosses | never crosses | 3.85% |
| Gaussian, sigma in t and x | 0.4 vs 0.025 | 28.99% | 37.39% | 0.205 | 0.2075 | 31.91% |

| book, time cutoff delta, eps = 0.05^2 | 0.00625 vs 0.05 | 44.51% | 66.65% | 0.338 | 0.3315 | 61.00% |
| book, time cutoff delta, eps = 0.05^2 | 0.00625 vs 0.0125 | 30.64% | 43.51% | 0.6965 | 0.656 | 36.63% |
| book, time cutoff delta, eps = 0.05^2 | 0.05 vs 0.0125 | 28.08% | 29.61% | 0.389 | 0.3895 | 45.28% |

Commits recorded in the released manifests: u1d_gaussian `37310f895624`, u1d_book_cutoff `8ee1cbb56202`.

## 2. Scaling in the time cutoff (d = 1, book's regularisation)

### T = 4, |x| <= 4, eps = 0.0025, dx = 0.01, dt = 0.0003125, seeds [0, 1, 2, 3, 4, 5, 6, 7] (commit `8ee1cbb56202`, tree dirty False)

Relative L2 change of u(T) when delta halves (narrower reference / wider reference):

| seed | 0.2 -> 0.1 | 0.1 -> 0.05 | 0.05 -> 0.025 | 0.025 -> 0.0125 | 0.0125 -> 0.00625 | 0.00625 -> 0.003125 |
|---|---|---|---|---|---|---|
| 0 | 137.5% / 60.1% | 27.4% / 31.2% | 35.0% / 27.3% | 23.9% / 20.6% | 34.9% / 26.2% | 153.4% / 64.5% |
| 1 | 13.1% / 15.0% | 79.0% / 44.4% | 41.7% / 70.2% | 16.4% / 19.5% | 60.6% / 37.8% | 29.9% / 42.6% |
| 2 | 64.9% / 147.7% | 44.2% / 53.6% | 41.8% / 63.4% | 43.0% / 32.0% | 78.8% / 46.0% | 29.2% / 38.0% |
| 3 | 188.5% / 65.9% | 53.1% / 111.0% | 11.6% / 12.1% | 57.0% / 37.3% | 17.0% / 14.8% | 42.2% / 29.8% |
| 4 | 57.0% / 95.9% | 81.5% / 266.9% | 311.9% / 84.7% | 64.5% / 66.6% | 39.1% / 41.0% | 19.7% / 21.5% |
| 5 | 320.1% / 125.1% | 119.7% / 410.7% | 178.9% / 74.3% | 79.3% / 77.0% | 92.3% / 95.9% | 150.1% / 127.8% |
| 6 | 15.2% / 13.7% | 26.9% / 21.4% | 40.1% / 65.8% | 35.4% / 54.6% | 18.2% / 21.9% | 9.9% / 9.6% |
| 7 | 93.1% / 71.7% | 44.0% / 73.9% | 54.0% / 116.6% | 25.3% / 33.6% | 18.2% / 18.4% | 8.8% / 8.8% |

Exponent p in |u_delta - u_(delta/2)| ~ delta^p from consecutive halvings (absolute L2 differences; mean over seeds +- s.e.):

| halvings | 0.2/0.1 vs 0.1/0.05 | 0.1/0.05 vs 0.05/0.025 | 0.05/0.025 vs 0.025/0.0125 | 0.025/0.0125 vs 0.0125/0.00625 | 0.0125/0.00625 vs 0.00625/0.003125 |
|---|---|---|---|---|---|
| p (mean +- s.e.) | -0.16 +- 0.49 | -0.03 +- 0.40 | 0.53 +- 0.41 | 0.25 +- 0.33 | 0.28 +- 0.30 |
| slope of the geometric mean over seeds of the positive differences | -0.16 | -0.03 | 0.53 | 0.25 | 0.28 |
| p, least-squares slope per seed over all halvings (mean +- s.e. over 8 seeds) | 0.203 +- 0.093 |
| p, least-squares slope per seed over halvings from delta = 0.05 (mean +- s.e. over 8 seeds) | 0.344 +- 0.153 |

### T = 2, |x| <= 4, eps = 0.0025, dx = 0.01, dt = 0.0003125, seeds [0, 1, 2, 3, 4, 5, 6, 7] (commit `8ee1cbb56202`, tree dirty False)

Relative L2 change of u(T) when delta halves (narrower reference / wider reference):

| seed | 0.2 -> 0.1 | 0.1 -> 0.05 | 0.05 -> 0.025 | 0.025 -> 0.0125 | 0.0125 -> 0.00625 | 0.00625 -> 0.003125 |
|---|---|---|---|---|---|---|
| 0 | 22.3% / 25.1% | 26.6% / 34.5% | 31.8% / 24.3% | 20.7% / 25.4% | 18.2% / 16.4% | 8.8% / 9.0% |
| 1 | 71.9% / 114.8% | 22.1% / 26.9% | 106.2% / 52.8% | 29.6% / 34.9% | 25.4% / 33.4% | 38.4% / 28.1% |
| 2 | 85.8% / 97.6% | 39.2% / 35.7% | 26.5% / 28.5% | 15.6% / 14.4% | 26.6% / 29.9% | 17.0% / 18.9% |
| 3 | 216.6% / 77.5% | 47.5% / 76.5% | 23.2% / 24.7% | 26.5% / 22.4% | 40.0% / 41.2% | 29.9% / 25.9% |
| 4 | 48.1% / 59.0% | 79.4% / 48.2% | 52.4% / 48.2% | 50.5% / 63.4% | 21.8% / 23.0% | 13.9% / 14.1% |
| 5 | 66.1% / 173.9% | 64.3% / 41.7% | 86.7% / 77.2% | 86.7% / 50.8% | 82.9% / 74.9% | 27.2% / 33.4% |
| 6 | 44.1% / 54.0% | 54.2% / 39.5% | 47.7% / 43.6% | 36.5% / 48.6% | 27.2% / 31.7% | 29.5% / 24.4% |
| 7 | 44.8% / 59.5% | 44.7% / 44.6% | 33.5% / 41.9% | 38.7% / 33.7% | 18.8% / 21.5% | 17.7% / 20.8% |

Exponent p in |u_delta - u_(delta/2)| ~ delta^p from consecutive halvings (absolute L2 differences; mean over seeds +- s.e.):

| halvings | 0.2/0.1 vs 0.1/0.05 | 0.1/0.05 vs 0.05/0.025 | 0.05/0.025 vs 0.025/0.0125 | 0.025/0.0125 vs 0.0125/0.00625 | 0.0125/0.00625 vs 0.00625/0.003125 |
|---|---|---|---|---|---|
| p (mean +- s.e.) | 0.55 +- 0.28 | 0.14 +- 0.24 | 0.41 +- 0.22 | 0.12 +- 0.25 | 0.49 +- 0.18 |
| slope of the geometric mean over seeds of the positive differences | 0.55 | 0.14 | 0.41 | 0.12 | 0.49 |
| p, least-squares slope per seed over all halvings (mean +- s.e. over 8 seeds) | 0.316 +- 0.041 |
| p, least-squares slope per seed over halvings from delta = 0.05 (mean +- s.e. over 8 seeds) | 0.322 +- 0.096 |

A heuristic reading, for comparison only: the cutoff removes the exponentials with lambda > 1/delta, each with a flat spectrum below lambda, so it changes the LOW frequencies of the noise by order delta^(1 - alpha_0) in variance, and the solution would move like delta^((1 - alpha_0)/2) = delta^(1/4), i.e. p = 0.25 (factor 0.84 per halving). The fitted slopes over the tested cutoffs (least-squares slope per seed, mean +- s.e. over 8 seeds) are 0.316 +- 0.041 at T = 2 and 0.203 +- 0.093 at T = 4 over all halvings, and 0.322 +- 0.096 and 0.344 +- 0.153 over the halvings from delta = 0.05. They summarise absolute differences over the tested widths; they are compatible with 1/4 over that range, do not establish a rate, do not exclude any limiting exponent, and say nothing about the existence or failure of a width-zero limit.

## 3. Is it the grid? Matched checks (d = 1, seed 0, delta 0.0125 vs 0.00625)

same seed and parameters as figures/u1d_book_cutoff*, not the same noise realisation (the embedding sizes depend on the grid). Fine grid dx = 0.005, dt = 0.00025; commit `8ee1cbb56202`, tree dirty False. The cutoff sensitivity persists across the tested grids (the table below: dt halved alone, dx halved alone, both); four grids of one seed, not a bound against the continuum.

| grid | cutoff change at T (narrower ref) | (wider ref) | last t below 10% (narrower ref) |
|---|---|---|---|
| fine | 35.09% | 33.84% | 1.95 |
| dt doubled | 35.02% | 33.86% | 1.935 |
| dx doubled | 35.07% | 33.82% | 1.95 |
| both doubled | 35.00% | 33.84% | 1.935 |

Change of u(T) between grids at fixed cutoff (relative L2, reference: fine grid):

| delta | dt doubled | dx doubled | both doubled |
|---|---|---|---|
| 0.0125 | 0.64% | 0.09% | 0.64% |
| 0.00625 | 0.66% | 0.10% | 0.67% |

## 4. d = 2

Book's regularisation (results/M3_d2.md, d): T = 1.5, |x_i| <= 1.5, dx = 0.01 (a smaller window than the picture):

| seed | widths | change at T |
|---|---|---|
| 0 | 0.2 vs 0.1 | 48.30% |
| 0 | 0.1 vs 0.05 | 20.73% |
| 1 | 0.2 vs 0.1 | 86.68% |
| 1 | 0.1 vs 0.05 | 43.68% |

Gaussian variant (figures/u2d_gaussian.manifest.json; seed 0; widths 0.1 vs 0.05; |x_i| <= 4; narrower reference): 6.70% at t = 1, 4.93% at t = 2, 5.54% at t = 3.
