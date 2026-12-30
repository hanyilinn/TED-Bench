# Dataset-level leaderboard agreement

Each dataset has equal weight. Rank 1 is best, with average ranks for ties. ASR lacks sleep and its means span four datasets. Friedman uses only methods present on all five datasets and reports the asymptotic chi-square p-value. Kendall τ-b compares best-first orderings of all available methods, including ASR where applicable.

CGR uses the published dataset means, 100 × gain / (clean_pct − noisy_pct). The composite sensitivity substitutes comp_gain_pp in the numerator and uses the same single-artifact reference gap from the summary CSV.

## main · P1 · gain_pp

Friedman χ²(16) = 47.56057, p = 5.5666e-05 (17 methods, 5 datasets).

- avg_rank vs mean_cgr_pct, τ-b = 0.92414, p = 1.0705e-07
- avg_rank vs mean_gain_pp, τ-b = 0.85813, p = 8.0261e-07
- mean_cgr_pct vs mean_gain_pp, τ-b = 0.85621, p = 5.2884e-09

## main · P2 · gain_pp

Friedman χ²(16) = 35.82745, p = 0.0030574 (17 methods, 5 datasets).

- avg_rank vs mean_cgr_pct, τ-b = 0.83732, p = 1.6695e-06
- avg_rank vs mean_gain_pp, τ-b = 0.66006, p = 0.00016585
- mean_cgr_pct vs mean_gain_pp, τ-b = 0.77377, p = 7.721e-06

## track1_zs_snr10 · P1 · gain_pp

Friedman χ²(13) = 51.51429, p = 1.6356e-06 (14 methods, 5 datasets).

- avg_rank vs mean_cgr_pct, τ-b = 0.94450, p = 3.0515e-06
- avg_rank vs mean_gain_pp, τ-b = 0.87783, p = 1.4387e-05
- mean_cgr_pct vs mean_gain_pp, τ-b = 0.93407, p = 1.2503e-08

## main · P1 · comp_gain_pp

Friedman χ²(16) = 44.18730, p = 0.00018473 (17 methods, 5 datasets).

- avg_rank vs mean_cgr_pct, τ-b = 0.87133, p = 5.4246e-07
- avg_rank vs mean_gain_pp, τ-b = 0.83172, p = 1.7279e-06
- mean_cgr_pct vs mean_gain_pp, τ-b = 0.88235, p = 8.2824e-10
