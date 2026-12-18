# FDN revision experiments (Dec 2026)

Added on a separate branch. The original trainer, configs and models are
unchanged; `scripts/run_orig.py` calls them with optional flags. CPU only.
Scripts use absolute paths from the machine they ran on.

## 1. Sine generator fix (`run_orig.py --sinefix`)

In the original sample_function the sine branch is amp*sin(2*pi*freq*x), which
at the sampled frequencies is far too oscillatory for every model (in-range R^2
about 0 to 0.4 for all methods). `--sinefix` keeps the same RNG calls in the same
order and uses amp*sin(freq*x); seed 25 then gives 1.54 sin(2.39x), the example
in the paper. Seeds 25, 7, 8, 2 (all sines), data seed 7. Median over 4 seeds:

| Model | in-range R^2 | CRPS | OOD AUROC of variance |
|---|---|---|---|
| IC-FDN | 0.988 [0.954, 0.989] | 0.090 | 0.98 [0.88, 0.98] |
| LP-FDN | 0.992 [0.953, 0.993] | 0.091 | 0.94 [0.76, 1.00] |
| BayesNet | 0.970 | 0.125 | 1.00 |
| GaussHyperNet | 0.928 [0.624, 0.946] | 0.186 | 1.00 |
| MLP + dropout | 1.000 | 0.015 | 1.00 |
| Deep ensemble | 0.920 | 0.186 | 1.00 |

Files: `results/r3/sinefix_summary.txt`, `results/r3/fit_eval_*.json`.

## 2. Heteroscedastic noise (`run_orig.py --hetero`)

y = sin(3x) + sigma(x) eps with sigma rising linearly from 0.05 to 0.5 over
x in [-1, 1]. Seeds 7, 8, 9, 24, 25, 26 (median over 6, in-range test points):

| Model | Spearman(pred std, sigma) | 90% interval coverage |
|---|---|---|
| IC-FDN | +0.62 (per seed 0.00 to 0.97) | 0.92 |
| LP-FDN | +0.47 (per seed -0.48 to 0.70) | 0.91 |
| BayesNet | -0.07 | 0.54 |
| GaussHyperNet | -0.01 | 0.73 |
| MLP + dropout | +0.07 | 0.36 |
| Deep ensemble | +0.03 | 0.13 |

The FDNs are the only models with close-to-nominal coverage on every seed
(0.85 to 0.97). Tracking of the noise shape is clear on 4 of 6 seeds for IC-FDN
and weaker for LP-FDN. Files: `results/r3/hetero6_summary.txt`,
`results/r3/hetero_eval.json`, `results/dec17/`.
