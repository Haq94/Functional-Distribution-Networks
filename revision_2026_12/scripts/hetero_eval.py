"""Heteroscedastic FDN check (runs made with run_orig.py --hetero, Haq's trainer/configs unchanged).
Task: y = sin(3x) + sigma(x) eps, sigma(x) = 0.05 + 0.45*(clip(x,-1,1)+1)/2, train x in [-1,1].
On the in-support part of the test grid (|x|<=1) we ask whether the predicted std tracks sigma(x):
  Spearman(std, sigma), ratio median(std)/median(sigma), slope of std vs sigma,
  90% interval coverage (Gaussian, mu +- 1.645 std) against noisy y, Gaussian NLL,
  MSE of mu against the noise-free sin(3x).
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
MODELS = ["IC_FDNet", "LP_FDNet", "BayesNet", "GaussHyperNet", "MLPDropoutNet", "DeepEnsembleNet"]
sig = lambda x: 0.05 + 0.45 * (np.clip(x, -1, 1) + 1) / 2
rows = {}
for sd in sys.argv[1:]:
    sd = Path(sd)
    for m in MODELS:
        a = sd / m / "analysis"
        if not (a / "var.npy").exists(): continue
        d = np.load(a / "data.npz"); x = d["x_test"].ravel(); y = d["y_test"].ravel()
        var = np.load(a / "var.npy").ravel(); mu = np.load(a / "mean.npy").ravel(); sd_ = np.sqrt(np.maximum(var, 1e-12))
        idm = np.abs(x) <= 1.0; s = sig(x[idm]); f = np.sin(3 * x[idm])
        r = dict(spearman_std_sigma=float(spearmanr(sd_[idm], s)[0]),
                 std_med=float(np.median(sd_[idm])), sigma_med=float(np.median(s)),
                 slope=float(np.polyfit(s, sd_[idm], 1)[0]),
                 cov90=float((np.abs(y[idm] - mu[idm]) <= 1.645 * sd_[idm]).mean()),
                 nll=float(np.mean(0.5 * np.log(2 * np.pi * sd_[idm] ** 2) + (y[idm] - mu[idm]) ** 2 / (2 * sd_[idm] ** 2))),
                 mse_clean=float(np.mean((mu[idm] - f) ** 2)),
                 noisy_test=bool(np.std(y[idm] - f) > 0.05))
        rows.setdefault(m, {})[sd.name] = r
print(f"{'model':16s} n  rho(std,sigma)  med std / med sigma  slope   cov90   NLL     MSE(clean)")
for m, by in rows.items():
    g = lambda k: np.median([v[k] for v in by.values()])
    print(f"{m:16s} {len(by)}  {g('spearman_std_sigma'):+.2f}           {g('std_med'):.3f} / {g('sigma_med'):.3f}     {g('slope'):+.3f}  {g('cov90'):.2f}  {g('nll'):7.2f}  {g('mse_clean'):.4f}")
print("seeds:", sorted({s for by in rows.values() for s in by}), " test y noisy:", {m: list(by.values())[0]['noisy_test'] for m, by in rows.items()})
Path("hetero_eval.json").write_text(json.dumps(rows, indent=2))
