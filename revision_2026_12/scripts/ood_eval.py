"""Analysis of Haq's saved FDN test arrays (no retraining).
Per model and seed, on the 2001-point test grid over [-10,10] (training data in [-1,1]):
  - OOD-detection AUROC of predictive variance (|x|>1 positive vs |x|<=1 negative)
  - Spearman rho(var, squared error) on the OOD part
  - median |mean| on OOD (size of the extrapolated prediction) vs median |y|
  - OOD MSE, and OOD MSE of a 'fallback' predictor that outputs the training mean of y when
    var exceeds the 99th percentile of ID variance (what a deployed abstain/fallback rule would do)
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr

MODELS = ["IC_FDNet", "LP_FDNet", "BayesNet", "GaussHyperNet", "MLPDropoutNet", "DeepEnsembleNet"]

def auroc(score, label):
    r = rankdata(score); n1 = label.sum(); n0 = len(label) - n1
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

rows = {}
for sd in sys.argv[1:]:
    sd = Path(sd); seed = sd.name
    for m in MODELS:
        a = sd / m / "analysis"
        if not (a / "var.npy").exists(): continue
        d = np.load(a / "data.npz"); x = d["x_test"].ravel(); y = d["y_test"].ravel()
        var = np.load(a / "var.npy"); mu = np.load(a / "mean.npy"); se = (mu - y) ** 2
        ood = np.abs(x) > 1.0
        thr = np.quantile(var[~ood], 0.99); ytr = float(d["y_train"].mean())
        fb = np.where(var > thr, ytr, mu)
        near = (np.abs(x) > 1.0) & (np.abs(x) <= 2.0); sel = near | ~ood
        r = dict(auroc=auroc(var, ood.astype(int)), auroc_near=auroc(var[sel], near[sel].astype(int)),
                 mse_near=float(se[near].mean()), id_corr=float(np.corrcoef(mu[~ood], y[~ood])[0, 1]), rho_ood=float(spearmanr(var[ood], se[ood])[0]),
                 med_abs_mu_ood=float(np.median(np.abs(mu[ood]))), med_abs_y_ood=float(np.median(np.abs(y[ood]))),
                 mse_id=float(se[~ood].mean()), mse_ood=float(se[ood].mean()), mse_ood_median=float(np.median(se[ood])),
                 mse_ood_fallback=float(((fb - y) ** 2)[ood].mean()), frac_flagged_ood=float((var[ood] > thr).mean()))
        rows.setdefault(m, {})[seed] = r
        r["fn"] = json.loads((sd / m / "summary.json").read_text()).get("desc", "")
print(f"{'model':16s} n  ID_corr AUROC_near MSE_near AUROC   rho_ood  med|mu|ood  MSE_id  MSE_ood(median)  MSE_ood_fallback  flagged")
for m, by in rows.items():
    g = lambda k: np.median([v[k] for v in by.values()])
    print(f"{m:16s} {len(by)}  {g('id_corr'):.2f}   {g('auroc_near'):.3f}   {g('mse_near'):8.2f}  {g('auroc'):.3f}  {g('rho_ood'):.3f}  {g('med_abs_mu_ood'):9.2f}  {g('mse_id'):6.2f}  {g('mse_ood_median'):10.2f}  {g('mse_ood_fallback'):12.2f}  {g('frac_flagged_ood'):.2f}")
Path("ood_eval.json").write_text(json.dumps(rows, indent=2))
