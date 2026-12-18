"""Per model and seed: in-distribution fit (|x|<=1) MSE and NLL, and OOD AUROC of predictive variance,
from the saved analysis arrays of run_orig.py runs. Compares paper-form sine (sinefix) with the
Dec 17 runs of his original sine where a seed overlaps."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
MODELS = ["IC_FDNet", "LP_FDNet", "BayesNet", "GaussHyperNet", "MLPDropoutNet", "DeepEnsembleNet"]
def auroc(s, l):
    r = rankdata(s); n1 = l.sum(); n0 = len(l) - n1; return float((r[l == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
out = {}
for sd in map(Path, sys.argv[1:]):
    for m in MODELS:
        a = sd / m / "analysis"
        if not (a / "var.npy").exists(): continue
        d = np.load(a / "data.npz"); x = d["x_test"].ravel(); y = d["y_test"].ravel()
        var = np.load(a / "var.npy").ravel(); mu = np.load(a / "mean.npy").ravel()
        idm = np.abs(x) <= 1
        mse_id = float(np.mean((mu[idm] - y[idm]) ** 2)); vy = float(np.var(y[idm]))
        out.setdefault(sd.name, {})[m] = dict(mse_id=mse_id, r2_id=1 - mse_id / vy, auroc_ood=auroc(var, (~idm).astype(int)))
for s, r in out.items():
    print(s, "  ".join(f"{m}: R2 {v['r2_id']:.3f} AUROC {v['auroc_ood']:.2f}" for m, v in r.items()))
json.dump(out, open("fit_eval_" + "_".join(Path(p).parent.name + Path(p).name for p in sys.argv[1:]) [:60] + ".json", "w"), indent=1)
