"""Aggregate uci_fdn.py results: mean over seeds per dataset, split kind and model."""
import json, sys
from pathlib import Path
import numpy as np
import sys
TAG = sys.argv[1] if len(sys.argv) > 1 else "uci"
R = Path(f"/home/user/r3/fdn/results/{TAG}")
MODELS = ["IC_FDNet", "LP_FDNet", "BayesNet", "GaussHyperNet", "MLPDropoutNet", "DeepEnsembleNet"]
out = {}
for ds in sorted(p.name for p in R.iterdir()):
    for kind in ("random", "extrap"):
        rows = {}
        for m in MODELS:
            fs = sorted((R / ds / kind).glob(f"seed_*/{m}.json")) if (R / ds / kind).exists() else []
            if not fs: continue
            js = [json.loads(f.read_text()) for f in fs]
            keys = [k for k in js[0] if k.startswith(("te_", "ood_", "auroc"))]
            rows[m] = {k: float(np.mean([j[k] for j in js])) for k in keys}; rows[m]["n"] = len(js)
        if not rows: continue
        out[f"{ds}/{kind}"] = rows
        print(f"\n{ds} [{kind}]")
        if kind == "random":
            print(f"{'model':16s} n  RMSE     NLL     CRPS    cov90  cov90(no noise)")
            for m, r in rows.items():
                print(f"{m:16s} {r['n']}  {r['te_rmse']:7.3f}  {r['te_nll']:6.3f}  {r['te_crps']:6.3f}  {r['te_cov90']:.2f}   {r['te_cov90_epi_only']:.2f}")
        else:
            print(f"{'model':16s} n  RMSE in/out      NLL in/out       cov90 in/out  epi-var ratio out/in  AUROC")
            for m, r in rows.items():
                print(f"{m:16s} {r['n']}  {r['te_rmse']:6.2f}/{r['ood_rmse']:6.2f}  {r['te_nll']:6.2f}/{r['ood_nll']:6.2f}  {r['te_cov90']:.2f}/{r['ood_cov90']:.2f}     {r['ood_epi_var_med']/max(r['te_epi_var_med'],1e-12):7.2f}        {r['auroc_epi_var']:.2f}")
Path(f"/home/user/r3/fdn/{TAG}_summary.json").write_text(json.dumps(out, indent=2))
