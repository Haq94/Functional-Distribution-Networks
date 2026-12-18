"""Writes rev_tables_fdn_v2.tex from ood_eval_all.json and hetero_eval.json (every number read from saved runs)."""
import json, sys
import numpy as np
out = sys.argv[1]
O = json.load(open("ood_eval_all.json")); H = json.load(open("hetero_eval.json"))
N = {"IC_FDNet": "IC-FDN", "LP_FDNet": "LP-FDN", "BayesNet": "BayesNet", "GaussHyperNet": "Gauss.\\ hypernet",
     "MLPDropoutNet": "MC dropout", "DeepEnsembleNet": "Deep ensemble"}
fn = {}
for m, by in O.items():
    for s, r in by.items(): fn[s] = r["fn"]
ORDER = ["seed_7", "seed_8", "seed_9", "seed_26", "seed_1"]; seeds = [s for s in ORDER if s in fn]
def g(x, p=2):
    if abs(x) >= 1e4: return f"{x:.1e}".replace("e+0", "e").replace("e+", "e")
    return f"{x:.{p}f}"
L = []
for s in seeds:
    L += [r"\begin{table}[H]", r"\centering", r"\small",
          r"\caption{Authors' pipeline, seed " + s.split("_")[1] + r": " + fn[s].replace("amp=", "$A{=}$").replace("freq=", "$f{=}$")
          + r". ID: test points with $|x|\le1$ (training range); near-OOD: $1<|x|\le2$; OOD: $|x|>1$. AUROC: how well the predictive variance separates the region from ID points. "
            r"Median $|\mu|$ on OOD is the typical size of the extrapolated prediction.}",
          r"\label{tab:rev2-fdn-" + s + "}", r"\begin{tabular}{lcccccc}", r"\toprule",
          r"Model & ID corr$(\mu,y)$ & ID MSE & near-OOD AUROC & near-OOD MSE & OOD AUROC & median $|\mu|$ OOD \\", r"\midrule"]
    for m in N:
        if s in O.get(m, {}):
            r = O[m][s]
            L.append(f"{N[m]} & {r['id_corr']:.2f} & {g(r['mse_id'],3)} & {r['auroc_near']:.3f} & {g(r['mse_near'])} & {r['auroc']:.3f} & {g(r['med_abs_mu_ood'])} \\\\")
    L += [r"\midrule", f"Target & -- & -- & -- & -- & -- & {g(list(O['IC_FDNet'][s].values())[0] if False else O['IC_FDNet'][s]['med_abs_y_ood'])} \\\\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
hs = sorted({s for by in H.values() for s in by}, key=lambda s: int(s.split("_")[1]))
L += [r"\begin{table}[H]", r"\centering", r"\small",
      r"\caption{Heteroscedastic task $y=\sin(3x)+\sigma(x)\varepsilon$, $\sigma$ rising linearly from 0.05 to 0.50 across the training range, authors' pipeline and settings, "
      + f"{len(hs)} training seeds (" + ", ".join(s.split('_')[1] for s in hs) + r"); median over seeds. All quantities on ID test points ($|x|\le1$). "
        r"$\rho$: Spearman correlation between predicted standard deviation and true $\sigma(x)$. Coverage of the central 90\% Gaussian interval and Gaussian NLL are against the noisy targets; "
        r"MSE is of the predictive mean against the noise-free $\sin(3x)$. The median true $\sigma$ is 0.275.}",
      r"\label{tab:rev2-fdn-hetero}", r"\begin{tabular}{lccccc}", r"\toprule",
      r"Model & $\rho(\hat\sigma,\sigma)$ & median $\hat\sigma$ & 90\% coverage & NLL & MSE vs $\sin(3x)$ \\", r"\midrule"]
for m in N:
    if m in H:
        v = lambda k: float(np.median([r[k] for r in H[m].values()]))
        L.append(f"{N[m]} & ${v('spearman_std_sigma'):+.2f}$ & {v('std_med'):.3f} & {v('cov90'):.2f} & {v('nll'):.2f} & {v('mse_clean'):.4f} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(out, "w").write("\n".join(L) + "\n"); print("wrote", out, seeds, hs)
