"""FDN on real UCI regression data, using Haq's ORIGINAL models and trainer unchanged.  NEW driver (mine).

Models: his IC_FDNet, LP_FDNet, BayesNet, GaussHyperNet, MLPDropoutNet, DeepEnsembleNet(MLPNet), with the
hidden sizes from his single-task __main__ (input_dim = number of features instead of 1).
Training: his SingleTaskTrainer.train (MSE + beta*KL, cosine beta, warmup 200, beta_max 0.01, 400 epochs,
batch 64, MC_train 1; ensembles 40 epochs as in his __main__).  Prediction: his trainer.evaluate, MC 100.

Data: the standard UCI regression benchmark files (Hernandez-Lobato & Adams 2015; Gal & Ghahramani 2016
release, github.com/yaringal/DropoutUncertaintyExps).  X and y standardised with train statistics.

Two split types per seed:
  random : 80/10/10 train/val/test at random (the usual benchmark protocol).
  extrap : rows sorted by the first principal component of X; the top 20% is an out-of-distribution test
           set; the remaining 80% is split 80/10/10 into train / val / in-distribution test.

His models predict with weight uncertainty only (no noise head), so for NLL / coverage every model gets the
same treatment: predictive variance = MC variance + one noise variance s2 fitted by maximum likelihood on
the validation set.  The OOD AUROC uses the MC variance alone (the part that should grow off-support).
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

SRC = "/home/user/campaign/orig/fdn_full"
sys.path.insert(0, SRC)
import torch  # noqa: E402
from training.single_task_trainer import SingleTaskTrainer  # noqa: E402  (his)
from utils.general import set_determinism  # noqa: E402  (his)
from models.fdnet import IC_FDNet, LP_FDNet  # noqa: E402
from models.bayesnet import BayesNet  # noqa: E402
from models.gausshypernet import GaussHyperNet  # noqa: E402
from models.mlpnet import MLPNet  # noqa: E402
from models.mlpdropoutnet import MLPDropoutNet  # noqa: E402
from models.deepensemblenet import DeepEnsembleNet  # noqa: E402
from scipy.stats import norm  # noqa: E402

DATA = Path("/home/user/campaign/data/uci")
MODELS = ["IC_FDNet", "LP_FDNet", "BayesNet", "GaussHyperNet", "MLPDropoutNet", "DeepEnsembleNet"]


def build(name, D):
    if name == "IC_FDNet": return IC_FDNet(input_dim=D, hidden_dim=23, output_dim=1, hyper_hidden_dim=6)
    if name == "LP_FDNet": return LP_FDNet(input_dim=D, hidden_dim=24, output_dim=1, hyper_hidden_dim=5)
    if name == "BayesNet": return BayesNet(input_dim=D, hidden_dim=166, output_dim=1, prior_std=1.0)
    if name == "GaussHyperNet": return GaussHyperNet(input_dim=D, hidden_dim=24, output_dim=1, hyper_hidden_dim=5, latent_dim=9, prior_std=1.0)
    if name == "MLPDropoutNet": return MLPDropoutNet(input_dim=D, hidden_dim=333, output_dim=1, dropout_rate=0.1)
    if name == "DeepEnsembleNet":
        return DeepEnsembleNet(network_class=MLPNet, num_models=10, seed_list=list(range(10)), input_dim=D,
                               hidden_dim=33, output_dim=1, dropout_rate=0.1)
    raise ValueError(name)


def load(ds):
    a = np.loadtxt(DATA / ds / "data.txt")
    f = np.loadtxt(DATA / ds / "index_features.txt").astype(int)
    t = int(np.loadtxt(DATA / ds / "index_target.txt"))
    return a[:, f], a[:, t]


def splits(X, y, kind, seed):
    rng = np.random.RandomState(seed)
    n = len(y)
    if kind == "random":
        p = rng.permutation(n); a, b = int(.8 * n), int(.9 * n)
        return dict(tr=p[:a], va=p[a:b], te=p[b:])
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    pc = Z @ np.linalg.svd(Z, full_matrices=False)[2][0]
    order = np.argsort(pc); cut = int(.8 * n)
    ind, ood = order[:cut], order[cut:]
    p = rng.permutation(ind); a, b = int(.8 * len(p)), int(.9 * len(p))
    return dict(tr=p[:a], va=p[a:b], te=p[b:], ood=ood)


def auroc(s_in, s_out):
    s = np.concatenate([s_in, s_out]); lab = np.r_[np.zeros(len(s_in)), np.ones(len(s_out))]
    r = s.argsort().argsort() + 1.0
    return float((r[lab == 1].sum() - len(s_out) * (len(s_out) + 1) / 2) / (len(s_in) * len(s_out)))


def gauss_metrics(mu, var, y):
    sd = np.sqrt(var)
    nll = float(np.mean(0.5 * np.log(2 * np.pi * var) + (y - mu) ** 2 / (2 * var)))
    z = (y - mu) / sd
    crps = float(np.mean(sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))
    cov90 = float(np.mean(np.abs(z) <= 1.645))
    return nll, crps, cov90


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--kind", choices=["random", "extrap"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--out", default="/home/user/r3/fdn/results/uci")
    ap.add_argument("--min-updates", type=int, default=0,
                    help="raise epochs so every model gets at least this many gradient steps (ensembles: same per member / 10, as in his 400 vs 40)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    X, y = load(a.ds)
    S = splits(X, y, a.kind, a.seed)
    xm, xs = X[S["tr"]].mean(0), X[S["tr"]].std(0) + 1e-12
    ym, ys = y[S["tr"]].mean(), y[S["tr"]].std()
    T = lambda idx: (torch.tensor((X[idx] - xm) / xs), torch.tensor(((y[idx] - ym) / ys)[:, None]))  # noqa: E731
    out_dir = Path(a.out) / a.ds / a.kind / f"seed_{a.seed}"; out_dir.mkdir(parents=True, exist_ok=True)
    for name in a.models.split(","):
        f = out_dir / f"{name}.json"
        if f.exists():
            continue
        t0 = time.time()
        set_determinism(seed=a.seed)
        model = build(name, X.shape[1])
        tr = SingleTaskTrainer(model, checkpoint_path=None)
        xtr, ytr = T(S["tr"])
        nb = int(np.ceil(len(S["tr"]) / 64))
        base = max(a.epochs, int(np.ceil(a.min_updates / nb))) if a.min_updates else a.epochs
        ep = max(40, base // 10) if name == "DeepEnsembleNet" else base
        tr.train(x_train=xtr, y_train=ytr, epochs=ep, val_data=(None, None, None), print_every=10 ** 9,
                 batch_size=64, MC=1, beta_param_dict={"beta_scheduler": "cosine", "warmup_epochs": 200, "beta_max": 0.01})
        res = dict(ds=a.ds, kind=a.kind, seed=a.seed, model=name, epochs=ep,
                   params=int(sum(p.numel() for p in model.parameters())))
        pred = {}
        for part in [k for k in ("va", "te", "ood") if k in S]:
            xp, yp = T(S[part])
            P = tr.evaluate(x=xp, MC=100).reshape(-1, len(S[part]))  # (MC or E, N)
            pred[part] = (P.mean(0), P.var(0), yp.numpy().ravel())
        mu, v, yv = pred["va"]
        r2 = (yv - mu) ** 2
        s2 = float(max(np.mean(r2 - v), 1e-6))  # ML-ish additive noise: E[(y-mu)^2] = v + s2
        grid = s2 * np.logspace(-1, 1, 81)
        s2 = float(grid[np.argmin([np.mean(0.5 * np.log(2 * np.pi * (v + g)) + r2 / (2 * (v + g))) for g in grid])])
        res["noise_var_std_units"] = s2
        for part in [k for k in ("te", "ood") if k in pred]:
            mu, v, yt = pred[part]
            nll, crps, cov = gauss_metrics(mu, v + s2, yt)
            res[f"{part}_rmse"] = float(np.sqrt(np.mean((mu - yt) ** 2)) * ys)
            res[f"{part}_nll"] = nll + float(np.log(ys))  # raw-unit NLL
            res[f"{part}_crps"] = crps * ys
            res[f"{part}_cov90"] = cov
            res[f"{part}_epi_var_med"] = float(np.median(v))
            res[f"{part}_cov90_epi_only"] = float(np.mean(np.abs(yt - mu) <= 1.645 * np.sqrt(v + 1e-12)))
        if "ood" in pred:
            res["auroc_epi_var"] = auroc(pred["te"][1], pred["ood"][1])
        res["wall_s"] = time.time() - t0
        f.write_text(json.dumps(res, indent=2))
        print("[uci]", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)


if __name__ == "__main__":
    main()
