"""Run Haq's ORIGINAL FDN single-task pipeline unmodified.

Settings are copied verbatim from experiments/single_task_experiment.py __main__ (cosine beta,
warmup 200, beta_max 0.01, epochs 400, ensemble_epochs 40, MC 1/100/100, n_train 1024,
MSE-on-interp checkpoint, data split seeded by seeds[0]).  Only the model list, seed list
and save path are taken from the command line.  Note: in his code the seed picks BOTH the
target function (data/toy_functions.sample_function) and the model initialisation.
"""
import argparse, os, sys
SRC = "/home/user/campaign/orig/fdn_full"
sys.path.insert(0, SRC)
OUT_CWD = os.getcwd()
os.chdir(SRC)  # his plots module loads utils/plots/iclr.mplstyle by relative path
import experiments.single_task_experiment as STE  # noqa: E402
from experiments.single_task_experiment import SingleTaskExperiment  # noqa: E402
import numpy as np  # noqa: E402


def _sigma(x):
    return 0.05 + 0.45 * (np.clip(x, -1, 1) + 1) / 2


def hetero_function(seed=None):
    """--hetero: his benchmark is noise-free (y = f(x)); this swaps in y = sin(3x) + sigma(x) eps,
    sigma rising 0.05 -> 0.50 across the training range, to test input-dependent uncertainty.
    Swapped at run time; his file is untouched.  Noise draws use his per-seed determinism."""
    def f(x):
        x = np.asarray(x, dtype=float)
        return np.sin(3 * x) + _sigma(x) * np.random.standard_normal(x.shape)
    return f, "hetero sin(3x), sigma 0.05->0.50"
from data.toy_functions import generate_splits  # noqa: E402

FULL = {
    "IC_FDNet": {"hidden_dim": 23, "hyper_hidden_dim": 6},
    "LP_FDNet": {"hidden_dim": 24, "hyper_hidden_dim": 5},
    "HyperNet": {"hidden_dim": 25, "hyper_hidden_dim": 9},
    "BayesNet": {"hidden_dim": 166},
    "GaussHyperNet": {"hidden_dim": 24, "hyper_hidden_dim": 5, "latent_dim": 9},
    "MLPNet": {"hidden_dim": 333, "dropout_rate": 0.1},
    "MLPDropoutNet": {"hidden_dim": 333, "dropout_rate": 0.1},
    "DeepEnsembleNet": {"hidden_dim": 33, "dropout_rate": 0.1, "num_models": 10, "ensemble_seed_list": list(range(10))},
}
ap = argparse.ArgumentParser()
ap.add_argument("--models", default="IC_FDNet,LP_FDNet,BayesNet,GaussHyperNet,MLPDropoutNet,DeepEnsembleNet")
ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--data-seed", type=int, default=7, help="his __main__ uses seeds[0] of [7,8,9,...] = 7")
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=400)
ap.add_argument("--hetero", action="store_true")
ap.add_argument("--sinefix", action="store_true", help="paper-form sine amp*sin(freq*x); same random draws as his code")
a = ap.parse_args()
models = a.models.split(",")
if a.hetero:
    STE.sample_function = hetero_function
if a.sinefix:
    import random as _random, torch as _torch
    def sine_fixed_function(seed=None):
        """His data/toy_functions.sample_function with the same RNG calls in the same order; only the sine
        changes from amp*sin(2*pi*freq*x) to the paper's amp*sin(freq*x) (seed 7: 1.54 sin(2.39x))."""
        if seed:
            _torch.manual_seed(seed); np.random.seed(seed); _random.seed(seed)
        fn_type = np.random.choice(["sine", "quadratic", "step"])
        if fn_type == "sine":
            amp = np.random.uniform(0.5, 2.0); freq = np.random.uniform(1.0 / 0.6, 1.0 / 0.3)
            return (lambda x: amp * np.sin(freq * x)), f"sine (amp={amp:.2f}, freq={freq:.2f}) [paper form]"
        if fn_type == "quadratic":
            a_ = np.random.uniform(-1.0, 1.0); b_ = np.random.uniform(-1.0, 1.0)
            return (lambda x: a_ * x ** 2 + b_), f"quad (a={a_:.2f}, b={b_:.2f})"
        return (lambda x: np.where(x > 0, 1.0, -1.0)), "step"
    STE.sample_function = sine_fixed_function
splits = generate_splits(x_min=-10.0, x_max=10.0, region_interp=(-1.0, 1.0), n_train=1024, n_test=2001,
                         n_val_interp=256, n_val_extrap=256, seed=a.data_seed)
ck = {"metric_str": "mse", "region_interp": (-1.0, 1.0), "min_or_max": "min", "interp_or_extrap": "interp"}
exp = SingleTaskExperiment(model_type=models, seeds=a.seeds, plot_dict={"Single": [None], "Overlay": []},
                           model_dict={m: FULL[m] for m in models})
exp.run_experiments(input_data_dict=splits, epochs=a.epochs,
                    beta_param_dict={"beta_scheduler": "cosine", "warmup_epochs": 200, "beta_max": 0.01},
                    checkpoint_dicts={"stoch": ck, "det": ck}, MC_train=1, MC_val=100, MC_test=100,
                    analysis=False, save_switch=True, save_path=os.path.join(OUT_CWD, a.out), ensemble_epochs=40)
print("done")
