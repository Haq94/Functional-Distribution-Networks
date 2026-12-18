"""Run Haq's main.py --mode analyze unmodified. Only shim: numpy>=2 removed np.trapz,
so alias it to np.trapezoid (identical trapezoid rule) before importing his module."""
import os, sys
import numpy as np
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
SRC = "/home/user/campaign/orig/fdn_full"
os.chdir(SRC); sys.path.insert(0, SRC)
import matplotlib; matplotlib.use("Agg")
import main as M
sys.argv = ["main.py"] + sys.argv[1:]
M.main()
