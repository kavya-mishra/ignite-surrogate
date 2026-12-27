import argparse
import copy
import os
import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from data_utils import load, features, target
from holdouts import HOLDOUTS, MLP_PARAMS, MAX_EPOCHS, PATIENCE, split_val

ap = argparse.ArgumentParser()
ap.add_argument("--holdouts", nargs="*", default=None,
                help="e.g. B2 B3 B5 (default: all)")
ap.add_argument("--members", type=int, default=5)
a = ap.parse_args()

os.makedirs("models/ens", exist_ok=True)
grid, val = load("grid"), load("val")

for hi, (name, fn) in enumerate(HOLDOUTS.items(), start=1):
    key = name.split("_")[0]
    if a.holdouts and key not in a.holdouts:
        continue
    tr = grid[~fn(grid)]
    vaA, _ = split_val(val[~fn(val)])
    # scalers on full allowed training set
    xs = StandardScaler().fit(features(tr))
    ys = StandardScaler().fit(target(tr).reshape(-1, 1))
    Xva, yva = xs.transform(features(vaA)), target(vaA)

    def inv(m, X): return ys.inverse_transform(
        m.predict(X).reshape(-1, 1)).ravel()

    for k in range(a.members):
        path = f"models/ens/{key}_m{k}.joblib"
        if os.path.exists(path):
            print("skip", path)
            continue
        seed = 1000 * hi + k
        rng = np.random.default_rng(seed)
        # bootstrap resample
        boot = tr.iloc[rng.integers(0, len(tr), len(tr))]
        Xb = xs.transform(features(boot))
        yb = ys.transform(target(boot).reshape(-1, 1)).ravel()
        m = MLPRegressor(**MLP_PARAMS, random_state=seed)
        best_rmse, best_m, best_ep, wait = np.inf, None, 0, 0
        for ep in range(MAX_EPOCHS):
            m.partial_fit(Xb, yb)
            rmse = np.sqrt(np.mean((inv(m, Xva) - yva) ** 2))
            if rmse < best_rmse - 1e-5:
                best_rmse, best_m, best_ep, wait = rmse, copy.deepcopy(
                    m), ep + 1, 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        joblib.dump(dict(model=best_m, xs=xs, ys=ys, holdout=name, seed=seed,
                         epoch=best_ep, valA_logrmse=best_rmse), path)
        print(
            f"{key} member {k}: seed={seed} epoch={best_ep} valA_logRMSE={best_rmse:.4f}")
