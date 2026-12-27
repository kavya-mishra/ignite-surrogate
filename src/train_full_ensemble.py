import copy
import os
import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from data_utils import load, features, target
from holdouts import MLP_PARAMS, MAX_EPOCHS, PATIENCE, split_val

os.makedirs("models/ens", exist_ok=True)
grid, val = load("grid"), load("val")
vaA, _ = split_val(val)
xs = StandardScaler().fit(features(grid))
ys = StandardScaler().fit(target(grid).reshape(-1, 1))
Xva, yva = xs.transform(features(vaA)), target(vaA)
def inv(m, X): return ys.inverse_transform(m.predict(X).reshape(-1, 1)).ravel()


for k in range(5):
    path = f"models/ens/FULL_m{k}.joblib"
    if os.path.exists(path):
        print("skip", path)
        continue
    seed = 9000 + k
    rng = np.random.default_rng(seed)
    boot = grid.iloc[rng.integers(0, len(grid), len(grid))]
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
    joblib.dump(dict(model=best_m, xs=xs, ys=ys, holdout="FULL", seed=seed,
                     epoch=best_ep, valA_logrmse=best_rmse), path)
    print(
        f"FULL member {k}: seed={seed} epoch={best_ep} valA_logRMSE={best_rmse:.4f}")
