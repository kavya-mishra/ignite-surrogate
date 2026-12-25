import copy
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from data_utils import load, features, target, rel_err

SEED, MAX_EPOCHS, PATIENCE = 0, 2000, 150
HGB_PARAMS = dict(learning_rate=0.05, max_leaf_nodes=15,
                  min_samples_leaf=5, max_iter=795)
MLP_PARAMS = dict(hidden_layer_sizes=(64, 64, 32), activation="tanh", solver="adam",
                  learning_rate_init=1e-3, alpha=1e-5, batch_size=128, random_state=SEED)

# FROZEN holdout definitions (edit only before the first run)
HOLDOUTS = {
    "B1_T1100-1200_interior": lambda d: (d.T0 >= 1100) & (d.T0 <= 1200),
    "B2_T<=1000_edge": lambda d: d.T0 <= 1000,
    "B3_P>=30_edge": lambda d: d.P_atm >= 30,
    "B4_P5-10_interior": lambda d: (d.P_atm >= 5) & (d.P_atm <= 10),
    "B5_phi>=1.6_edge": lambda d: d.phi >= 1.599,
}


def fit_mlp(tr, va):
    xs = StandardScaler().fit(features(tr))
    ys = StandardScaler().fit(target(tr).reshape(-1, 1))
    Xtr = xs.transform(features(tr))
    ytr = ys.transform(target(tr).reshape(-1, 1)).ravel()
    Xva, yva = xs.transform(features(va)), target(va)
    def inv(m, X): return ys.inverse_transform(
        m.predict(X).reshape(-1, 1)).ravel()
    m = MLPRegressor(**MLP_PARAMS)
    best_rmse, best_m, best_ep, wait = np.inf, None, 0, 0
    for ep in range(MAX_EPOCHS):
        m.partial_fit(Xtr, ytr)
        rmse = np.sqrt(np.mean((inv(m, Xva) - yva) ** 2))
        if rmse < best_rmse - 1e-5:
            best_rmse, best_m, best_ep, wait = rmse, copy.deepcopy(
                m), ep + 1, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    return (lambda d: inv(best_m, xs.transform(features(d)))), best_m, xs, ys, best_ep


def metrics(model, split, p, d):
    y = target(d)
    e = rel_err(p, y)
    return dict(model=model, split=split, n=len(d), median_rel=np.median(e),
                p95_rel=np.percentile(e, 95), max_rel=e.max(),
                mean_dlog=np.mean(p - y), log_rmse=np.sqrt(np.mean((p - y) ** 2)))


grid, val, diag = load("grid"), load("val"), load("diagP")
rows = []
for name, fn in HOLDOUTS.items():
    tr, ho = grid[~fn(grid)], grid[fn(grid)]
    # allowed-region val; retained-region check
    va, dg = val[~fn(val)], diag[~fn(diag)]
    print(f"\n{name}: train={len(tr)} heldout={len(ho)} val_allowed={len(va)} diag_retained={len(dg)}")

    hgb = HistGradientBoostingRegressor(**HGB_PARAMS, early_stopping=False,
                                        random_state=SEED).fit(features(tr), target(tr))
    mlp_pred, mlp, xs, ys, ep = fit_mlp(tr, va)
    print(f"  MLP best epoch: {ep}")
    joblib.dump(dict(model=mlp, xs=xs, ys=ys, holdout=name),
                f"models/{name.split('_')[0]}_mlp.joblib")

    for mname, f in (("hgb", lambda d: hgb.predict(features(d))), ("mlp", mlp_pred)):
        rows.append(dict(holdout=name, **metrics(mname, "heldout", f(ho), ho)))
        rows.append(
            dict(holdout=name, **metrics(mname, "retained_diagP", f(dg), dg)))

df = pd.DataFrame(rows)
df.to_csv("structured_holdout.csv", index=False)
pd.set_option("display.width", 220)
print(df.round(4).to_string(index=False))
