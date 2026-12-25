import itertools
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from data_utils import load, features, target, summarize

SEED, MAX_ITER = 0, 2000
os.makedirs("models", exist_ok=True)

grid, val = load("grid"), load("val")
Xtr, ytr = features(grid), target(grid)
Xva, yva = features(val), target(val)
rows = []

# Baseline
dummy = DummyRegressor(strategy="mean").fit(Xtr, ytr)
rows += summarize("dummy_mean_logtau", dummy.predict(Xva), val, yva)

# HistGradientBoosting: select on val log-RMSE (no internal early stopping)
best = None
for lr, leaves, msl in itertools.product([0.05, 0.1, 0.2], [15, 31, 63], [5, 20]):
    m = HistGradientBoostingRegressor(learning_rate=lr, max_leaf_nodes=leaves,
                                      min_samples_leaf=msl, max_iter=MAX_ITER,
                                      early_stopping=False, random_state=SEED)
    m.fit(Xtr, ytr)
    rmse = [np.sqrt(np.mean((p - yva) ** 2)) for p in m.staged_predict(Xva)]
    k = int(np.argmin(rmse))
    print(
        f"lr={lr} leaves={leaves} msl={msl}: best_iter={k + 1} val_logRMSE={rmse[k]:.4f}")
    if best is None or rmse[k] < best[0]:
        best = (rmse[k], dict(learning_rate=lr,
                max_leaf_nodes=leaves, min_samples_leaf=msl), k + 1)

rmse_best, params, n_iter = best
print("\nbest:", params, "iters:", n_iter, "val_logRMSE:", round(rmse_best, 4))
if n_iter >= MAX_ITER:
    print("WARNING: best iteration hit MAX_ITER; raise it")

hgb = HistGradientBoostingRegressor(**params, max_iter=n_iter, early_stopping=False,
                                    random_state=SEED).fit(Xtr, ytr)
joblib.dump(hgb, "models/hgb.joblib")
rows += summarize("hgb", hgb.predict(Xva), val, yva)

df = pd.DataFrame(rows)
df.to_csv("region_error_table.csv", index=False)
df[df.region == "overall"].to_csv("model_metrics.csv", index=False)
pd.set_option("display.width", 200)
print(df.round(4).to_string(index=False))
