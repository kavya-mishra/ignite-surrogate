import copy
import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from data_utils import load, features, target, summarize, rel_err

SEED, MAX_EPOCHS, PATIENCE = 0, 2000, 150
grid, val, diag = load("grid"), load("val"), load("diagP")

xs = StandardScaler().fit(features(grid))                      # fit on train only
ys = StandardScaler().fit(target(grid).reshape(-1, 1))
Xtr = xs.transform(features(grid))
ytr = ys.transform(target(grid).reshape(-1, 1)).ravel()
Xva, yva = xs.transform(features(val)), target(val)


def predict(m, X):                                              # back to log tau
    return ys.inverse_transform(m.predict(X).reshape(-1, 1)).ravel()


best = None
for act in ("relu", "tanh"):
    for lr in (1e-3, 3e-3):
        m = MLPRegressor(hidden_layer_sizes=(64, 64, 32), activation=act, solver="adam",
                         learning_rate_init=lr, alpha=1e-5, batch_size=128,
                         random_state=SEED)
        best_rmse, best_m, best_ep, wait = np.inf, None, 0, 0
        for ep in range(MAX_EPOCHS):
            # one epoch per call
            m.partial_fit(Xtr, ytr)
            rmse = np.sqrt(np.mean((predict(m, Xva) - yva) ** 2))
            if rmse < best_rmse - 1e-5:
                best_rmse, best_m, best_ep, wait = rmse, copy.deepcopy(
                    m), ep + 1, 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        print(f"{act} lr={lr}: best_epoch={best_ep} val_logRMSE={best_rmse:.4f}")
        if best_ep >= MAX_EPOCHS - PATIENCE:
            print("  WARNING: best epoch near MAX_EPOCHS; raise it")
        if best is None or best_rmse < best[0]:
            best = (best_rmse, best_m, dict(
                activation=act, lr=lr, epoch=best_ep))

rmse, mlp, cfg = best
print("\nbest:", cfg, "val_logRMSE:", round(rmse, 4))
joblib.dump(dict(model=mlp, xs=xs, ys=ys), "models/mlp.joblib")

rows = pd.DataFrame(summarize("mlp", predict(mlp, Xva), val, yva))
old = pd.read_csv("region_error_table.csv")
allr = pd.concat([old[old.model != "mlp"], rows], ignore_index=True)
allr.to_csv("region_error_table.csv", index=False)
allr[allr.region == "overall"].to_csv("model_metrics.csv", index=False)
pd.set_option("display.width", 200)
print(allr.round(4).to_string(index=False))

# diagnostics only (not used for selection)
etr = rel_err(predict(mlp, Xtr), target(grid))
ed = rel_err(predict(mlp, xs.transform(features(diag))), target(diag))
print(
    f"\nMLP train: median={np.median(etr):.4f} p95={np.percentile(etr, 95):.4f}")
print(f"MLP diagP: median={np.median(ed):.4f} p95={np.percentile(ed, 95):.4f}")
