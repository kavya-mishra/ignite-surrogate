import numpy as np
import pandas as pd
import joblib
from data_utils import load, features, target, rel_err

hgb = joblib.load("models/hgb.joblib")
grid, val = load("grid"), load("val")

# 1. Does it fit the lattice it was trained on?
ptr = hgb.predict(features(grid))
ytr = target(grid)
e = rel_err(ptr, ytr)
print(f"TRAIN: median rel={np.median(e):.4f} p95={np.percentile(e, 95):.4f} "
      f"log-RMSE={np.sqrt(np.mean((ptr - ytr) ** 2)):.4f}")

# 2. Val error by P and T bins
pv = hgb.predict(features(val))
yv = target(val)
val["err"], val["dlog"] = rel_err(pv, yv), pv - yv


def table(col, edges):
    b = pd.cut(val[col], edges, include_lowest=True)
    g = val.groupby(b, observed=True)
    print(f"\nby {col}")
    print(pd.DataFrame({"n": g.size(), "median_rel": g.err.median(),
                        "p95_rel": g.err.quantile(0.95),
                        "mean_dlog": g.dlog.mean()}).round(3).to_string())


table("P_atm", [1, 2, 3, 5, 10, 20, 30, 50])
table("T0", [900, 1000, 1100, 1200, 1400, 1600])

# 3. Worst points
print("\nworst 10 val points")
print(val.nlargest(10, "err")[
      ["T0", "P_atm", "phi", "tau", "err", "dlog"]].round(4).to_string())
