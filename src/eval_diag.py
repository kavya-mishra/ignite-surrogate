import numpy as np
import joblib
from data_utils import load, features, target, rel_err

hgb = joblib.load("models/hgb.joblib")
for name in ("val", "diagP"):
    d = load(name)
    p, y = hgb.predict(features(d)), target(d)
    e = rel_err(p, y)
    print(f"{name:6s} n={len(d)} median={np.median(e):.4f} p95={np.percentile(e, 95):.4f} "
          f"max={e.max():.3f} log-RMSE={np.sqrt(np.mean((p - y) ** 2)):.4f}")

d = load("diagP")
e = rel_err(hgb.predict(features(d)), target(d))
print("\ndiagP by P (all on-lattice)")
print(d.assign(err=e).groupby("P_atm").err.agg(
    ["size", "median", lambda s: s.quantile(0.95)]).round(4).to_string())
