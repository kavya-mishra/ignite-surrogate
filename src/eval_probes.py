import joblib
import numpy as np
from data_utils import load, features, target, rel_err

hgb = joblib.load("models/hgb.joblib")
b = joblib.load("models/mlp.joblib")
mlp, xs, ys = b["model"], b["xs"], b["ys"]
pred = {
    "hgb": lambda d: hgb.predict(features(d)),
    "mlp": lambda d: ys.inverse_transform(
        mlp.predict(xs.transform(features(d))).reshape(-1, 1)).ravel(),
}

for s in ("val", "diagP", "fineP"):
    d, y = load(s), None
    y = target(d)
    for k, f in pred.items():
        p = f(d)
        e = rel_err(p, y)
        print(f"{s:6s} {k} n={len(d)} median={np.median(e):.4f} p95={np.percentile(e, 95):.4f} "
              f"max={e.max():.3f} logRMSE={np.sqrt(np.mean((p - y) ** 2)):.4f}")

d = load("fineP")
p = pred["mlp"](d)
d["err"], d["dlog"] = rel_err(p, target(d)), p - target(d)
print("\nMLP fineP by P")
print(d.groupby("P_atm").err.agg(
    ["median", lambda s: s.quantile(0.95), "max"]).round(4).to_string())
print("\nMLP worst 10 fineP points")
print(d.nlargest(10, "err")[["T0", "P_atm", "phi",
      "tau", "err", "dlog"]].round(4).to_string())
