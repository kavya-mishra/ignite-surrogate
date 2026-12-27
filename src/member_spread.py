import glob
import joblib
import numpy as np
from data_utils import load, features, target, rel_err
from holdouts import HOLDOUTS

grid = load("grid")
for name, fn in HOLDOUTS.items():
    key = name.split("_")[0]
    ho = grid[fn(grid)]
    X, y = features(ho), target(ho)
    out = []
    for f in sorted(glob.glob(f"models/ens/{key}_m*.joblib")):
        b = joblib.load(f)
        p = b["ys"].inverse_transform(b["model"].predict(
            b["xs"].transform(X)).reshape(-1, 1)).ravel()
        out.append((np.median(rel_err(p, y)), b["epoch"]))
    print(key, "member medians:", [
          f"{m:.3f}" for m, _ in out], "epochs:", [e for _, e in out])
