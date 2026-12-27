import glob
import os
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler
from data_utils import load, features, target, rel_err, summarize
from holdouts import split_val

if os.path.exists("test_results.csv") and "--force" not in sys.argv:
    sys.exit("Test set already evaluated (test_results.csv exists). Not re-running.")

Q, BAD = 0.95, 0.10
grid, val, test = load("grid"), load("val"), load("test")
y = target(test)

hgb = joblib.load("models/hgb.joblib")
b1 = joblib.load("models/mlp.joblib")
members = [joblib.load(f) for f in sorted(
    glob.glob("models/ens/FULL_m*.joblib"))]
assert len(members) >= 2, "run train_full_ensemble.py first"


def mlp_pred(b, d):
    return b["ys"].inverse_transform(
        b["model"].predict(b["xs"].transform(features(d))).reshape(-1, 1)).ravel()


def ens_predict(d):
    P = np.stack([mlp_pred(b, d) for b in members])
    return P.mean(0), P.std(0, ddof=1)


mu, sd = ens_predict(test)
rows = []
rows += summarize("dummy_mean_logtau",
                  np.full(len(test), target(grid).mean()), test, y)
rows += summarize("hgb", hgb.predict(features(test)), test, y)
rows += summarize("mlp_single", mlp_pred(b1, test), test, y)
rows += summarize("mlp_ensemble_mean", mu, test, y)
res = pd.DataFrame(rows)
res.to_csv("test_results.csv", index=False)
pd.set_option("display.width", 220)
print(res.round(4).to_string(index=False))

# detectors: thresholds from val half B only
_, vaB = split_val(val)
sc = StandardScaler().fit(features(grid))
tree = cKDTree(sc.transform(features(grid)))
def nn(d): return tree.query(sc.transform(features(d)), k=1)[0]


thr = {"nn_dist": np.quantile(
    nn(vaB), Q), "ens_std": np.quantile(ens_predict(vaB)[1], Q)}
score = {"nn_dist": nn(test), "ens_std": sd}
err = rel_err(mu, y)
out = []
for det in score:
    f = score[det] > thr[det]
    out.append(dict(detector=det, thr=thr[det], flag_rate=f.mean(), n_flagged=int(f.sum()),
                    med_flagged=np.median(err[f]) if f.any() else np.nan,
                    p95_flagged=np.percentile(
                        err[f], 95) if f.any() else np.nan,
                    med_unflagged=np.median(err[~f]), p95_unflagged=np.percentile(err[~f], 95),
                    max_err=err.max(), n_bad_gt10pct=int((err > BAD).sum())))
tt = pd.DataFrame(out)
tt.to_csv("test_trust.csv", index=False)
print("\n", tt.round(4).to_string(index=False))
