import glob
import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from data_utils import load, features, target, rel_err
from holdouts import HOLDOUTS, split_val

Q, BAD, WORST = 0.95, 0.10, 0.10          # FROZEN before looking at results


def ens_predict(members, d):
    X = features(d)
    P = np.stack([b["ys"].inverse_transform(
        b["model"].predict(b["xs"].transform(X)).reshape(-1, 1)).ravel() for b in members])
    return P.mean(0), P.std(0, ddof=1)


def med(x):
    return float(np.median(x)) if len(x) else np.nan


def p95(x):
    return float(np.percentile(x, 95)) if len(x) else np.nan


grid, val, diag = load("grid"), load("val"), load("diagP")
summ, bins = [], []
for name, fn in HOLDOUTS.items():
    key = name.split("_")[0]
    files = sorted(glob.glob(f"models/ens/{key}_m*.joblib"))
    if len(files) < 2:
        print("skip", key, "(need >= 2 members)")
        continue
    members = [joblib.load(f) for f in files]
    tr, ho = grid[~fn(grid)], grid[fn(grid)]
    dg = diag[~fn(diag)]
    _, vaB = split_val(val[~fn(val)])

    sc = StandardScaler().fit(features(tr))
    tree = cKDTree(sc.transform(features(tr)))
    def nn(d): return tree.query(sc.transform(features(d)), k=1)[0]

    thr = {"nn_dist": np.quantile(nn(vaB), Q),
           "ens_std": np.quantile(ens_predict(members, vaB)[1], Q)}

    mu_h, sd_h = ens_predict(members, ho)
    mu_r, sd_r = ens_predict(members, dg)
    err_h, err_r = rel_err(mu_h, target(ho)), rel_err(mu_r, target(dg))
    score_h = {"nn_dist": nn(ho), "ens_std": sd_h}
    score_r = {"nn_dist": nn(dg), "ens_std": sd_r}
    err = np.concatenate([err_h, err_r])
    bad, worst = err > BAD, err >= np.quantile(err, 1 - WORST)

    for det in ("nn_dist", "ens_std"):
        s = np.concatenate([score_h[det], score_r[det]])
        flag = s > thr[det]
        fh, fr = flag[:len(ho)], flag[len(ho):]
        try:
            auc = roc_auc_score(bad, s)
        except ValueError:
            auc = np.nan
        summ.append(dict(
            holdout=key, detector=det, thr=thr[det], n_members=len(members),
            ensmean_heldout_med=med(err_h), ensmean_heldout_p95=p95(err_h),
            flag_rate_heldout=fh.mean(), flag_rate_retained=fr.mean(),
            err_med_flagged=med(err[flag]), err_p95_flagged=p95(err[flag]),
            err_med_unflagged=med(err[~flag]), err_p95_unflagged=p95(err[~flag]),
            worst10_recall=flag[worst].mean(), n_bad=int(bad.sum()),
            bad_recall=flag[bad].mean() if bad.any() else np.nan,
            bad_precision=bad[flag].mean() if flag.any() else np.nan,
            auroc=auc, spearman_heldout=spearmanr(score_h[det], err_h).correlation))
        q = pd.qcut(score_h[det], 4, duplicates="drop")
        g = pd.DataFrame({"bin": q, "err": err_h}).groupby(
            "bin", observed=True).err
        b = g.agg(["size", "median", lambda x: x.quantile(0.95)])
        b.columns = ["n", "median_err", "p95_err"]
        b = b.reset_index()
        b["bin"] = b["bin"].astype(str)
        bins.append(b.assign(holdout=key, detector=det))

df = pd.DataFrame(summ)
df.to_csv("trust_metrics.csv", index=False)
pd.concat(bins).to_csv("trust_bins.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(df.round(3).to_string(index=False))
print("\nheldout error by score quartile (error should rise with score if the detector tracks it)")
print(pd.concat(bins).round(4).to_string(index=False))
