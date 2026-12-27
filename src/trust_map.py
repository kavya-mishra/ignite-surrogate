import glob
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler
from data_utils import load, features, target, rel_err
from holdouts import HOLDOUTS, split_val

Q = 0.95
VIEW = {"B2": ("T0", "P_atm", "T0 (K)", "P (atm)", 20.0, None, True),
        "B3": ("T0", "P_atm", "T0 (K)", "P (atm)", 20.0, None, True),
        # x, y, labels, x-bin, y-bin, logy
        "B5": ("phi", "T0", "phi", "T0 (K)", 0.05, 20.0, False)}


def ens_predict(members, d):
    X = features(d)
    P = np.stack([b["ys"].inverse_transform(
        b["model"].predict(b["xs"].transform(X)).reshape(-1, 1)).ravel() for b in members])
    return P.mean(0), P.std(0, ddof=1)


grid, val, diag = load("grid"), load("val"), load("diagP")
fig, ax = plt.subplots(3, 3, figsize=(15, 12))
for r, (name, fn) in enumerate((n, f) for n, f in HOLDOUTS.items() if n.split("_")[0] in VIEW):
    key = name.split("_")[0]
    xcol, ycol, xl, yl, xb, yb, logy = VIEW[key]
    members = [joblib.load(f) for f in sorted(
        glob.glob(f"models/ens/{key}_m*.joblib"))]
    tr = grid[~fn(grid)]
    _, vaB = split_val(val[~fn(val)])
    d = pd.concat([grid[fn(grid)], diag[~fn(diag)]], ignore_index=True)

    sc = StandardScaler().fit(features(tr))
    tree = cKDTree(sc.transform(features(tr)))
    def nn(q): return tree.query(sc.transform(features(q)), k=1)[0]
    thr_nn = np.quantile(nn(vaB), Q)
    thr_en = np.quantile(ens_predict(members, vaB)[1], Q)

    mu, sd = ens_predict(members, d)
    df = pd.DataFrame({
        "x": np.round(d[xcol] / xb) * xb,
        "y": d[ycol] if yb is None else np.round(d[ycol] / yb) * yb,
        "err": rel_err(mu, target(d)),
        "ens": (sd > thr_en).astype(float),
        "nn": (nn(d) > thr_nn).astype(float)})
    g = df.groupby(["x", "y"]).agg(err=("err", "max"), ens=(
        "ens", "mean"), nn=("nn", "mean")).reset_index()

    for c, (col, title, cmap, norm) in enumerate([
            ("err", "max rel. error", "viridis", LogNorm(1e-3, 1)),
            ("ens", "ens std: fraction flagged", "Reds", None),
            ("nn", "NN dist: fraction flagged", "Reds", None)]):
        a = ax[r, c]
        kw = dict(norm=norm) if norm is not None else dict(vmin=0, vmax=1)
        s = a.scatter(g.x, g.y, c=g[col], cmap=cmap, marker="s", s=34, **kw)
        a.set(title=f"{name}: {title}", xlabel=xl, ylabel=yl)
        if logy:
            a.set_yscale("log")
        fig.colorbar(s, ax=a)
plt.tight_layout()
plt.savefig("figures/trust_map.png", dpi=150)
print("saved figures/trust_map.png")
