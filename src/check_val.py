import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

v = pd.read_csv("data/raw_val.csv")
t = pd.read_csv("data/raw_test.csv")
print(v.shape, v.status.value_counts().to_dict(),
      "| t_max_used>10:", int((v.t_max_used > 10).sum()))
print("tau min/max:", v.tau.min(), v.tau.max())
print("duplicates in val:", int(v.duplicated(["T0", "P_atm", "phi"]).sum()))


def f(d): return np.c_[np.log(d.T0), np.log(d.P_atm), d.phi]


mu, sd = f(t).mean(0), f(t).std(0)
dist, _ = cKDTree((f(t) - mu) / sd).query((f(v) - mu) / sd)
print("nearest val->test distance (scaled): min =",
      dist.min(), "median =", np.median(dist))
print(v[["T0", "P_atm", "phi"]].agg(["min", "max"]))
