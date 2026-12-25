import numpy as np
import pandas as pd


def load(name):
    d = pd.read_csv(f"data/raw_{name}.csv")
    # only valid labels
    return d[d.status == "ignited"].reset_index(drop=True)


def features(d):
    return np.column_stack([np.log(d.T0), np.log(d.P_atm), d.phi])


def target(d):
    return np.log(d.tau.to_numpy())


def rel_err(logtau_pred, logtau_true):
    return np.abs(np.exp(logtau_pred - logtau_true) - 1.0)


# Predefined regions (overlapping: a point can be in several)
def region_masks(d):
    return {
        "overall": np.ones(len(d), bool),
        "cold_T<1000": (d.T0 < 1000).to_numpy(),
        "phi<0.7_or_>1.6": ((d.phi < 0.7) | (d.phi > 1.6)).to_numpy(),
        "P>=20": (d.P_atm >= 20).to_numpy(),
    }


def summarize(model_name, logtau_pred, d, logtau_true):
    err = rel_err(logtau_pred, logtau_true)
    dl = logtau_pred - logtau_true
    rows = []
    for region, m in region_masks(d).items():
        rows.append(dict(model=model_name, region=region, n=int(m.sum()),
                         median_rel=np.median(err[m]),
                         p95_rel=np.percentile(err[m], 95),
                         max_rel=err[m].max(),
                         log_mae=np.mean(np.abs(dl[m])),
                         log_rmse=np.sqrt(np.mean(dl[m] ** 2))))
    return rows
