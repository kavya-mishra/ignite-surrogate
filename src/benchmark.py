import glob
import os
import platform
import time
import joblib
import numpy as np
import pandas as pd
import cantera as ct
import sklearn
from ignition import ignition_delay
from data_utils import features, rel_err

N, REP_CT, REP_BATCH, REP_SINGLE = 1000, 3, 20, 5
rng = np.random.default_rng(2026)
pts = pd.DataFrame(dict(T0=rng.uniform(900, 1600, N),
                        P_atm=np.exp(rng.uniform(0, np.log(50), N)),
                        phi=rng.uniform(0.5, 2.0, N)))

hgb = joblib.load("models/hgb.joblib")
b1 = joblib.load("models/mlp.joblib")
members = [joblib.load(f) for f in sorted(
    glob.glob("models/ens/FULL_m*.joblib"))]


def mlp_logtau(b, d):
    return b["ys"].inverse_transform(
        b["model"].predict(b["xs"].transform(features(d))).reshape(-1, 1)).ravel()


surrogates = {
    "hgb": lambda d: np.exp(hgb.predict(features(d))),
    "mlp_single": lambda d: np.exp(mlp_logtau(b1, d)),
    "mlp_ensemble5": lambda d: np.exp(np.mean([mlp_logtau(b, d) for b in members], axis=0)),
}


def timed(fn, repeats):
    ts, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return np.array(ts), out


print("hardware:", platform.platform(), "|",
      platform.processor(), "| cpus:", os.cpu_count())
print("python", platform.python_version(), "| cantera", ct.__version__, "| sklearn", sklearn.__version__,
      "| numpy", np.__version__)

# Cantera, timed as the sweep calls it
ignition_delay(1200.0, 1.0, 1.0, t_max=10.0)                     # warm-up


def run_ct():
    return [ignition_delay(float(t), float(p), float(f), t_max=10.0).tau
            for t, p, f in zip(pts.T0, pts.P_atm, pts.phi)]


t_ct, tau_ct = timed(run_ct, REP_CT)
tau_ct = np.array([np.nan if x is None else x for x in tau_ct], float)
t_load, _ = timed(lambda: ct.Solution("h2o2.yaml"), 20)
print(f"\nCantera, {N} sims: runs (s) = {np.round(t_ct, 2)}; median {np.median(t_ct):.2f} s "
      f"= {np.median(t_ct) / N * 1e3:.2f} ms/sim")
print(f"ct.Solution('h2o2.yaml') load alone: median {np.median(t_load) * 1e3:.2f} ms "
      f"(subtract from per-sim time if ignition_delay reloads it each call)")
print("non-finite Cantera tau:", int((~np.isfinite(tau_ct)).sum()))

rows = []
ct_med = np.median(t_ct)
rows.append(dict(method="cantera", mode="sequential",
            total_s=ct_med, per_point_us=ct_med / N * 1e6, speedup=1.0))
rows.append(dict(method="cantera (minus mechanism load)", mode="sequential",
                 total_s=ct_med - N * np.median(t_load), per_point_us=(ct_med / N - np.median(t_load)) * 1e6,
                 speedup=np.nan))

# built outside the timed region
singles = [pts.iloc[[i]] for i in range(N)]
for name, f in surrogates.items():
    f(pts)                                                       # warm-up
    tb, pred = timed(lambda: f(pts), REP_BATCH)
    ok = np.isfinite(tau_ct)
    e = rel_err(np.log(pred[ok]), np.log(tau_ct[ok]))
    print(f"{name}: accuracy sanity vs Cantera on these {ok.sum()} points: median {np.median(e):.4f}, p95 {np.percentile(e, 95):.4f}")
    ts, _ = timed(lambda: [f(s) for s in singles], REP_SINGLE)
    for mode, t in (("batch", np.median(tb)), ("single-point loop", np.median(ts))):
        rows.append(dict(method=name, mode=mode, total_s=t,
                    per_point_us=t / N * 1e6, speedup=ct_med / t))

df = pd.DataFrame(rows)
rb = df[df.method.isin(surrogates)]
df.loc[df.method == "cantera (minus mechanism load)", "speedup"] = 1.0
for i, r in df.iterrows():
    if r.method in surrogates:
        df.loc[i, "speedup_vs_leaner_solver"] = (
            df.loc[1, "total_s"]) / r.total_s
df.to_csv("benchmark.csv", index=False)
pd.set_option("display.width", 200)
print("\n", df.round(4).to_string(index=False))
