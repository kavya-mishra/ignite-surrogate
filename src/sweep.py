import argparse
import numpy as np
import pandas as pd
import cantera as ct
from scipy.stats import qmc
from ignition import ignition_delay

RTOL, ATOL, FRAC_STOP = 1e-9, 1e-15, 0.95
# retry once before calling a case censored
T_MAX_FIRST, T_MAX_RETRY = 10.0, 100.0
MECH = "h2o2.yaml"

T_GRID = np.arange(900, 1601, 20, dtype=float)                 # 36 values
P_GRID = np.array([1, 2, 3, 5, 10, 20, 30, 50], dtype=float)   # 8 values (atm)
PHI_GRID = np.round(np.arange(0.5, 2.0001, 0.05), 2)           # 31 values


def make_grid():
    T, P, phi = np.meshgrid(T_GRID, P_GRID, PHI_GRID, indexing="ij")
    return np.column_stack([T.ravel(), P.ravel(), phi.ravel()])


def make_test(m=10, seed=12345):
    """2**m scrambled-Sobol points: T uniform, P log-uniform, phi uniform (off-lattice)."""
    s = qmc.Sobol(d=3, scramble=True, seed=seed).random_base2(m=m)
    return np.column_stack([900 + 700 * s[:, 0],
                            np.exp(s[:, 1] * np.log(50.0)),
                            0.5 + 1.5 * s[:, 2]])


def run_one(T0, P, phi):
    t_max = T_MAX_FIRST
    for attempt in range(2):
        try:
            r = ignition_delay(T0, P, phi, t_max=t_max,
                               rtol=RTOL, atol=ATOL, frac_stop=FRAC_STOP)
            status, tau, n = r.status, r.tau, r.n_steps
        except Exception:
            status, tau, n = "failed", np.nan, -1
        if status != "censored" or attempt == 1:
            break
        t_max = T_MAX_RETRY
    # never store a tau for anything that did not ignite
    tau = float(tau) if (status == "ignited" and tau is not None) else np.nan
    return dict(T0=T0, P_atm=P, phi=phi, tau=tau, status=status, n_steps=n, t_max_used=t_max,
                rtol=RTOL, atol=ATOL, frac_stop=FRAC_STOP, mechanism=MECH,
                cantera_version=ct.__version__)


def run_set(points, name, out_path):
    rows = []
    for i, (T0, P, phi) in enumerate(points):
        rows.append(dict(set=name, **run_one(T0, P, phi)))
        if (i + 1) % 500 == 0:
            print(f"  {name}: {i + 1}/{len(points)}")
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"\n[{name}] rows={len(df)} -> {out_path}")
    print(df["status"].value_counts().to_string())
    ok = df[df["status"] == "ignited"]["tau"]
    print(f"tau (ignited): min={ok.min():.3e}  max={ok.max():.3e}")
    print("duplicate (T0,P,phi):", int(
        df.duplicated(["T0", "P_atm", "phi"]).sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke test: run N random points per set")
    a = ap.parse_args()

    grid, test = make_grid(), make_test()
    assert len(grid) == 36 * 8 * 31 == 8928 and len(test) == 1024
    tag = "smoke_" if a.limit else "raw_"
    if a.limit:
        rng = np.random.default_rng(0)
        grid = grid[rng.choice(len(grid), a.limit, replace=False)]
        test = test[rng.choice(len(test), a.limit, replace=False)]
    run_set(grid, "grid", f"data/{tag}grid.csv")
    run_set(test, "test", f"data/{tag}test.csv")
