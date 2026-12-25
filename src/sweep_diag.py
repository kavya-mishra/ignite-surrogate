import numpy as np
from scipy.stats import qmc
from sweep import run_set, P_GRID

# distinct from 12345 (test) and 54321 (val)
SEED_DIAG = 777


def make_diag(m=10, seed=SEED_DIAG):
    s = qmc.Sobol(d=3, scramble=True, seed=seed).random_base2(m=m)
    T = 900 + 700 * s[:, 0]
    phi = 0.5 + 1.5 * s[:, 1]
    P = P_GRID[np.minimum(
        (s[:, 2] * len(P_GRID)).astype(int), len(P_GRID) - 1)]
    return np.column_stack([T, P, phi])


if __name__ == "__main__":
    pts = make_diag()
    assert len(pts) == 1024 and np.isin(pts[:, 1], P_GRID).all()
    run_set(pts, "diagP", "data/raw_diagP.csv")
