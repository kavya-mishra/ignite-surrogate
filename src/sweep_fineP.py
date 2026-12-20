import numpy as np
from sweep import run_set, make_grid, T_GRID, PHI_GRID, P_GRID

P_FINE = np.array([1.5, 4.0, 7.0])
assert not np.isin(P_FINE, P_GRID).any()      # must not overlap the main grid


def make_fineP():
    T, P, phi = np.meshgrid(T_GRID, P_FINE, PHI_GRID, indexing="ij")
    return np.column_stack([T.ravel(), P.ravel(), phi.ravel()])


if __name__ == "__main__":
    pts = make_fineP()
    assert len(pts) == 36 * 3 * 31 == 3348
    run_set(pts, "fineP", "data/raw_fineP.csv")
