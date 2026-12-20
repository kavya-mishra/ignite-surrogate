import pandas as pd

f = pd.read_csv("data/raw_fineP.csv")
g = pd.read_csv("data/raw_grid.csv")
print(f.shape, list(f.columns) == list(g.columns))
print(f.status.value_counts().to_string())
print("t_max_used>10:", int((f.t_max_used > 10).sum()))
bad = 0
for _, s in f.groupby(["P_atm", "phi"]):
    if not s.sort_values("T0").tau.is_monotonic_decreasing:
        bad += 1
print("non-monotonic (P, phi) pairs:", bad,
      "of", f.groupby(["P_atm", "phi"]).ngroups)
