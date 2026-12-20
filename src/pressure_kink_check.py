import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from ignition import ignition_delay

P_grid = np.logspace(0, 1, 40)          # 1-10 atm
rows = []
for T0 in (1000, 1100, 1200):
    for phi in (0.5, 1.0, 2.0):
        for P in P_grid:
            r = ignition_delay(T0, P, phi, t_max=10.0)
            t, T = np.asarray(r.t), np.asarray(r.T)
            # non-uniform steps handled by gradient
            dTdt = np.gradient(T, t)
            pk, _ = find_peaks(dTdt, prominence=0.10 * dTdt.max())
            h = np.sort(dTdt[pk])[::-1]
            rows.append(dict(T0=T0, P=P, phi=phi, tau=r.tau, status=r.status,
                             n_peaks=len(pk),
                             ratio2=(h[1] / h[0]) if len(h) > 1 else 0.0))

df = pd.DataFrame(rows)
df.to_csv("data/pressure_kink_check.csv", index=False)
print(df.groupby(["T0", "phi"]).agg(max_peaks=("n_peaks", "max"),
                                    max_ratio2=("ratio2", "max")))
# tau jumps between neighbouring P (log-space)
df["dlog_tau"] = df.groupby(["T0", "phi"])["tau"].transform(
    lambda s: np.log10(s).diff().abs())
print(df.nlargest(8, "dlog_tau")[["T0", "P", "phi", "tau", "dlog_tau"]])
