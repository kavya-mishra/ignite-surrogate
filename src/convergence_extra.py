import numpy as np
import pandas as pd
from ignition import ignition_delay

cases = [(900.0, 1.0, 0.5), (1000.0, 50.0, 0.5), (1600.0, 1.0, 2.0),
         (900.0, 50.0, 2.0), (1100.0, 10.0, 1.0)]
tols = [(1e-6, 1e-12), (1e-8, 1e-14), (1e-9, 1e-15),
        (1e-10, 1e-16), (1e-12, 1e-18)]
rows = []
for T0, P, phi in cases:
    ref = ignition_delay(T0, P, phi, t_max=10.0, rtol=1e-12, atol=1e-18)
    for rtol, atol in tols:
        r = ignition_delay(T0, P, phi, t_max=10.0, rtol=rtol, atol=atol)
        rows.append(dict(T0=T0, P=P, phi=phi, rtol=rtol, tau=r.tau, status=r.status,
                         n_steps=r.n_steps, rel_err_vs_ref=abs(r.tau - ref.tau) / ref.tau))
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.to_string(index=False, float_format=lambda x: f"{x:.4e}"))
df.to_csv("data/convergence_extra.csv", index=False)
