import numpy as np
import pandas as pd
from ignition import ignition_delay

cases = [(960.0, 1.0, 1.0), (980.0, 1.0, 1.0), (1000.0, 1.0, 1.0),
         (1200.0, 10.0, 1.0), (1600.0, 50.0, 1.0)]
tols = [(1e-6, 1e-12), (1e-8, 1e-14), (1e-9, 1e-15),
        (1e-10, 1e-16), (1e-12, 1e-18)]
rows = []

for T0, P, phi in cases:
    ref = ignition_delay(T0, P, phi, t_max=1.0, rtol=1e-12, atol=1e-18).tau
    for rtol, atol in tols:
        r = ignition_delay(T0, P, phi, t_max=1.0, rtol=rtol, atol=atol)
        rows.append(dict(T0=T0, P=P, phi=phi, rtol=rtol, atol=atol, tau=r.tau,
                         status=r.status, n_steps=r.n_steps,
                         rel_err_vs_ref=abs(r.tau - ref) / ref))
    # frac_stop and t_max at default tolerances
    for fs in [0.90, 0.95, 0.99]:
        r = ignition_delay(T0, P, phi, t_max=1.0, frac_stop=fs)
        rows.append(dict(T0=T0, P=P, phi=phi, rtol=1e-9, atol=1e-15, tau=r.tau,
                         status=f"frac_stop={fs}", n_steps=r.n_steps,
                         rel_err_vs_ref=abs(r.tau - ref) / ref))
    for tm in [0.5, 2.0]:
        r = ignition_delay(T0, P, phi, t_max=tm)
        rows.append(dict(T0=T0, P=P, phi=phi, rtol=1e-9, atol=1e-15, tau=r.tau,
                         status=f"t_max={tm}:{r.status}", n_steps=r.n_steps,
                         rel_err_vs_ref=abs(r.tau - ref) / ref))

df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.to_string(index=False, float_format=lambda x: f"{x:.4e}"))
df.to_csv("data/convergence.csv", index=False)
