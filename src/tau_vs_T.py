import numpy as np
import matplotlib.pyplot as plt
from ignition import ignition_delay

Ts = np.arange(900, 1601, 20)
pressures = [1, 10, 50]
fig, ax = plt.subplots(figsize=(6, 4.5))
for P in pressures:
    taus, ok = [], []
    for T0 in Ts:
        r = ignition_delay(float(T0), P, 1.0, t_max=1.0)
        taus.append(r.tau)
        ok.append(r.status)
    taus = np.array(taus)
    print(f"P={P} atm: statuses={set(ok)}; tau(900K)={taus[0]:.3e}, "
          f"tau(1100K)={taus[Ts == 1100][0]:.3e}, tau(1600K)={taus[-1]:.3e}")
    ax.semilogy(1000 / Ts, taus, "o-", ms=3, label=f"{P} atm")
ax.set_xlabel("1000 / T0  (1/K)")
ax.set_ylabel("tau (s)")
ax.set_title("H2-air, phi = 1, const-P adiabatic")
ax.legend()
plt.tight_layout()
plt.savefig("tau_vs_T.png", dpi=150)
plt.show()
