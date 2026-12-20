import cantera as ct
import matplotlib.pyplot as plt
import numpy as np
from ignition import ignition_delay

r = ignition_delay(1200.0, 1.0, 1.0)
dTdt = np.diff(r.T) / np.diff(r.t)
t_mid = 0.5 * (r.t[:-1] + r.t[1:])

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(r.t, r.T)
ax[0].axvline(r.tau, color="r", ls="--", label=f"tau = {r.tau:.3e} s")
ax[0].set_xlabel("t (s)")
ax[0].set_ylabel("T (K)")
ax[0].legend()

ax[1].semilogy(t_mid, dTdt)
ax[1].axvline(r.tau, color="r", ls="--")
ax[1].set_xlabel("t (s)")
ax[1].set_ylabel("dT/dt (K/s)")

plt.tight_layout()
plt.savefig("figures/single_case.png", dpi=150)
plt.show()


# --- sanity checks ---
print("default call  repr(tau):", repr(r.tau),
      "| status:", r.status, "| n_steps:", r.n_steps)
r2 = ignition_delay(1200.0, 1.0, 1.0, t_max=1.0)
print("t_max=1.0     repr(tau):", repr(r2.tau), "| n_steps:", r2.n_steps)

gas = ct.Solution("h2o2.yaml")
gas.TP = 1200.0, ct.one_atm
gas.set_equivalence_ratio(1.0, "H2", "O2:1, N2:3.76")
gas.equilibrate("HP")
T_eq = gas.T
print("T_eq:", T_eq, "| final T:", r.T[-1])
print("expected stop T:", 1200.0 + 0.95 * (T_eq - 1200.0))

print("all dt > 0:", bool(np.all(np.diff(r.t) > 0)))
n_win = int(np.sum((r.t >= 0.8 * r.tau) & (r.t <= 1.2 * r.tau)))
print("steps in [0.8tau, 1.2tau]:", n_win)
