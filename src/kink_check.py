import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from ignition import ignition_delay

temps = [960.0, 980.0, 1000.0]
fig, ax = plt.subplots(2, 3, figsize=(14, 7))

for j, T0 in enumerate(temps):
    r = ignition_delay(T0, 1.0, 1.0, t_max=1.0)
    t, T = np.asarray(r.t), np.asarray(r.T)
    dt = np.diff(t)
    dTdt = np.diff(T) / dt
    t_mid = 0.5 * (t[:-1] + t[1:])

    # candidate peaks: local maxima on log10(dT/dt), ignore tiny/noisy ones
    y = np.log10(np.clip(dTdt, 1e-3, None))
    pk, _ = find_peaks(y, prominence=0.1)
    pk = pk[dTdt[pk] > 0.01 * dTdt.max()]   # >=1% of global max
    print(
        f"\nT0={T0} K | status={r.status} | tau={r.tau!r} | n_steps={r.n_steps}")
    for i in pk:
        print(f"  peak at t={t_mid[i]:.4e} s, dT/dt={dTdt[i]:.3e} K/s, "
              f"ratio to max={dTdt[i]/dTdt.max():.3f}, T={T[i]:.1f} K")

    ax[0, j].plot(t, T)
    ax[0, j].axvline(r.tau, color="r", ls="--")
    ax[0, j].set_title(f"{T0:.0f} K, 1 atm, phi=1")
    ax[0, j].set_xlabel("t (s)")
    ax[0, j].set_ylabel("T (K)")
    ax[1, j].semilogy(t_mid, np.clip(dTdt, 1e-3, None))
    ax[1, j].axvline(r.tau, color="r", ls="--")
    ax[1, j].plot(t_mid[pk], dTdt[pk], "ko")
    ax[1, j].set_xlabel("t (s)")
    ax[1, j].set_ylabel("dT/dt (K/s)")

plt.tight_layout()
plt.savefig("figures/kink_check.png", dpi=150)
plt.show()
