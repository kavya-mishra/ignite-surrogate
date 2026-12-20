import numpy as np
import cantera as ct
from ignition import ignition_delay

MPA_TO_ATM = 9.869
# (phi, P_MPa, T_K, tau_OH_us, tau_pressure_us) from Table 2, Baranyshyn et al., Fire 2024, 7(2), 43
rows = [
    (1.0, 0.11, 1570, 14, 16), (1.0, 0.11, 1380, 17, 17), (1.0, 0.10, 1260, 33, 34),
    (1.0, 0.10, 1150, 57, 59), (1.0, 0.30, 1500, 9, 5),   (1.0, 0.27, 1420, 11, 8),
    (1.0, 0.32, 1320, 24, 11), (1.0, 0.59, 1300, 7, 7),   (1.0, 0.57, 1180, 21, 22),
    (2.0, 0.29, 1490, 6, 5),   (2.0, 0.35, 1310, 9, 8),   (2.0, 0.60, 1360, 5, 5),
    (2.0, 0.59, 1250, 10, 8),
]


def oh_onset(T0, P_atm, phi, const_v, t_end, frac=0.05):
    """First time OH mole fraction reaches frac * its peak (peak over [0, t_end])."""
    gas = ct.Solution("h2o2.yaml")
    gas.TP = T0, P_atm * ct.one_atm
    gas.set_equivalence_ratio(phi, "H2", "O2:1, N2:3.76")
    cls = ct.IdealGasReactor if const_v else ct.IdealGasConstPressureReactor
    r = cls(gas, energy="on", clone=False)
    sim = ct.ReactorNet([r])
    sim.rtol, sim.atol = 1e-9, 1e-15
    iOH = gas.species_index("OH")
    t, x = [0.0], [r.thermo.X[iOH]]
    while sim.time < t_end:
        sim.step()
        t.append(sim.time)
        x.append(r.thermo.X[iOH])
    t, x = np.array(t), np.array(x)
    ipk = int(np.argmax(x))
    if ipk >= len(x) - 1:
        return np.nan            # peak not inside the window -> unresolved
    k = int(np.argmax(x >= frac * x[ipk]))
    return t[k-1] + (frac*x[ipk] - x[k-1]) * (t[k]-t[k-1]) / (x[k]-x[k-1])


print(f"{'phi':>4} {'P_atm':>6} {'T':>6} | {'exp_OH':>9} {'exp_P':>9} | {'CP_dTdt':>9} {'CP_OH5%':>9} {'CV_OH5%':>9} | CP/OH  CV/OH  CP/P")
for phi, P_mpa, T, tOH_us, tP_us in rows:
    P = P_mpa * MPA_TO_ATM
    tOH, tP = tOH_us * 1e-6, tP_us * 1e-6
    res = ignition_delay(T, P, phi, t_max=1.0)
    t_end = 20.0 * res.tau
    cp = oh_onset(T, P, phi, False, t_end)
    cv = oh_onset(T, P, phi, True, t_end)
    print(f"{phi:4.1f} {P:6.2f} {T:6.0f} | {tOH:9.2e} {tP:9.2e} | {res.tau:9.2e} {cp:9.2e} {cv:9.2e} | "
          f"{cp/tOH:5.2f} {cv/tOH:5.2f} {cp/tP:5.2f}")
