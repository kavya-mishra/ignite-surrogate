"""Zero-D H2-air autoignition with Cantera.

tau is defined as the time of maximum dT/dt (constant-pressure, adiabatic reactor).
"""
from dataclasses import dataclass
import numpy as np
import cantera as ct

MECH = "h2o2.yaml"
OXIDISER = "O2:1, N2:3.76"


@dataclass
class IgnitionResult:
    tau: float          # seconds (nan if not ignited)
    status: str         # "ignited" | "censored" | "failed"
    n_steps: int
    t: np.ndarray       # time history
    T: np.ndarray       # temperature history


def ignition_delay(T0, P_atm, phi, mech=MECH, t_max=1.0,
                   rtol=1e-9, atol=1e-15, frac_stop=0.95, max_steps=200_000):
    """Return IgnitionResult for one condition.

    Stops once T has risen by frac_stop of the adiabatic-equilibrium rise
    (so the dT/dt peak is safely inside the record), or at t_max (censored).
    """
    try:
        gas = ct.Solution(mech)
        gas.TP = T0, P_atm * ct.one_atm
        gas.set_equivalence_ratio(phi, "H2", OXIDISER)

        # adiabatic equilibrium temperature at constant H,P (on a copy)
        eq = ct.Solution(mech)
        eq.TPX = gas.TPX
        eq.equilibrate("HP")
        T_target = T0 + frac_stop * (eq.T - T0)

        reactor = ct.IdealGasConstPressureReactor(
            gas, energy="on", clone=False)
        sim = ct.ReactorNet([reactor])
        sim.rtol, sim.atol = rtol, atol

        t, T = [0.0], [T0]
        while sim.time < t_max and len(t) < max_steps:
            sim.step()
            t.append(sim.time)
            T.append(reactor.T)
            if reactor.T >= T_target:
                break
        t, T = np.array(t), np.array(T)

        if T[-1] < T_target:                     # never got there
            status = "censored" if sim.time >= t_max else "failed"
            return IgnitionResult(np.nan, status, len(t) - 1, t, T)

        dTdt = np.diff(T) / np.diff(t)
        k = int(np.argmax(dTdt))
        tau = 0.5 * (t[k] + t[k + 1])            # midpoint of steepest step
        return IgnitionResult(tau, "ignited", len(t) - 1, t, T)

    except ct.CanteraError:
        return IgnitionResult(np.nan, "failed", 0, np.array([]), np.array([]))


if __name__ == "__main__":
    r = ignition_delay(1200.0, 1.0, 1.0)
    print(
        f"status={r.status}  tau={r.tau:.4e} s  steps={r.n_steps}  T_end={r.T[-1]:.1f} K")
