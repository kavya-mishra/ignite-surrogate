import time
import numpy as np
from ignition import ignition_delay

rng = np.random.default_rng(0)
n = 20
T = rng.uniform(900, 1600, n)
P = np.exp(rng.uniform(0, np.log(50), n))
phi = rng.uniform(0.5, 2.0, n)

times, statuses = [], []
for a, b, c in zip(T, P, phi):
    s = time.perf_counter()
    r = ignition_delay(a, b, c, t_max=10.0)
    times.append(time.perf_counter() - s)
    statuses.append(r.status)

print(f"mean {np.mean(times):.3f} s/sim | slowest {max(times):.2f} s")
print(
    f"est. 8928 sims: {np.mean(times)*8928/60:.1f} min | +1000 test: {np.mean(times)*1000/60:.1f} min")
print(set(statuses))
