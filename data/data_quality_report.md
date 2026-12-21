# Data quality report

**Setup:** Cantera 3.2.0, `h2o2.yaml`, ideal-gas constant-pressure adiabatic reactor, rtol 1e-9, atol 1e-15, stop at 95% of the adiabatic-equilibrium T rise. Label = tau at max dT/dt (midpoint of the step). t_max = 10 s, one retry at 100 s before "censored".

## Datasets
| Set | Rows | Design |
|---|---|---|
| grid | 8928 | T 900-1600 K step 20 (36) x P = 1,2,3,5,10,20,30,50 atm (8) x phi 0.5-2.0 step 0.05 (31) |
| test | 1024 | scrambled Sobol, seed 12345: T, phi uniform, P log-uniform 1-50 atm (off-lattice) |
| fineP | 3348 | same T/phi lattice, P = 1.5, 4, 7 atm (probe only; added after the pressure kink check, before any model training) |

## Checks passed
- Status: all rows ignited in all three sets; 0 NaN tau, 0 tau <= 0, 0 duplicate (T0, P, phi) within each set; no retries triggered (t_max_used = 10 s everywhere).
- Four regression points reproduce exactly (rel diff 0).
- tau strictly decreasing in T for all 248 (P, phi) pairs in grid and all 93 in fineP.
- tau range: grid 3.699e-7 s (1600 K, 50 atm, phi 1.10) to 0.3599 s (900 K, 2 atm, phi 0.5); fineP 1.42e-6 to 0.3705 s.
- Integration steps (grid): min 782, median 1181, max 2037.

## Findings
- tau(P) is non-monotonic near ~1000-1200 K (explosion-limit crossover). Pressure kink check: 360 runs (1000/1100/1200 K, 40 log-spaced P in 1-10 atm, phi 0.5/1/2), every run has one dT/dt peak at 10% prominence. Steepest local slope d(log tau)/d(log P) is roughly 10 (rough estimate), near 1.5-1.8 atm at 1000 K and ~4 atm at 1100 K.
- The 8-P grid does not resolve these transitions; fineP exists to measure that.
- One fineP row exceeds the grid tau maximum (900 K, 1.5 atm, phi 0.5: 0.3705 vs 0.3599 s).
- Label noise: tau is a step midpoint; convergence runs show ~1e-5 to 5e-4 relative noise (worst at 1600 K, 1 atm, phi 2).

## Not checked
- dT/dt peak count outside 1000-1200 K / 1-10 atm.
- The retry, censored and failed code paths never ran, so they are untested.
- Cross-set duplicates (test is off-lattice; fineP P values are disjoint from grid by construction).