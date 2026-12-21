# Literature sanity check (not a validation)

**Source:** Baranyshyn et al., Fire 2024, 7(2), 43, DOI 10.3390/fire7020043, Table 2. 13 points, phi = 1 and 2, T >= 1150 K, P <= ~6 atm, one lab.

**Method:** Cantera OH-5% onset (const-P adiabatic, same tolerances as the dataset), compared with the reported tau. The OH-onset definition is earlier than max dT/dt by 2-25% in these runs; const-V vs const-P OH onset differ by <= ~1%.

| Comparison | within +-25% | within +-15% | ratio < 1 |
|---|---|---|---|
| Cantera OH / exp tau_pressure | 9/13 | 5/13 | 10/13 |
| Cantera OH / exp tau_OH | 8/13 | not computed | not computed |

Outliers (vs tau_pressure): ratio 0.47 (1570 K, 1 atm); about 0.7 for three phi=1 rows near 3 atm. Against tau_OH, the three ~3 atm phi=1 rows are lower still (0.40, 0.50, 0.32).

**Reading:** within ~25% at 9 of 13 points <= 6 atm against tau_pressure, with a tendency to predict shorter tau. Nothing here validates the mechanism above ~6 atm or below 1150 K, and 13 points from one lab cannot establish mechanism accuracy. Validity range of `h2o2.yaml` (extracted from GRI-Mech 3.0) is unverified; check the GRI site before citing a range.