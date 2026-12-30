IGNITE-SURROGATE

Can a small ML model stand in for a chemistry solver when predicting hydrogen–air ignition delay? And if it can, will it tell me when it's likely to be wrong?

The first question turned out to be much easier than the second.

Setup
Reference solver: Cantera 3.2.0 with the bundled h2o2.yaml mechanism (the H2/O2 subset of GRI-Mech 3.0)
Reactor: 0-D, adiabatic, constant pressure, ideal gas. Oxidiser is O2:1, N2:3.76
Ignition delay: time of maximum dT/dt
Range: 900–1600 K, 1–50 atm, φ = 0.5–2.0
Solver tolerances: rtol 1e-9, atol 1e-15. The worst case in my convergence check was about 5e-4 relative error

The models are trained on a regular grid of 8,928 simulations. Validation and test sets are separate off-grid Sobol samples of 1,024 points each. The test set was evaluated once.

Results on the test set

Relative error in ignition delay, compared with Cantera:

Model	Median	95th percentile	Max
Dummy	208%	6909%	16847%
Gradient boosting	11.4%	42.7%	553%
MLP (64-64-32)	0.88%	2.44%	5.1%
5-MLP ensemble	0.23%	0.79%	3.8%

Gradient boosting fit the grid points well (0.9% median) but did poorly between them. A piecewise-constant model is a bad match for this surface.

Leaving regions out

I retrained the ensemble five times, each time hiding one block of operating conditions.

Held-out block	Median	95th percentile
T 1100–1200 K (interior)	0.8%	2.0%
T ≤ 1000 K (cold edge)	16.8%	50.2%
P ≥ 30 atm (edge)	2.4%	13.1%
P 5–10 atm (interior)	0.4%	1.2%
φ ≥ 1.6 (edge)	1.7%	7.2%

The cold edge is the clear failure. It is the side that runs towards the crossover region, where the chemistry changes behaviour.

Can the errors be flagged?

I compared two detectors: distance to the nearest training point, and disagreement between ensemble members. A prediction counts as bad if its error is above 10%.

On the cold block, both separate bad predictions well (AUROC 0.99).
On the high-pressure and rich blocks they are weaker (AUROC 0.83–0.99).
Distance flagged every high-pressure point, although the median error there was only 2.4%. Being far from the training data does not always mean being wrong.
On the ordinary test set there were no errors above 10%, so there was nothing bad to catch.

Trust map

One warning: single models are unreliable to quote when extrapolating. On the cold block, the median error of individual members ranged from 10% to 26% depending on the seed and bootstrap sample.

Speed

Measured on 1,000 conditions against sequential Cantera (about 51 ms per simulation):

Model	Batch	One point at a time
MLP	6,500×	35×
5-MLP ensemble	1,300×	6.6×

Training time is not included, and I did not compare against parallel Cantera. Generating the training grid takes several minutes of solver time, so the surrogate only pays off if you need many predictions.

Comparison with experiments

I compared against 13 points from Baranyshyn et al. (Fire, 2024). Using the pressure-based experimental delays, Cantera and the surrogate were each within ±25% on 11 of them. The surrogate stayed within 0.6% of Cantera at all 13, so the disagreement with experiment comes from the simulation side or the measurements, not the ML.

One point (1570 K, 1.09 atm, φ = 1) is well off, and I don't yet know why. Experimental uncertainties are not included, so treat this as a sanity check rather than a validation.

Experimental comparison

Running it

I used Python 3.12.10, Cantera 3.2.0, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1 and SciPy 1.18.1, plus Matplotlib.

The code is in src/:

ignition.py, sweep.py: single simulation and grid sweep
train.py, train_mlp.py: gradient boosting and MLP
structured_holdout.py, train_ensembles.py, trust_eval.py: held-out regions and detectors
train_full_ensemble.py, final_test.py: final models and test evaluation
benchmark.py, experimental_comparison.py: timing and literature comparison

There is no single command that rebuilds everything yet.

Limitations
A 0-D reactor says nothing about flames, mixing or geometry.
The surrogate inherits whatever the mechanism gets wrong.
Hyperparameters were chosen on validation data covering the whole range, including regions later held out.
The detectors are warnings, not guarantees.
