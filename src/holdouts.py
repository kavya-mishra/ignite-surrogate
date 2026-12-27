import numpy as np

MLP_PARAMS = dict(hidden_layer_sizes=(64, 64, 32), activation="tanh", solver="adam",
                  learning_rate_init=1e-3, alpha=1e-5, batch_size=128)
MAX_EPOCHS, PATIENCE = 2000, 150

HOLDOUTS = {
    "B1_T1100-1200_interior": lambda d: (d.T0 >= 1100) & (d.T0 <= 1200),
    "B2_T<=1000_edge": lambda d: d.T0 <= 1000,
    "B3_P>=30_edge": lambda d: d.P_atm >= 30,
    "B4_P5-10_interior": lambda d: (d.P_atm >= 5) & (d.P_atm <= 10),
    "B5_phi>=1.6_edge": lambda d: d.phi >= 1.599,
}


def split_val(va, seed=2026):
    """A: early stopping. B: threshold calibration. Fixed seed, disjoint halves."""
    idx = np.random.default_rng(seed).permutation(len(va))
    h = len(va) // 2
    return va.iloc[idx[:h]], va.iloc[idx[h:]]
