import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

g = pd.read_csv("data/raw_grid.csv", float_precision="round_trip")
t = pd.read_csv("data/raw_test.csv", float_precision="round_trip")

# 1. Regression: these four were computed earlier with the same settings
ref = {(960.0, 1.0, 1.0): 0.0030117007227621184, (980.0, 1.0, 1.0): 0.0005748677175316255,
       (1000.0, 1.0, 1.0): 0.000311982390084276, (1200.0, 1.0, 1.0): 4.5344543610212324e-05}
print("== regression ==")
for (T, P, phi), tau0 in ref.items():
    row = g[(g.T0 == T) & (g.P_atm == P) & np.isclose(g.phi, phi)]
    tau = row["tau"].iloc[0]
    print(
        f"T={T:.0f} P={P:.0f} phi={phi}: tau={tau!r} rel diff={abs(tau - tau0) / tau0:.2e}")

# 2. Basic sanity
print("\n== sanity ==")
for name, d in [("grid", g), ("test", t)]:
    print(name, "| status:", d["status"].value_counts().to_dict(),
          "| NaN tau:", int(d["tau"].isna().sum()),
          "| tau<=0:", int((d["tau"] <= 0).sum()),
          "| t_max_used:", sorted(d["t_max_used"].unique()),
          "| n_steps min/med/max:", d["n_steps"].min(), int(d["n_steps"].median()), d["n_steps"].max())
print("grid unique T/P/phi:", g.T0.nunique(),
      g.P_atm.nunique(), g.phi.nunique())
print("test ranges  T:", t.T0.min().round(1), t.T0.max().round(1),
      "| P:", t.P_atm.min().round(2), t.P_atm.max().round(2),
      "| phi:", t.phi.min().round(3), t.phi.max().round(3))

# 3. Is tau monotone decreasing in T at fixed (P, phi)? Report, don't delete.
viol = []
for (P, phi), d in g.sort_values("T0").groupby(["P_atm", "phi"]):
    bad = d[d["tau"].diff() >= 0]
    for _, r in bad.iterrows():
        viol.append((P, phi, r["T0"], r["tau"]))
print(f"\n== tau not decreasing with T: {len(viol)} cases ==")
for v in viol[:10]:
    print("  P=%g phi=%.2f T=%.0f tau=%.3e" % v)

# 4. Where are the extremes?
for label, i in [("min", g.tau.idxmin()), ("max", g.tau.idxmax())]:
    r = g.loc[i]
    print(
        f"tau {label}: {r.tau:.3e} at T={r.T0:.0f} P={r.P_atm:.0f} phi={r.phi:.2f}")

# 5. Plots
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
d = g[np.isclose(g.phi, 1.0)]
for P, dd in d.groupby("P_atm"):
    ax[0, 0].semilogy(1000 / dd.T0, dd.tau, label=f"{P:g} atm")
ax[0, 0].set(xlabel="1000/T (1/K)", ylabel="tau (s)", title="phi=1")
ax[0, 0].legend(fontsize=7)

for T in [900, 1000, 1100, 1200, 1400, 1600]:
    dd = d[d.T0 == T].sort_values("P_atm")
    ax[0, 1].loglog(dd.P_atm, dd.tau, marker="o", ms=3, label=f"{T} K")
ax[0, 1].set(xlabel="P (atm)", ylabel="tau (s)", title="phi=1")
ax[0, 1].legend(fontsize=7)

d10 = g[g.P_atm == 10.0]
for T in [900, 1000, 1200, 1600]:
    dd = d10[d10.T0 == T].sort_values("phi")
    ax[0, 2].semilogy(dd.phi, dd.tau, label=f"{T} K")
ax[0, 2].set(xlabel="phi", ylabel="tau (s)", title="P=10 atm")
ax[0, 2].legend(fontsize=7)

pv = d.pivot(index="P_atm", columns="T0", values="tau")
m = ax[1, 0].pcolormesh(pv.columns.values, np.arange(
    len(pv.index)), np.log10(pv.values), shading="nearest")
ax[1, 0].set_yticks(np.arange(len(pv.index)))
ax[1, 0].set_yticklabels([f"{p:g}" for p in pv.index])
ax[1, 0].set(xlabel="T0 (K)", ylabel="P (atm)", title="log10 tau (s), phi=1")
fig.colorbar(m, ax=ax[1, 0])

ax[1, 1].hist(np.log10(g.tau), bins=60, alpha=0.6, label="grid", density=True)
ax[1, 1].hist(np.log10(t.tau), bins=60, alpha=0.6, label="test", density=True)
ax[1, 1].set(xlabel="log10 tau (s)", ylabel="density")
ax[1, 1].legend()
ax[1, 2].axis("off")
plt.tight_layout()
plt.savefig("figures/data_overview.png", dpi=150)
plt.show()
