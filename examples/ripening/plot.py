#!/usr/bin/env python3
"""Ostwald ripening: radii, number of drops and vapour.

Usage: python3 plot.py [name]    (default: pair)

Reads outputs/<name>-{history,drops,summary}.csv and writes
outputs/<name>.png with
  - the radius r0 of every drop against time (dissolved drops end at 0),
  - the number of drops and <r>^3 - <r>^3(0) against time, with a straight
    line through the data as the LSW guide (<r>^3 grows linearly in time for
    diffusion-limited coarsening of many drops),
  - the vapour level of each drop against 4 eps sigma / r0 (Gibbs-Thomson).
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

name = sys.argv[1] if len(sys.argv) > 1 else "pair"


def read(path):
    return np.atleast_1d(
        np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
    )


h = read(f"outputs/{name}-history.csv")
d = read(f"outputs/{name}-drops.csv")
try:
    s = read(f"outputs/{name}-summary.csv")[0]
except OSError:  # run still going: no summary yet
    s = None

INK, MUTED, GRID, BLUE = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
})

fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

# Radii: one hue, darker for the larger initial radius
ids = np.unique(d["drop"])
R0 = np.array([d["initial_radius"][d["drop"] == k][0] for k in ids])
shades = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue", ["#9cc2ef", "#2a78d6", "#0d366b"])
span = max(R0.max() - R0.min(), 1e-12)
ax = axes[0]
for k, r_init in zip(ids, R0):
    dk = d[d["drop"] == k]
    ax.plot(dk["time"], dk["r0"], lw=1.5,
            color=shades((r_init - R0.min()) / span),
            label=f"R = {r_init:.2f}" if len(ids) <= 6 else None)
if s is not None:
    ax.axhline(s["final_radius"], color=MUTED, lw=1, ls="--",
               label=r"$R_f$ (all the mass)")
ax.set(xlabel=r"$t$", ylabel=r"radius $r_0$", ylim=(0, None))
ax.set_title("Drop radii", loc="left")
ax.legend()

# Number of drops and <r>^3
ax = axes[1]
ax.plot(h["time"], h["mean_radius3"] - h["mean_radius3"][0], lw=2, color=BLUE,
        label=r"$\langle r^3\rangle - \langle r^3\rangle_0$")
grow = h["time"] > 0
if grow.sum() >= 2:
    k = np.polyfit(h["time"][grow], h["mean_radius3"][grow] - h["mean_radius3"][0], 1)
    ax.plot(h["time"], np.polyval(k, h["time"]), ":", color=MUTED, lw=1,
            label=f"linear (rate {k[0]:.3g})")
ax.set(xlabel=r"$t$")
ax.set_title("Coarsening", loc="left")
ax.legend(loc="upper left")
ax2 = ax.twinx()
ax2.step(h["time"], h["n_drops"], where="post", color=INK, lw=1.5)
ax2.set_ylabel("number of drops")
ax2.set_ylim(0, h["n_drops"].max() + 0.5)
ax2.spines["right"].set_visible(True)
ax2.grid(False)

# Vapour against Gibbs-Thomson
ax = axes[2]
alive = (d["alive"] == 1) & (d["time"] > 0)
if alive.any():
    ax.scatter(d["vapour_theory"][alive], d["vapour"][alive], s=6,
               c=d["time"][alive], cmap=shades, label="tanh fit")
    lim = max(d["vapour_theory"][alive].max(), d["vapour"][alive].max())
    ax.plot([0, lim], [0, lim], "--", color=MUTED, lw=1, label="equal")
    ax.legend()
ax.set(xlabel=r"$4\varepsilon\sigma / r_0$", ylabel="vapour level of the fit")
ax.set_title("Gibbs-Thomson", loc="left")

fig.savefig(f"outputs/{name}.png", dpi=200)
print(f"wrote outputs/{name}.png")

for k, r_init in zip(ids, R0):
    dk = d[d["drop"] == k]
    gone = dk["alive"] == 0
    end = f"dissolved at t = {dk['time'][gone][0]:g}" if gone.any() \
        else f"r0 = {dk['r0'][-1]:.4f}"
    print(f"drop {k}: R = {r_init:.3f}  {end}")
if s is not None:
    print(f"final radius Rf = {s['final_radius']:.4f}  r0/Rf = "
          f"{s['r0'] / s['final_radius']:.4f}  drops = {s['n_final']}  "
          f"converged = {bool(s['converged'])}")
