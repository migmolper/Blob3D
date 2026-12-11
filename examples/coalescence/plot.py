#!/usr/bin/env python3
"""Coalescence of two drops: neck, shape and axial profiles.

Usage: python3 plot.py [name]    (default: pair)

Reads outputs/<name>-{history,axial,summary}.csv and writes
outputs/<name>.png with
  - neck radius against time, on log-log axes, with the sintering slopes
    t^{1/5} (volume diffusion) and t^{1/7} (surface diffusion) as guides,
  - length and aspect ratio against time, with the merged sphere as reference,
  - axial profiles rho^h(x) at the output steps.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

name = sys.argv[1] if len(sys.argv) > 1 else "pair"


def read(path):
    return np.atleast_1d(
        np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
    )


h = read(f"outputs/{name}-history.csv")
ax_data = read(f"outputs/{name}-axial.csv")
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

# Neck radius (log-log), from the first step with a neck
ax = axes[0]
neck = (h["time"] > 0) & (h["neck_radius"] > 0)
if neck.any():
    t, r = h["time"][neck], h["neck_radius"][neck]
    ax.loglog(t, r, "o-", ms=3, lw=1.5, color=BLUE, label="blob method")
    for p, ls in ((1 / 5, "--"), (1 / 7, ":")):
        ax.loglog(t, r[0] * (t / t[0]) ** p, ls, color=MUTED, lw=1,
                  label=rf"$t^{{1/{round(1 / p)}}}$")
    ax.legend()
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set(xlabel=r"$t$", ylabel="neck radius")
ax.set_title("Neck growth", loc="left")

# Shape: length / (2 Rf) and aspect ratio
ax = axes[1]
R_f = s["merged_radius"] if s is not None else None
if R_f:
    ax.plot(h["time"], h["length"] / (2 * R_f), lw=2, color=BLUE,
            label=r"length / $2R_f$")
ax.plot(h["time"], h["aspect"], lw=2, color=INK, label="aspect ratio")
ax.axhline(1.0, color=MUTED, lw=1, ls="--", label="one sphere")
ax.set(xlabel=r"$t$", ylim=(0.8, None))
ax.set_title("Shape", loc="left")
ax.legend()

# Axial profiles: one hue, darker later
ax = axes[2]
steps = np.unique(ax_data["step"])
shades = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue", ["#c9ddf6", "#2a78d6", "#0d366b"])
for k, step in enumerate(steps):
    d = ax_data[ax_data["step"] == step]
    first_or_last = k in (0, len(steps) - 1)
    ax.plot(d["x"], d["rho"], lw=2 if first_or_last else 1,
            color=shades(k / max(len(steps) - 1, 1)),
            label=f"t = {d['time'][0]:g}" if first_or_last else None)
ax.set(xlabel=r"$x$ (axis through both centres)", ylabel=r"$\rho^h$",
       ylim=(0, None))
ax.set_title("Axial profiles", loc="left")
ax.legend()

fig.savefig(f"outputs/{name}.png", dpi=200)
print(f"wrote outputs/{name}.png")

if s is not None:
    print(f"merged radius Rf = {s['merged_radius']:.4f}")
    print(f"final: r0/Rf = {s['r0'] / s['merged_radius']:.4f}  "
          f"l/(2 sqrt2 eps) = {s['width'] / s['width_theory']:.4f}  "
          f"aspect = {s['aspect']:.4f}  converged = {bool(s['converged'])}")
if neck.sum() >= 4:
    early = slice(0, max(4, neck.sum() // 3))
    slope = np.polyfit(np.log(t[early]), np.log(r[early]), 1)[0]
    print(f"early neck growth exponent: {slope:.3f} "
          "(volume diffusion 0.2, surface diffusion 0.143)")
