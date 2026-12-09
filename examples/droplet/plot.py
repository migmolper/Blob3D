#!/usr/bin/env python3
"""3D drop: equilibrium profiles and interface width vs epsilon.

Reads outputs/sphere-eps-*-{profile,summary}.csv (./run.sh scaling), compares
them with the radial equilibrium in the same container (reference.py), writes
outputs/droplet.png and prints the measured values.
"""
import glob

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from reference import equilibrium


def read(path):
    return np.atleast_1d(
        np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
    )


def tanh_profile(r, inside, outside, r0, width):
    return outside + 0.5 * (inside - outside) * (1.0 - np.tanh((r - r0) / width))


INK, MUTED, GRID, BLUE = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
})

runs = []
for path in glob.glob("outputs/sphere-eps-*-summary.csv"):
    s = read(path)[0]
    p = read(path.replace("summary", "profile"))
    r, rho, _ = equilibrium("sphere", s["epsilon"], s["size"], s["wall"])
    # Same window and same fit as main.cpp
    ref = np.interp(p["r"], r, rho)
    fit, _ = curve_fit(tanh_profile, p["r"], ref,
                       [1.0, 0.0, s["size"], s["width_theory"]])
    runs.append((s, p, ref, fit))
runs.sort(key=lambda run: run[0]["epsilon"])
if not runs:
    raise SystemExit("No sphere-eps-*-summary.csv in outputs/: run ./run.sh scaling")

fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

# Profiles: one hue, darker for larger epsilon
shades = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue", ["#86b6ef", "#2a78d6", "#0d366b"])
ax = axes[0]
for k, (s, p, ref, _) in enumerate(runs):
    ax.plot(p["r"], p["rho"], lw=2, color=shades(k / max(len(runs) - 1, 1)),
            label=rf"$\varepsilon$ = {s['epsilon']:g}")
    ax.plot(p["r"], ref, lw=1, ls="--", color=INK,
            label="radial equilibrium" if k == len(runs) - 1 else None)
ax.set(xlabel=r"$r$", ylabel=r"$\rho^h$ (angular average)", ylim=(0, None))
ax.set_title("3D drop: relaxed profiles", loc="left")
ax.legend()

# Width vs epsilon
eps = np.array([s["epsilon"] for s, *_ in runs])
width = np.array([s["width"] for s, *_ in runs])
width_ref = np.array([fit[3] for *_, fit in runs])
line = np.array([0.0, 1.1 * eps.max()])
ax = axes[1]
ax.plot(line, 2 * np.sqrt(2) * line, color=MUTED, lw=1.5, ls="--",
        label=r"flat interface, $2\sqrt{2}\,\varepsilon$")
ax.plot(eps, width_ref, "s", ms=8, mfc="none", mec=INK,
        label="radial equilibrium")
ax.plot(eps, width, "o", ms=8, color=BLUE, label="blob method")
ax.set(xlim=(0, line[1]), ylim=(0, None), xlabel=r"$\varepsilon$",
       ylabel=r"interface width $\ell$")
ax.set_title(r"3D drop: width vs $\varepsilon$", loc="left")
ax.legend()
fig.savefig("outputs/droplet.png", dpi=200)

print("blob method | radial equilibrium")
print("epsilon  l/(2 sqrt2 eps)    rho_in             rho_out            "
      "r0                 converged")
for s, _, _, fit in runs:
    l0 = s["width_theory"]
    print(f"{s['epsilon']:<7g}  {s['width'] / l0:.4f} | {fit[3] / l0:.4f}    "
          f"{s['plateau']:.4f} | {fit[0]:.4f}    {s['vapour']:.4f} | {fit[1]:.4f}"
          f"    {s['position']:.4f} | {fit[2]:.4f}    {bool(s['converged'])}")
if len(eps) > 1:
    slope = lambda w: np.polyfit(np.log(eps), np.log(w), 1)[0]
    print(f"log-log exponent of l(epsilon): {slope(width):.3f} | "
          f"{slope(width_ref):.3f}  (flat interface: 1)")
