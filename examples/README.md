# Blob3D examples

| Example | What it shows |
|---------|---------------|
| [`sphere/`](sphere/) | Diffusion of a spherical cloud of blobs confined by a barrier potential. |
| [`tube/`](tube/) | Dirichlet and Neumann boundary conditions enforced by **particle injection / removal** in a circular tube (Pandolfi, Romero & Ortiz 2025, Sec. 5.3). |
| [`droplet/`](droplet/) | Equilibrium interface of the **Cahn–Hilliard** blob method: 3D drop in a closed container, interface width against `ε`. Also 2D drop and 1D profile. |
| [`coalescence/`](coalescence/) | Two **Cahn–Hilliard** drops merge into one: neck growth, shape relaxation and final radius. Sized for a desktop machine (about 5500 blobs). |
| [`ripening/`](ripening/) | **Ostwald ripening** of Cahn–Hilliard drops that never touch: small drops dissolve through the vapour into large ones (Gibbs–Thomson). Two or three drops on a line, or a random cluster in a periodic box. |

Each example is built against an installed Blob3D library (`configure.sh`) and run with `run.sh`.

## tube

The tube `Ω = {r ≤ R, 0 ≤ z ≤ L}` has an inlet at `z = 0` (disc of radius `R`) and an
outlet at `z = L` (disc of radius `R_out`). The lateral wall is impermeable (penalty
barrier, `BC_Tube`). Each end is either

- **Neumann** (`NeumannParticleBC`): `f |A| Δt / m_p` particles are injected (inlet, `f > 0`)
  or removed (outlet, `f < 0`) per step at random positions of a layer of thickness
  `b = sqrt(R Δx)` inside the tube. The fractional remainder is carried over between steps.
- **Dirichlet** (`DirichletParticleBC`): the internal layer is kept at
  `⌊ρ̄ |B_int| / m_p⌋` particles. The end barrier is moved a distance `b` outside the
  tube, so the external half of the layer acts as a particle buffer.

```bash
./configure.sh            # build ./exe
./run.sh                  # Neumann inlet / Neumann outlet (paper pipe example)
./run.sh dirichlet        # Dirichlet ρ_in = ρ0 / Dirichlet ρ_out = 0, starting from an empty tube
./run.sh mixed            # Dirichlet inlet / Neumann outlet
./run.sh neumann -tube_steps 200 -tube_n_initial 8000   # extra options are forwarded
```

Outputs go to `outputs/`: `tube-<k>.vtp` (colour by `birth-time` to see the injected
particles), `tube-history.csv` (particle count, mass and per-boundary injected / removed
particles per step), and `tube-profile.csv` (axial density profile at the final time,
next to the linear steady state of the Dirichlet–Dirichlet problem).

All parameters are listed at the top of [`tube/main.cpp`](tube/main.cpp).

## droplet

A sharp drop (`ρ = 1` in `r < R`, `0` outside) relaxes with the JKO scheme and mobility
`m(ρ) = ρ` (`CahnHilliardEquations`). A flat interface in equilibrium is

    ρ = (1 − tanh((r − r0)/ℓ)) / 2,    ℓ = 2√2 ε.

```bash
./configure.sh            # build ./exe
./run.sh                  # 3D drop
./run.sh scaling          # 3D drop for several ε
python3 plot.py           # after scaling: outputs/droplet.png and table of widths
./run.sh cylinder         # 2D drop (cylinder periodic in z)
./run.sh slab             # 1D profile (slab periodic in y and z)
```

- The drop sits in a **closed container** (`BC_Container`, a penalty wall at `1.5 R`). A
  curved drop has a positive chemical potential `λ ≈ 2σ/R`, so in free space it slowly
  evaporates. `reference.py` solves the radial equilibrium of the drop and its vapour in
  the same container, and `plot.py` compares both.
- The blob width `a = β^{-1/2}` is **fixed**. The one-point quadrature of the double well
  does not penalise wide blobs: in a 1D test with a free `β` the blobs kept widening and
  the profile did not settle on the tanh.
- `scaling` keeps `a`, `dx` and `R` constant. Scaling them with `ε` only rescales the
  same discrete problem and gives `ℓ ∝ ε` trivially.
- The neighbor radius is `5a`. `K_β` decays as `exp(−β r²/2)`, slower than the blob, and
  the radius `3a` of the tube example truncates it too early. With `maxneigh = 2000`
  this limits the 3D lattice to `a/dx ≈ 1.5`.

Outputs: `<name>-<k>.vtp`, `<name>-history.csv`, `<name>-profile.csv` and
`<name>-summary.csv`. All parameters are listed at the top of
[`droplet/main.cpp`](droplet/main.cpp).

## coalescence

Two sharp spheres of radii `R1` and `R2`, a gap `g` apart along `x`, relax with the same
JKO scheme as `droplet`. The mollified densities overlap across the gap, a neck forms and
the pair ends as one drop of radius close to `Rf = (R1³ + R2³)^{1/3}`.

```bash
./configure.sh            # build ./exe (uses ../droplet/droplet.hpp)
./run.sh test             # R = 3, 20 steps: short run to check the setup
./run.sh                  # two drops R = 6, gap 1, ε = 0.8 (about 5500 blobs)
./run.sh unequal          # R = 6 and R = 4
python3 plot.py [name]    # outputs/<name>.png: neck, shape, axial profiles
MPI_P=12 MPI_GRID=3,2,2 ./run.sh   # more ranks
```

- The container is a **capsule** (`BC_Capsule`): the points within `R_c = max(R1, R2) + 3.5`
  of the segment joining the two centres. It holds the pair and the final drop with
  little extra volume, so the vapour takes a similar share of the mass as in `droplet`.
- Diagnostics every step: neck density and neck radius (level `ρ^h = 1/2` in the plane of
  the neck), length along the axis, aspect ratio of the gyration tensor, and the tanh fit
  of the angular average once the drops have merged.
- The run stops when the axial profile changes less than `-pair_tol` in one step **and**
  the aspect ratio is below `1 + -pair_shape_tol`, or after `-pair_steps` steps.
- `plot.py` draws the neck radius against time with the sintering slopes `t^{1/5}`
  (volume diffusion) and `t^{1/7}` (surface diffusion) as guides only: they assume a
  sharp interface and a neck much smaller than the drops.
- Same limits as `droplet`: fixed `a = β^{-1/2} = 1`, neighbor radius `5a`, lattice
  `a/dx = 1.45`.

Outputs: `<name>-<k>.vtp`, `<name>-history.csv`, `<name>-axial.csv` and
`<name>-summary.csv`. All parameters are listed at the top of
[`coalescence/main.cpp`](coalescence/main.cpp).

## ripening

`K` sharp spheres of different radii, a gap `g` apart (surface to surface), relax with the
same JKO scheme as `droplet`. A drop of radius `R` has chemical potential `μ ≈ 2σ/R`, so
the vapour next to it has density (linearising `W` at `ρ = 0`, `W' ≈ ρ/2`)

    ρ_v(R) ≈ 2εμ = 4εσ/R,    σ = 1/(6√2).

The vapour is denser around the small drops: mass diffuses to the large ones, the small
drops shrink and vanish, and the closed system ends as one drop of radius close to
`Rf = (Σ R_i³)^{1/3}`. Unlike `coalescence`, the drops never touch.

```bash
./configure.sh            # build ./exe (uses ../droplet/droplet.hpp)
./run.sh test             # R = 3 and 2, 20 steps: short run to check the setup
./run.sh                  # two drops on a line, R = 5 and 3
./run.sh line3            # three drops on a line, R = 5, 4 and 3
./run.sh cluster          # 8 drops at random in a periodic cube, R in [2.5, 4.5]
python3 plot.py [name]    # outputs/<name>.png: radii, number of drops, vapour
```

- Layouts (`-ripen_layout`): `line` puts the drops on the `x` axis in a **capsule**
  (`BC_Capsule`, as in `coalescence`) of radius `max R_i + margin`; `cluster` places them
  at random (fixed seed, largest first) in a **periodic cube** of side `-ripen_box_length`,
  with no wall (by default the drops, swollen by `g/2`, fill 25% of it; the side is rounded
  up to a multiple of `dx` and to the smallest box the mesh accepts). Distances, centres
  of mass and the split of the vapour use the minimum image. Periodic directions need at
  least 2 MPI ranks each (`MPI_GRID=2,2,2` or larger).
- The gap must be several interface widths `ℓ = 2√2 ε`: the code warns below `2ℓ + 2a`,
  where the tails of the profiles overlap and the drops may coalesce instead.
- Diagnostics every step: each blob belongs to the live drop whose **surface** is closest
  (`|x − c_k| − r_k`), so the vapour is split at the middle of the gaps. For each drop,
  centre of mass, mass, density at the centre and the tanh fit (`r0`, width, plateau,
  vapour level) of the angular average of its blobs, up to half the gap to the nearest
  drop. A drop is **dissolved** when the density at its centre falls below 1/2.
- `plot.py` compares the fitted vapour level of every drop with `4εσ/r0` and draws
  `⟨r³⟩ − ⟨r³⟩₀` with a straight line as a guide only: the LSW law `⟨r⟩³ ∝ t` holds for
  many drops in a dilute system, not for two or three drops in a small container.
- The run stops when the **total energy** (the free energy the JKO step minimises, without
  the transport term, evaluated with the solver's kernels and neighbor lists) changes less
  than `-ripen_energy_tol` (relative to `|E|`, default `1e-7`) in each of
  `-ripen_energy_steps` consecutive steps (default 5), or after `-ripen_steps` steps. The
  energy and its parts are written to `<name>-history.csv`. Transport goes through the dilute vapour (mobility
  `m(ρ) = ρ`), so ripening is much slower than coalescence.

Outputs: `<name>-<k>.vtp`, `<name>-history.csv` (number of drops, `⟨r⟩`, `⟨r³⟩`, per step),
`<name>-drops.csv` (one row per drop and step), `<name>-summary.csv`, and for ParaView
`<name>-box.vtk` (the computational box; in `cluster`, the periodic cell) and, in `line`,
`<name>-wall.vtk` (the capsule wall). All parameters are listed at the top of
[`ripening/main.cpp`](ripening/main.cpp).
