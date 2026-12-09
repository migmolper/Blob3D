# Blob3D examples

| Example | What it shows |
|---------|---------------|
| [`sphere/`](sphere/) | Diffusion of a spherical cloud of blobs confined by a barrier potential. |
| [`tube/`](tube/) | Dirichlet and Neumann boundary conditions enforced by **particle injection / removal** in a circular tube (Pandolfi, Romero & Ortiz 2025, Sec. 5.3). |
| [`droplet/`](droplet/) | Equilibrium interface of the **Cahn–Hilliard** blob method: 3D drop in a closed container, interface width against `ε`. Also 2D drop and 1D profile. |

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
