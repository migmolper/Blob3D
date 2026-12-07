# Blob3D examples

| Example | What it shows |
|---------|---------------|
| [`sphere/`](sphere/) | Diffusion of a spherical cloud of blobs confined by a barrier potential. |
| [`tube/`](tube/) | Dirichlet and Neumann boundary conditions enforced by **particle injection / removal** in a circular tube (Pandolfi, Romero & Ortiz 2025, Sec. 5.3). |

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
