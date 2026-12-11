/**
 * @file examples/tube/main.cpp
 * @author Miguel Molinos (migmolper)
 * @brief Particle injection / removal in a circular tube (pipe flow).
 * @version 0.1
 * @date 2026-12-04
 *
 * Reproduces the pipe example of
 *
 *   A. Pandolfi, I. Romero, M. Ortiz. An optimal-transport finite-particle
 *   method for driven mass diffusion. CMAME 442 (2025) 118013, Sec. 5.3.
 *
 * Tube of radius R and length L along z, Omega = {r <= R, 0 <= z <= L}.
 *
 *   inlet  (z = 0, disc of radius R)     : Neumann flux f_in  or Dirichlet rho_in
 *   outlet (z = L, disc of radius R_out) : Neumann flux f_out or Dirichlet rho_out
 *   rest of the boundary                 : no flux (barrier potential, Eq. 20)
 *
 * Neumann ends inject (inlet) / remove (outlet) f |A| dt / m_p particles per
 * step in a layer of thickness b inside the tube (Eq. 35, 50). Dirichlet ends
 * keep floor(rho_bar |B_int| / m_p) particles in the internal layer (Eq. 34) and
 * move the end barrier a distance b outside the tube so that the external half
 * of the layer acts as a particle buffer (Sec. 4.2, Fig. 1).
 *
 * Parameters (PETSc options, defaults = paper Sec. 5.3 with n_initial = 4000):
 *   -tube_radius 0.5 -tube_length 2.0 -tube_outlet_radius 0.25
 *   -tube_kappa 1.0 -tube_mass 1000 -tube_n_initial 4000 -tube_fill 1
 *   -tube_final_time 6.0 -tube_steps <from final time> -tube_cfl 1.0
 *   -tube_dt <cfl dx^2 / kappa>  (time step; overrides -tube_cfl)
 *   -tube_blob_factor 1.0   (blob width 1/sqrt(beta) = factor * dx; paper: 1)
 *   -tube_beta <1/(factor dx)^2> (blob parameter; overrides -tube_blob_factor)
 *   -tube_cutoff_factor 3.0 (neighbor radius = factor / sqrt(beta))
 *   -tube_penalty_factor 1  (barrier stiffness C = factor / dt)
 *   -tube_inlet  neumann|dirichlet  -tube_flux_in 5000   -tube_rho_in  <rho0>
 *   -tube_outlet neumann|dirichlet  -tube_flux_out <f_in R^2/R_out^2>
 *                                   -tube_rho_out 0
 *   -tube_output_every 10 -tube_profile_bins 20 -tube_seed 5489
 *   -tube_mpi_grid px,py,pz -tube_mesh_div nx,ny,nz
 *
 * Outputs (folder "outputs"): tube-<k>.vtp particle snapshots (fields rho,
 * birth-time, ...), tube-history.csv (mass and exchange balance per step) and
 * tube-profile.csv (axial density profile at the final time).
 *
 * @copyright Copyright (c) 2026
 */

#include "Blobs/Blobs.hpp"
#include "Blobs/IO/dump-inputs.hpp"
#include "Blobs/IO/vtk-outputs.hpp"
#include "Boundaries/Dirichlet.hpp"
#include "Boundaries/Neumann.hpp"
#include "tube.hpp"
#include "Macros.hpp"
#include "Potentials/Fokker-Planck.hpp"
#include "Solvers/Mass-Transport-JKO-TAO.hpp"
#include "Variables.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

extern PetscMPIInt size_MPI;
extern PetscMPIInt rank_MPI;

extern PetscInt ndiv_mesh_X;
extern PetscInt ndiv_mesh_Y;
extern PetscInt ndiv_mesh_Z;

extern PetscInt size_MPI_X;
extern PetscInt size_MPI_Y;
extern PetscInt size_MPI_Z;

//! Set help message
const char help[] =
    "Blob3D: Dirichlet / Neumann particle injection in a circular tube";

/********************************************************************************/



/********************************************************************************/

/**
 * @brief Build an in-memory dump with n particles uniformly distributed in the
 * tube (the same sequence on every rank).
 */
static dump_file TubeInitialDump(PetscInt n, double R, double L,
                                 const double box_lo[3],
                                 const double box_hi[3], double beta,
                                 std::uint64_t seed) {
  const unsigned int dim = NumberDimensions;
  dump_file dump;
  dump.n_particles = (int)n;
  dump.box_x_min = box_lo[0];
  dump.box_x_max = box_hi[0];
  dump.box_y_min = box_lo[1];
  dump.box_y_max = box_hi[1];
  dump.box_z_min = box_lo[2];
  dump.box_z_max = box_hi[2];
  dump.bx = DM_BOUNDARY_NONE;
  dump.by = DM_BOUNDARY_NONE;
  dump.bz = DM_BOUNDARY_NONE;

  //! calloc: released by DMSwarmBlobsFreeDump
  const size_t n_alloc = (size_t)(n > 0 ? n : 1);
  dump.beta = (double *)calloc(n_alloc, sizeof(double));
  dump.beta_bcc = (int *)calloc(n_alloc, sizeof(int));
  dump.gamma = (double *)calloc(n_alloc, sizeof(double));
  dump.gamma_bcc = (int *)calloc(n_alloc, sizeof(int));
  dump.mean_q = (double *)calloc(n_alloc * dim, sizeof(double));
  dump.stdv_q = (double *)calloc(n_alloc, sizeof(double));
  dump.xi = (double *)calloc(n_alloc, sizeof(double));
  dump.type = (int *)calloc(1, sizeof(int));

  CylinderSegmentRegion tube(Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitZ(),
                             0.0, L, R);
  std::mt19937_64 rng(seed);
  for (PetscInt i = 0; i < n; i++) {
    const Eigen::Vector3d x = tube.sample(rng);
    for (unsigned int a = 0; a < dim; a++)
      dump.mean_q[i * dim + a] = x(a);
    dump.beta[i] = beta;
    dump.xi[i] = 0.0; //! overwritten below with VecSet
  }
  return dump;
}

/********************************************************************************/

/**
 * @brief Owned particles inside the tube: count, mass and axial profile
 *
 * The radial test accepts the thin skin (r <= R_skin) where the penalty
 * barrier lets particles overshoot the no-flux lateral wall; the axial test is
 * strict so that the external Dirichlet buffers (z < 0, z > L) are excluded.
 */
static PetscErrorCode TubeDiagnostics(Simulation &simulation, double R_skin,
                                      double L, PetscInt n_bins,
                                      PetscInt *n_inside, double *m_inside,
                                      std::vector<double> *profile_mass) {
  PetscFunctionBeginUser;

  const unsigned int dim = NumberDimensions;
  const PetscInt n_own = simulation.n_sites_local();

  const PetscReal *mean_q, *mass;
  PetscCall(DMSwarmGetField(simulation.dm(), "mean-q", NULL, NULL,
                            (void **)&mean_q));
  PetscCall(
      DMSwarmGetField(simulation.dm(), "mass", NULL, NULL, (void **)&mass));

  PetscInt n_loc = 0;
  double m_loc = 0.0;
  std::vector<double> prof_loc(n_bins, 0.0);
  for (PetscInt p = 0; p < n_own; p++) {
    const double x = mean_q[p * dim + 0];
    const double y = mean_q[p * dim + 1];
    const double z = mean_q[p * dim + 2];
    if (x * x + y * y <= R_skin * R_skin && z >= 0.0 && z <= L) {
      n_loc++;
      m_loc += mass[p];
      PetscInt bin = (PetscInt)(z / L * n_bins);
      bin = std::min(std::max(bin, (PetscInt)0), n_bins - 1);
      prof_loc[bin] += mass[p];
    }
  }

  PetscCall(DMSwarmRestoreField(simulation.dm(), "mean-q", NULL, NULL,
                                (void **)&mean_q));
  PetscCall(DMSwarmRestoreField(simulation.dm(), "mass", NULL, NULL,
                                (void **)&mass));

  PetscCallMPI(MPIU_Allreduce(&n_loc, n_inside, 1, MPIU_INT, MPI_SUM,
                              PETSC_COMM_WORLD));
  PetscCallMPI(MPIU_Allreduce(&m_loc, m_inside, 1, MPI_DOUBLE, MPI_SUM,
                              PETSC_COMM_WORLD));
  if (profile_mass) {
    profile_mass->assign(n_bins, 0.0);
    PetscCallMPI(MPIU_Allreduce(prof_loc.data(), profile_mass->data(),
                                (PetscMPIInt)n_bins, MPI_DOUBLE, MPI_SUM,
                                PETSC_COMM_WORLD));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/

static PetscErrorCode GetBCType(const char *option, const char *def,
                                bool *is_dirichlet) {
  PetscFunctionBeginUser;
  char value[64];
  PetscBool set = PETSC_FALSE;
  PetscCall(PetscStrncpy(value, def, sizeof(value)));
  PetscCall(PetscOptionsGetString(NULL, NULL, option, value, sizeof(value),
                                  &set));
  if (strcmp(value, "dirichlet") == 0) {
    *is_dirichlet = true;
  } else if (strcmp(value, "neumann") == 0) {
    *is_dirichlet = false;
  } else {
    SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
            "%s must be 'dirichlet' or 'neumann' (got '%s')", option, value);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/

int main(int argc, char **argv) {

  const char OutputFolder[MAXC] = "outputs";
  char OutputFile[MAXC];

/* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
  HPC libs
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
#if USE_MPI
  MPI_Init(&argc, &argv);
  MPI_Comm_size(MPI_COMM_WORLD, &size_MPI);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank_MPI);
#endif

  PetscFunctionBeginUser;
#ifdef USE_SLEPC
  SlepcInitialize(&argc, &argv, (char *)0, help);
#else
  PetscInitialize(&argc, &argv, 0, help);
#endif

  {
    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Problem parameters
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    PetscReal R = 0.5, L = 2.0, R_out = 0.25;
    PetscReal kappa = 1.0, TotalMass = 1000.0, final_time = 6.0, cfl = 1.0;
    PetscReal flux_in = 5000.0, blob_factor = 1.0, penalty_factor = 1.0;
    //! Carrier speed along +z, the tube axis. Zero leaves a pure JKO step.
    PetscReal axial_velocity = 0.0;
    PetscReal cutoff_factor = 3.0;
    PetscReal beta_user = -1.0, dt_user = -1.0; //! <= 0: derive from dx
    PetscInt n_initial = 4000, NumberSteps = -1, output_every = 10;
    PetscInt n_bins = 20, seed = 5489;
    PetscBool fill = PETSC_TRUE;

    PetscCall(PetscOptionsGetReal(NULL, NULL, "-tube_radius", &R, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-tube_length", &L, NULL));
    PetscCall(
        PetscOptionsGetReal(NULL, NULL, "-tube_outlet_radius", &R_out, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-tube_kappa", &kappa, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-tube_mass", &TotalMass, NULL));
    PetscCall(
        PetscOptionsGetReal(NULL, NULL, "-tube_final_time", &final_time, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-tube_cfl", &cfl, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-tube_dt", &dt_user, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-tube_beta", &beta_user, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-tube_flux_in", &flux_in, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-tube_axial_velocity",
                                  &axial_velocity, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-tube_blob_factor",
                                  &blob_factor, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-tube_cutoff_factor",
                                  &cutoff_factor, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-tube_penalty_factor",
                                  &penalty_factor, NULL));
    PetscCall(
        PetscOptionsGetInt(NULL, NULL, "-tube_n_initial", &n_initial, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-tube_steps", &NumberSteps, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-tube_output_every",
                                 &output_every, NULL));
    PetscCall(
        PetscOptionsGetInt(NULL, NULL, "-tube_profile_bins", &n_bins, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-tube_seed", &seed, NULL));
    PetscCall(PetscOptionsGetBool(NULL, NULL, "-tube_fill", &fill, NULL));

    bool inlet_dirichlet = false, outlet_dirichlet = false;
    PetscCall(GetBCType("-tube_inlet", "neumann", &inlet_dirichlet));
    PetscCall(GetBCType("-tube_outlet", "neumann", &outlet_dirichlet));

    //! Volume and resolution, paper Eq. (49): n_initial defines the spacing
    const PetscReal volume = M_PI * R * R * L;
    const PetscReal rho0 = TotalMass / volume;
    const PetscReal m_p = TotalMass / n_initial;
    const PetscReal Delta_x = std::cbrt(0.75 * R * R * L / n_initial);
    //! Blob width h = 1/sqrt(beta) = blob_factor * dx (paper: blob_factor = 1),
    //! unless beta is given explicitly with -tube_beta
    const PetscReal h_blob = blob_factor * Delta_x;
    const PetscReal beta_value =
        beta_user > 0.0 ? beta_user : 1.0 / (h_blob * h_blob);
    const PetscReal b = std::sqrt(R * Delta_x); //! layer thickness
    //! Eq. (39), unless the time step is given explicitly with -tube_dt
    const PetscReal Delta_t =
        dt_user > 0.0 ? dt_user : cfl * Delta_x * Delta_x / kappa;
    //! Eq. (40): C = 1/dt is the stiffest penalty that keeps an *explicit*
    //! step stable. The JKO step of Blob3D is implicit, so a stiffer wall
    //! (penalty_factor > 1) can be used to reduce the overshoot.
    const PetscReal penalty = penalty_factor / Delta_t;
    //! Neighbor radius k/sqrt(beta). The Gaussian is exp(-k^2) there, so
    //! k = 3 makes the truncation of the density sums negligible (~1e-4).
    //! The ghost buffer must cover the neighbor radius.
    const PetscReal buffer = cutoff_factor / std::sqrt(beta_value);
    if (NumberSteps < 0)
      NumberSteps = (PetscInt)std::ceil(final_time / Delta_t);

    //! Balanced outflux by default: f_out pi R_out^2 = f_in pi R^2
    PetscReal flux_out = flux_in * R * R / (R_out * R_out);
    PetscReal rho_in = rho0, rho_out = 0.0;
    PetscCall(
        PetscOptionsGetReal(NULL, NULL, "-tube_flux_out", &flux_out, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-tube_rho_in", &rho_in, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-tube_rho_out", &rho_out, NULL));

    //! Radius used to count particles inside the tube (barrier skin)
    const PetscReal R_skin = R + 0.5 * Delta_x;

    //! Dirichlet ends: barrier moved b outside -> external buffer layer
    const PetscReal z_wall_lo = inlet_dirichlet ? -b : 0.0;
    const PetscReal z_wall_hi = outlet_dirichlet ? L + b : L;

    //! Simulation box: tube + buffers + margin for the barrier overshoot
    const PetscReal margin = 2.0 * buffer + b;
    const double box_lo[3] = {-R - margin, -R - margin, z_wall_lo - margin};
    const double box_hi[3] = {R + margin, R + margin, z_wall_hi + margin};

    //! Background mesh and MPI grid
    PetscInt mpi_grid[3] = {PETSC_DECIDE, PETSC_DECIDE, PETSC_DECIDE};
    PetscInt mesh_div[3] = {10, 10, 30};
    PetscInt n3 = 3;
    PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-tube_mpi_grid", mpi_grid,
                                      &n3, NULL));
    n3 = 3;
    PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-tube_mesh_div", mesh_div,
                                      &n3, NULL));
    size_MPI_X = mpi_grid[0];
    size_MPI_Y = mpi_grid[1];
    size_MPI_Z = mpi_grid[2];
    ndiv_mesh_X = mesh_div[0];
    ndiv_mesh_Y = mesh_div[1];
    ndiv_mesh_Z = mesh_div[2];

    PetscCall(PetscPrintf(
        PETSC_COMM_WORLD,
        "\n------------------------------------------------------------\n"
        "  Particle injection in a tube (Pandolfi, Romero & Ortiz 2025)\n"
        "------------------------------------------------------------\n"
        " R = %g, L = %g, R_out = %g, kappa = %g\n"
        " M = %g, n_initial = %" PetscInt_FMT " (fill = %d), rho0 = %g\n"
        " m_p = %g, dx = %g, beta = %g, b = %g, neighbor radius = %g\n"
        " dt = %g, C = %g, steps = %" PetscInt_FMT ", U_z = %g\n"
        " inlet : %s (%s = %g)\n"
        " outlet: %s (%s = %g)\n"
        " barrier walls: z in [%g, %g]\n\n",
        R, L, R_out, kappa, TotalMass, n_initial, (int)fill, rho0, m_p,
        Delta_x, beta_value, b, buffer, Delta_t, penalty, NumberSteps,
        axial_velocity,
        inlet_dirichlet ? "Dirichlet" : "Neumann",
        inlet_dirichlet ? "rho_in" : "f_in", inlet_dirichlet ? rho_in : flux_in,
        outlet_dirichlet ? "Dirichlet" : "Neumann",
        outlet_dirichlet ? "rho_out" : "f_out",
        outlet_dirichlet ? rho_out : flux_out, z_wall_lo, z_wall_hi));

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Initial particles and simulation
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    dump_file dump = TubeInitialDump(fill ? n_initial : 0, R, L, box_lo,
                                     box_hi, beta_value, (std::uint64_t)seed);

    Simulation simulation;
    PetscCall(
        simulation.initialize(dump, BackgroundMeshType::DMDA_mesh, buffer));
    DMSwarmBlobsFreeDump(&dump);
    simulation.set_exchange_seed((std::uint64_t)seed + 1);
    simulation.set_neighbor_cutoff_factor(cutoff_factor);
    simulation.set_advection_velocity(
        Eigen::Vector3d(0.0, 0.0, axial_velocity));

    Vec vec;
    PetscCall(DMSwarmCreateGlobalVectorFromField(simulation.dm(), "beta", &vec));
    PetscCall(VecSet(vec, beta_value));
    PetscCall(
        DMSwarmDestroyGlobalVectorFromField(simulation.dm(), "beta", &vec));
    PetscCall(DMSwarmCreateGlobalVectorFromField(simulation.dm(), "rho", &vec));
    PetscCall(VecSet(vec, rho0));
    PetscCall(DMSwarmDestroyGlobalVectorFromField(simulation.dm(), "rho", &vec));
    PetscCall(DMSwarmCreateGlobalVectorFromField(simulation.dm(), "mass", &vec));
    PetscCall(VecSet(vec, m_p));
    PetscCall(
        DMSwarmDestroyGlobalVectorFromField(simulation.dm(), "mass", &vec));
    PetscCall(
        DMSwarmCreateGlobalVectorFromField(simulation.dm(), "mean-p", &vec));
    PetscCall(VecSet(vec, 0.0));
    PetscCall(
        DMSwarmDestroyGlobalVectorFromField(simulation.dm(), "mean-p", &vec));

    PetscCall(simulation.generate_topology(buffer));

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Equations, barrier and particle-exchange boundaries
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    FokkerPlanckEquations system_equations(kappa, rho0);
    BC_Tube barrier(R, Eigen::Vector2d(0.0, 0.0), z_wall_lo, z_wall_hi,
                    penalty);

    const ParticleTemplate particle{m_p, beta_value, rho0};
    const Eigen::Vector3d origin = Eigen::Vector3d::Zero();
    const Eigen::Vector3d axis = Eigen::Vector3d::UnitZ();

    //! Layers B_l (internal part, thickness b)
    CylinderSegmentRegion inlet_layer(origin, axis, 0.0, b, R);
    CylinderSegmentRegion outlet_layer(origin, axis, L - b, L,
                                       outlet_dirichlet ? R : R_out);

    std::unique_ptr<PracticleFactory> inlet_bc, outlet_bc;
    if (inlet_dirichlet)
      inlet_bc.reset(
          new DirichletParticleBC(inlet_layer, particle, rho_in, "inlet"));
    else
      inlet_bc.reset(
          new NeumannParticleBC(inlet_layer, particle, +flux_in, "inlet"));

    if (outlet_dirichlet)
      outlet_bc.reset(
          new DirichletParticleBC(outlet_layer, particle, rho_out, "outlet"));
    else
      outlet_bc.reset(
          new NeumannParticleBC(outlet_layer, particle, -flux_out, "outlet"));

    std::vector<PracticleFactory *> exchange_bcs = {inlet_bc.get(),
                                                      outlet_bc.get()};

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Initial output
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    FILE *history = nullptr;
    if (rank_MPI == 0) {
      snprintf(OutputFile, MAXC, "%s/tube-history.csv", OutputFolder);
      history = fopen(OutputFile, "w");
      PetscCheck(history, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN,
                 "Cannot open %s (does the outputs folder exist?)", OutputFile);
      fprintf(history,
              "step,time,n_total,n_inside,mass_inside,"
              "inlet_layer,inlet_injected,inlet_removed,"
              "outlet_layer,outlet_injected,outlet_removed\n");
    }

    PetscInt n_inside = 0;
    double m_inside = 0.0;
    PetscCall(
        TubeDiagnostics(simulation, R_skin, L, n_bins, &n_inside, &m_inside, NULL));
    if (history) {
      fprintf(history, "0,0,%" PetscInt_FMT ",%" PetscInt_FMT ",%.10e,0,0,0,0,0,0\n",
              simulation.n_sites_global(), n_inside, m_inside);
      fflush(history);
    }

    PetscInt snapshot = 0;
    snprintf(OutputFile, MAXC, "%s/tube-%" PetscInt_FMT ".vtp", OutputFolder,
             snapshot++);
    PetscCall(DMSwarmBlobsViewVtk(simulation, OutputFile));

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Time integration (Algorithm 1)
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    double time = 0.0;
    for (PetscInt step = 1; step <= NumberSteps; step++) {

      //! Advection along +z, then the unconstrained diffusion (JKO) step
      PetscCall(Mass_Trasport_Advection_Diffusion(
          Delta_t, simulation, system_equations, barrier, buffer));
      time += Delta_t;

      //! Projection step: Dirichlet / Neumann particle exchange, then rebin
      PetscCall(
          simulation.regenerate_topology(buffer, exchange_bcs, time, Delta_t));

      //! Diagnostics
      PetscCall(TubeDiagnostics(simulation, R_skin, L, n_bins, &n_inside, &m_inside,
                                NULL));
      PetscCall(PetscPrintf(
          PETSC_COMM_WORLD,
          "step %5" PetscInt_FMT "  t = %8.4f  n = %7" PetscInt_FMT
          "  M_in/M0 = %.4f  | inlet: layer %5" PetscInt_FMT " +%" PetscInt_FMT
          " -%" PetscInt_FMT "  | outlet: layer %5" PetscInt_FMT
          " +%" PetscInt_FMT " -%" PetscInt_FMT "\n",
          step, time, simulation.n_sites_global(), m_inside / TotalMass,
          inlet_bc->last_layer_count, inlet_bc->last_injected,
          inlet_bc->last_removed, outlet_bc->last_layer_count,
          outlet_bc->last_injected, outlet_bc->last_removed));
      if (history) {
        fprintf(history,
                "%" PetscInt_FMT ",%.10e,%" PetscInt_FMT ",%" PetscInt_FMT
                ",%.10e,%" PetscInt_FMT ",%" PetscInt_FMT ",%" PetscInt_FMT
                ",%" PetscInt_FMT ",%" PetscInt_FMT ",%" PetscInt_FMT "\n",
                step, time, simulation.n_sites_global(), n_inside, m_inside,
                inlet_bc->last_layer_count, inlet_bc->last_injected,
                inlet_bc->last_removed, outlet_bc->last_layer_count,
                outlet_bc->last_injected, outlet_bc->last_removed);
        fflush(history);
      }

      //! Snapshots
      if (step % output_every == 0 || step == NumberSteps) {
        snprintf(OutputFile, MAXC, "%s/tube-%" PetscInt_FMT ".vtp",
                 OutputFolder, snapshot++);
        PetscCall(DMSwarmBlobsViewVtk(simulation, OutputFile));
      }
    }

    if (history)
      fclose(history);

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Axial density profile at the final time (local averages, Remark 4.1)
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    std::vector<double> profile;
    PetscCall(TubeDiagnostics(simulation, R_skin, L, n_bins, &n_inside, &m_inside,
                              &profile));
    if (rank_MPI == 0) {
      snprintf(OutputFile, MAXC, "%s/tube-profile.csv", OutputFolder);
      FILE *fp = fopen(OutputFile, "w");
      if (fp) {
        const double dz = L / n_bins;
        fprintf(fp, "z,rho,rho_linear_dirichlet\n");
        for (PetscInt i = 0; i < n_bins; i++) {
          const double z = (i + 0.5) * dz;
          //! Steady state of the Dirichlet-Dirichlet problem (reference)
          const double rho_lin = rho_in + (rho_out - rho_in) * z / L;
          fprintf(fp, "%.6e,%.6e,%.6e\n", z,
                  profile[i] / (M_PI * R * R * dz), rho_lin);
        }
        fclose(fp);
      }
    }

    //! Destroy list of neighbors and ghosts while PETSc is alive
    PetscCall(simulation.destroy_topology());
  }

/* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
  Finalize HPC libs
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
#ifdef USE_SLEPC
  SlepcFinalize();
#else
  PetscFinalize();
#endif

#ifdef USE_MPI
  MPI_Finalize();
#endif
  return 0;
}

/********************************************************************************/
