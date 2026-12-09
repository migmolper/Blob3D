/**
 * @file examples/sphere/main.cpp
 * @brief Mass injection into a sphere (Pandolfi, Stainier & Ortiz 2023, Sec. 5).
 *
 * A sphere of radius R starts with a single particle under the North pole and
 * is filled by injecting n particles of mass M/n through that orifice on
 * [0, T0]. The lateral surface is a zero-flux barrier. After T0 the particles
 * diffuse toward the uniform density rho_inf = M / |Omega|.
 *
 * Table 1 of the paper (dimensionless): R = 1, M = 200, kappa = 1,
 * T = 120, T0 = 25, v = 1. The blob width follows the calibrated scaling
 * beta = 10 * n^{4/9} / R^2.
 *
 * Options (defaults are the table, n = 1000):
 *   -sphere_radius 1 -sphere_mass 200 -sphere_kappa 1
 *   -sphere_final_time 120 -sphere_inject_time 25 -sphere_velocity 1
 *   -sphere_n 1000 -sphere_steps <from final time> -sphere_cfl 1
 *   -sphere_dt <min(cfl dx^2/kappa, T0/n)>
 *   -sphere_beta_prefactor 10 -sphere_beta <overrides the scaling>
 *   -sphere_cutoff_factor 3 -sphere_penalty_factor 1
 *   -sphere_jitter <0.05 * d> -sphere_output_every 20 -sphere_seed 5489
 *   -sphere_mpi_grid px,py,pz -sphere_mesh_div nx,ny,nz
 */

#include "Blobs/Blobs.hpp"
#include "Blobs/IO/dump-inputs.hpp"
#include "Blobs/IO/vtk-outputs.hpp"
#include "Macros.hpp"
#include "Potentials/Fokker-Planck.hpp"
#include "Solvers/Mass-Transport-JKO-TAO.hpp"
#include "Variables.hpp"
#include "sphere.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern PetscMPIInt size_MPI;
extern PetscMPIInt rank_MPI;

extern PetscInt ndiv_mesh_X;
extern PetscInt ndiv_mesh_Y;
extern PetscInt ndiv_mesh_Z;

extern PetscInt size_MPI_X;
extern PetscInt size_MPI_Y;
extern PetscInt size_MPI_Z;

const char help[] =
    "Blob3D: mass injection into a sphere (Pandolfi, Stainier & Ortiz 2023)";

/********************************************************************************/

static dump_file SphereSeedDump(const Eigen::Vector3d &x0,
                                const double box_lo[3], const double box_hi[3],
                                double beta) {
  const unsigned int dim = NumberDimensions;
  dump_file dump;
  dump.n_particles = 1;
  dump.box_x_min = box_lo[0];
  dump.box_x_max = box_hi[0];
  dump.box_y_min = box_lo[1];
  dump.box_y_max = box_hi[1];
  dump.box_z_min = box_lo[2];
  dump.box_z_max = box_hi[2];
  dump.bx = DM_BOUNDARY_NONE;
  dump.by = DM_BOUNDARY_NONE;
  dump.bz = DM_BOUNDARY_NONE;
  dump.beta = (double *)calloc(1, sizeof(double));
  dump.beta_bcc = (int *)calloc(1, sizeof(int));
  dump.gamma = (double *)calloc(1, sizeof(double));
  dump.gamma_bcc = (int *)calloc(1, sizeof(int));
  dump.mean_q = (double *)calloc(dim, sizeof(double));
  dump.stdv_q = (double *)calloc(1, sizeof(double));
  dump.xi = (double *)calloc(1, sizeof(double));
  //! calloc: released by DMSwarmBlobsFreeDump
  dump.type = (int *)calloc(1, sizeof(int));
  dump.beta[0] = beta;
  for (unsigned int a = 0; a < dim; a++)
    dump.mean_q[a] = x0(a);
  return dump;
}

/********************************************************************************/

/** Polar moment sum m ||x||^2 and total mass of the owned particles. */
static PetscErrorCode SphereMoment(Simulation &simulation, double *inertia,
                                   double *mass_inside) {
  PetscFunctionBeginUser;
  const unsigned int dim = NumberDimensions;
  const PetscInt n_own = simulation.n_sites_local();
  const PetscReal *mean_q, *mass;
  PetscCall(DMSwarmGetField(simulation.dm(), "mean-q", NULL, NULL,
                            (void **)&mean_q));
  PetscCall(
      DMSwarmGetField(simulation.dm(), "mass", NULL, NULL, (void **)&mass));

  double I_loc = 0.0, m_loc = 0.0;
  for (PetscInt p = 0; p < n_own; p++) {
    double r2 = 0.0;
    for (unsigned int a = 0; a < dim; a++) {
      const double xa = mean_q[p * dim + a];
      r2 += xa * xa;
    }
    I_loc += mass[p] * r2;
    m_loc += mass[p];
  }

  PetscCall(DMSwarmRestoreField(simulation.dm(), "mean-q", NULL, NULL,
                                (void **)&mean_q));
  PetscCall(DMSwarmRestoreField(simulation.dm(), "mass", NULL, NULL,
                                (void **)&mass));

  PetscCallMPI(MPIU_Allreduce(&I_loc, inertia, 1, MPI_DOUBLE, MPI_SUM,
                              PETSC_COMM_WORLD));
  PetscCallMPI(MPIU_Allreduce(&m_loc, mass_inside, 1, MPI_DOUBLE, MPI_SUM,
                              PETSC_COMM_WORLD));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/

int main(int argc, char **argv) {

  const char OutputFolder[MAXC] = "outputs";
  char OutputFile[MAXC];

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
    PetscReal R = 1.0, TotalMass = 200.0, kappa = 1.0;
    PetscReal final_time = 120.0, T0 = 25.0, velocity = 1.0, cfl = 1.0;
    PetscReal beta_prefactor = 10.0, beta_user = -1.0, dt_user = -1.0;
    PetscReal cutoff_factor = 3.0, penalty_factor = 1.0, jitter = -1.0;
    PetscInt n_particles = 1000, NumberSteps = -1, output_every = 20;
    PetscInt seed = 5489;

    PetscCall(PetscOptionsGetReal(NULL, NULL, "-sphere_radius", &R, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-sphere_mass", &TotalMass, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-sphere_kappa", &kappa, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-sphere_final_time",
                                  &final_time, NULL));
    PetscCall(
        PetscOptionsGetReal(NULL, NULL, "-sphere_inject_time", &T0, NULL));
    PetscCall(
        PetscOptionsGetReal(NULL, NULL, "-sphere_velocity", &velocity, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-sphere_cfl", &cfl, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-sphere_dt", &dt_user, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-sphere_beta", &beta_user, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-sphere_beta_prefactor",
                                  &beta_prefactor, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-sphere_cutoff_factor",
                                  &cutoff_factor, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-sphere_penalty_factor",
                                  &penalty_factor, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-sphere_jitter", &jitter, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-sphere_n", &n_particles, NULL));
    PetscCall(
        PetscOptionsGetInt(NULL, NULL, "-sphere_steps", &NumberSteps, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-sphere_output_every",
                                 &output_every, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-sphere_seed", &seed, NULL));

    PetscCheck(n_particles >= 1, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
               "-sphere_n must be at least 1");
    PetscCheck(R > 0.0 && T0 > 0.0 && kappa > 0.0, PETSC_COMM_WORLD,
               PETSC_ERR_ARG_OUTOFRANGE,
               "radius, injection time and kappa must be positive");

    const PetscReal volume = (4.0 / 3.0) * M_PI * R * R * R;
    const PetscReal rho_inf = TotalMass / volume;
    const PetscReal m_p = TotalMass / n_particles;
    const PetscReal dx = std::cbrt(volume / n_particles);
    //! Sec. 4.3, calibrated in Sec. 5.1: beta = 10 n^{4/9} / R^2
    const PetscReal beta_value =
        beta_user > 0.0
            ? beta_user
            : beta_prefactor * std::pow((double)n_particles, 4.0 / 9.0) /
                  (R * R);
    //! Injection offset d = v * (T0 / n), just inside the North pole
    const PetscReal inject_offset = velocity * T0 / n_particles;
    PetscCheck(inject_offset < R, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
               "Injection depth d = v T0/n = %g is outside the sphere of "
               "radius %g. Increase -sphere_n or lower -sphere_velocity.",
               (double)inject_offset, (double)R);
    const Eigen::Vector3d north_pole(0.0, 0.0, R);
    const Eigen::Vector3d x_inject =
        north_pole - inject_offset * Eigen::Vector3d::UnitZ();
    //! Exact coincidence is an unstable equilibrium the minimizer accepts
    //! (residual identically zero). A fraction of the injection depth d
    //! breaks that symmetry without moving the orifice.
    if (jitter < 0.0)
      jitter = 0.05 * inject_offset;

    const PetscReal dt_cfl = cfl * dx * dx / kappa;
    const PetscReal dt_inject = T0 / n_particles;
    const PetscReal Delta_t =
        dt_user > 0.0 ? dt_user : std::min(dt_cfl, dt_inject);
    const PetscReal penalty = penalty_factor / Delta_t;
    const PetscReal buffer = cutoff_factor / std::sqrt(beta_value);
    if (NumberSteps < 0)
      NumberSteps = (PetscInt)std::ceil(final_time / Delta_t);

    //! Steady polar moment of a uniform ball: (3/5) M R^2
    const double I_inf = 0.6 * TotalMass * R * R;

    const PetscReal margin = 2.0 * buffer;
    const double box_lo[3] = {-R - margin, -R - margin, -R - margin};
    const double box_hi[3] = {R + margin, R + margin, R + margin};

    PetscInt mpi_grid[3] = {PETSC_DECIDE, PETSC_DECIDE, PETSC_DECIDE};
    PetscInt mesh_div[3] = {8, 8, 8};
    PetscInt n3 = 3;
    PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-sphere_mpi_grid", mpi_grid,
                                      &n3, NULL));
    n3 = 3;
    PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-sphere_mesh_div", mesh_div,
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
        "  Mass injection into a sphere (Pandolfi, Stainier & Ortiz 2023)\n"
        "------------------------------------------------------------\n"
        " R = %g, M = %g, kappa = %g, T = %g, T0 = %g, v = %g\n"
        " n = %" PetscInt_FMT ", m = %g, dx = %g, beta = %g\n"
        " injection point = (0, 0, %g), depth d = %g, jitter = %g\n"
        " dt = %g, C = %g, steps = %" PetscInt_FMT ", rho_inf = %g\n"
        " I_inf = %g\n\n",
        R, TotalMass, kappa, final_time, T0, velocity, n_particles, m_p, dx,
        beta_value, x_inject(2), inject_offset, jitter, Delta_t, penalty,
        NumberSteps,
        rho_inf, I_inf));

    dump_file dump = SphereSeedDump(x_inject, box_lo, box_hi, beta_value);
    Simulation simulation;
    PetscCall(
        simulation.initialize(dump, BackgroundMeshType::DMDA_mesh, buffer));
    DMSwarmBlobsFreeDump(&dump);
    simulation.set_exchange_seed((std::uint64_t)seed);
    simulation.set_neighbor_cutoff_factor(cutoff_factor);

    Vec vec;
    PetscCall(DMSwarmCreateGlobalVectorFromField(simulation.dm(), "beta", &vec));
    PetscCall(VecSet(vec, beta_value));
    PetscCall(
        DMSwarmDestroyGlobalVectorFromField(simulation.dm(), "beta", &vec));
    PetscCall(DMSwarmCreateGlobalVectorFromField(simulation.dm(), "rho", &vec));
    PetscCall(VecSet(vec, rho_inf));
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

    FokkerPlanckEquations system_equations(kappa, rho_inf);
    BC_Sphere barrier(R, Eigen::Vector3d::Zero(), penalty);
    const ParticleTemplate particle{m_p, beta_value, rho_inf};
    InjectionPointRegion orifice(x_inject, jitter, R, Eigen::Vector3d::Zero());
    SphereInjectionBC injection(orifice, particle, n_particles, T0,
                                /*already=*/1);
    std::vector<PracticleFactory *> exchange_bcs = {&injection};

    FILE *history = nullptr;
    if (rank_MPI == 0) {
      snprintf(OutputFile, MAXC, "%s/sphere-history.csv", OutputFolder);
      history = fopen(OutputFile, "w");
      PetscCheck(history, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN,
                 "Cannot open %s (does the outputs folder exist?)", OutputFile);
      fprintf(history, "step,time,n,mass,inertia,inertia_over_Iinf\n");
    }

    double inertia = 0.0, mass_now = 0.0;
    PetscCall(SphereMoment(simulation, &inertia, &mass_now));
    if (history) {
      fprintf(history, "0,0,%" PetscInt_FMT ",%.10e,%.10e,%.10e\n",
              simulation.n_sites_global(), mass_now, inertia, inertia / I_inf);
      fflush(history);
    }

    PetscInt snapshot = 0;
    snprintf(OutputFile, MAXC, "%s/sphere-inject-%" PetscInt_FMT ".vtp",
             OutputFolder, snapshot++);
    PetscCall(DMSwarmBlobsViewVtk(simulation, OutputFile));

    double time = 0.0;
    for (PetscInt step = 1; step <= NumberSteps; step++) {
      PetscCall(Mass_Trasport_Advection_Diffusion(
          Delta_t, simulation, system_equations, barrier, buffer));
      time += Delta_t;

      PetscCall(
          simulation.regenerate_topology(buffer, exchange_bcs, time, Delta_t));

      PetscCall(SphereMoment(simulation, &inertia, &mass_now));
      PetscCall(PetscPrintf(
          PETSC_COMM_WORLD,
          "step %5" PetscInt_FMT "  t = %8.4f  n = %6" PetscInt_FMT
          "  M/M0 = %.4f  I/Iinf = %.4f  injected +%" PetscInt_FMT "\n",
          step, time, simulation.n_sites_global(), mass_now / TotalMass,
          inertia / I_inf, injection.last_injected));
      if (history) {
        fprintf(history,
                "%" PetscInt_FMT ",%.10e,%" PetscInt_FMT ",%.10e,%.10e,%.10e\n",
                step, time, simulation.n_sites_global(), mass_now, inertia,
                inertia / I_inf);
        fflush(history);
      }

      if (step % output_every == 0 || step == NumberSteps) {
        snprintf(OutputFile, MAXC, "%s/sphere-inject-%" PetscInt_FMT ".vtp",
                 OutputFolder, snapshot++);
        PetscCall(DMSwarmBlobsViewVtk(simulation, OutputFile));
      }
    }

    if (history)
      fclose(history);

    PetscCall(simulation.destroy_topology());
  }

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
