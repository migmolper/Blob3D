/**
 * @file examples/droplet/main.cpp
 * @author Miguel Molinos (migmolper)
 * @brief Equilibrium interface of the Cahn-Hilliard blob method.
 * @version 0.1
 * @date 2026-12-08
 *
 * A sharp profile (rho = 1 inside, 0 outside) relaxes by the JKO scheme with
 * mobility m(rho) = rho to the equilibrium interface
 *
 *   rho = (1 - tanh((r - r0)/l)) / 2,   l = 2 sqrt(2) epsilon.
 *
 * The drop is three-dimensional (sphere), in a closed container. The
 * low-dimensional versions are extruded along periodic directions:
 *
 *   sphere   : |x| < size, open box              -> 3D drop
 *   slab     : |x| < size, periodic in y and z  -> 1D profile, two interfaces
 *   cylinder : x^2 + y^2 < size^2, periodic in z -> 2D drop
 *
 * The blob width a = beta^{-1/2} is uniform and fixed. With the one-point
 * quadrature of the double well the discrete energy keeps decreasing as the
 * blobs widen, so a free beta has no tanh equilibrium.
 *
 * Parameters (PETSc options):
 *   -drop_geometry sphere|cylinder|slab  -drop_epsilon 1.0  -drop_size 8.0
 *   -drop_wall <1.5 size>    (radius of the container)
 *   -drop_penalty_factor 1.0 (wall stiffness C = factor / dt)
 *   -drop_blob_width 1.0     (a = beta^{-1/2})
 *   -drop_dx <a/1.45 sphere, a/1.8 cylinder, a/3 slab> (lattice spacing
 *                             across the interface)
 *   -drop_dx_periodic <a/0.9> (lattice spacing along the periodic directions)
 *   -drop_cutoff_factor 5.0  (neighbor radius / a; K_beta decays as
 *                             exp(-beta r^2/2), slower than the blob)
 *   -drop_dt 15  -drop_steps 80
 *   -drop_tol 5e-4           (stop when the profile changes less than tol in
 * one step, max_r |rho_{k+1} - rho_k| < tol) -drop_jitter 0.0         (random
 * offset of the lattice, in spacings) -drop_output_every 10    -drop_name
 * <geometry> -drop_mpi_grid 2,2,2     -drop_mesh_div 40,40,40
 *
 * Outputs (folder "outputs", <name> = -drop_name): <name>-<k>.vtp,
 * <name>-history.csv, <name>-profile.csv and <name>-summary.csv.
 *
 * @copyright Copyright (c) 2026
 */

#include "Blobs/Blobs.hpp"
#include "Blobs/IO/dump-inputs.hpp"
#include "Blobs/IO/vtk-outputs.hpp"
#include "Macros.hpp"
#include "Potentials/Cahn-Hilliard.hpp"
#include "Solvers/Mass-Transport-JKO-TAO.hpp"
#include "Variables.hpp"
#include "droplet.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

//! Set help message
const char help[] = "Blob3D: Cahn-Hilliard equilibrium interface profiles";

/********************************************************************************/

struct DropGeometry {
  int n_open;        //! 3: sphere, 2: cylinder, 1: slab
  double size;       //! radius, or half thickness of the slab
  double half_box;   //! half length of the box in the open directions
  double Ly, Lz;     //! box lengths (periodic or open)
  double dx, dy, dz; //! lattice spacings
};

/**
 * @brief In-memory dump with the particles of the sharp profile on a lattice
 * (the same sequence on every rank).
 */
static dump_file DropInitialDump(const DropGeometry &g, double beta,
                                 double jitter, std::uint64_t seed) {
  const unsigned int dim = NumberDimensions;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> U(-jitter, jitter);

  std::vector<double> q;
  const int nx = (int)std::lround(2.0 * g.size / g.dx);
  const int ny = g.n_open >= 2 ? nx : (int)std::lround(g.Ly / g.dy);
  const int nz = g.n_open == 3 ? nx : (int)std::lround(g.Lz / g.dz);
  for (int i = 0; i < nx; i++)
    for (int j = 0; j < ny; j++) {
      const double x = (i + 0.5 - 0.5 * nx) * g.dx;
      const double y = (j + 0.5 - 0.5 * ny) * g.dy;
      for (int k = 0; k < nz; k++) {
        const double z = (k + 0.5 - 0.5 * nz) * g.dz;
        const double r2 = x * x + (g.n_open >= 2 ? y * y : 0.0) +
                          (g.n_open == 3 ? z * z : 0.0);
        if (r2 > g.size * g.size)
          continue;
        q.push_back(x + g.dx * U(rng));
        q.push_back(y + g.dy * U(rng));
        q.push_back(z + g.dz * U(rng));
      }
    }

  const size_t n = q.size() / dim;
  dump_file dump;
  dump.n_particles = (int)n;
  dump.box_x_min = -g.half_box;
  dump.box_x_max = g.half_box;
  dump.box_y_min = -0.5 * g.Ly;
  dump.box_y_max = 0.5 * g.Ly;
  dump.box_z_min = -0.5 * g.Lz;
  dump.box_z_max = 0.5 * g.Lz;
  dump.bx = DM_BOUNDARY_NONE;
  dump.by = g.n_open >= 2 ? DM_BOUNDARY_NONE : DM_BOUNDARY_PERIODIC;
  dump.bz = g.n_open == 3 ? DM_BOUNDARY_NONE : DM_BOUNDARY_PERIODIC;

  //! calloc: released by DMSwarmBlobsFreeDump
  dump.beta = (double *)calloc(n, sizeof(double));
  dump.beta_bcc = (int *)calloc(n, sizeof(int));
  dump.gamma = (double *)calloc(n, sizeof(double));
  dump.gamma_bcc = (int *)calloc(n, sizeof(int));
  dump.mean_q = (double *)calloc(n * dim, sizeof(double));
  dump.stdv_q = (double *)calloc(n, sizeof(double));
  dump.xi = (double *)calloc(n, sizeof(double));
  dump.type = (int *)calloc(n, sizeof(int));
  std::copy(q.begin(), q.end(), dump.mean_q);
  std::fill(dump.beta, dump.beta + n, beta);
  return dump;
}

/********************************************************************************/

/**
 * @brief Mollified density rho^h averaged over the periodic directions, at
 * distance r[i] from the centre of mass.
 *
 * The Gaussians are integrated exactly along the periodic directions. The slab
 * averages its two interfaces, the cylinder averages 64 angles and the sphere
 * uses the exact angular average of a Gaussian centred at distance s:
 *   (beta/pi)^{3/2} exp(-beta (r-s)^2) (1 - exp(-4 beta r s)) / (4 beta r s).
 */
static PetscErrorCode DropProfile(Simulation &simulation, const DropGeometry &g,
                                  double beta, const std::vector<double> &r,
                                  std::vector<double> &rho, double *max_speed) {
  PetscFunctionBeginUser;

  const unsigned int dim = NumberDimensions;
  const PetscInt n_own = simulation.n_sites_local();
  const PetscReal *q, *p, *mass;
  PetscCall(
      DMSwarmGetField(simulation.dm(), "mean-q", NULL, NULL, (void **)&q));
  PetscCall(
      DMSwarmGetField(simulation.dm(), "mean-p", NULL, NULL, (void **)&p));
  PetscCall(
      DMSwarmGetField(simulation.dm(), "mass", NULL, NULL, (void **)&mass));

  double moments[4] = {0.0, 0.0, 0.0, 0.0};
  double speed = 0.0;
  for (PetscInt i = 0; i < n_own; i++) {
    moments[0] += mass[i];
    moments[1] += mass[i] * q[i * dim];
    moments[2] += mass[i] * q[i * dim + 1];
    moments[3] += mass[i] * q[i * dim + 2];
    Eigen::Map<const Eigen::Vector3d> p_i(&p[i * dim]);
    speed = std::max(speed, p_i.norm() / mass[i]);
  }
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, moments, 4, MPI_DOUBLE, MPI_SUM,
                             PETSC_COMM_WORLD));
  PetscCallMPI(MPI_Allreduce(&speed, max_speed, 1, MPI_DOUBLE, MPI_MAX,
                             PETSC_COMM_WORLD));
  const double cx = moments[1] / moments[0];
  const double cy = moments[2] / moments[0];
  const double cz = moments[3] / moments[0];

  rho.assign(r.size(), 0.0);
  if (g.n_open == 3) {
    const double norm = std::pow(beta / M_PI, 1.5);
    for (PetscInt i = 0; i < n_own; i++) {
      const Eigen::Vector3d u(q[i * dim] - cx, q[i * dim + 1] - cy,
                              q[i * dim + 2] - cz);
      const double s = u.norm();
      for (size_t k = 0; k < r.size(); k++) {
        const double arg = beta * (r[k] - s) * (r[k] - s);
        const double t = 4.0 * beta * r[k] * s;
        if (arg < 36.0)
          rho[k] += mass[i] * norm * std::exp(-arg) *
                    (t > 1e-12 ? -std::expm1(-t) / t : 1.0);
      }
    }
  } else {
    const bool cylinder = g.n_open == 2;
    const int n_dir = cylinder ? 64 : 2;
    const double norm = cylinder ? beta / (M_PI * g.Lz)
                                 : std::sqrt(beta / M_PI) / (g.Ly * g.Lz);
    for (size_t i = 0; i < r.size(); i++)
      for (int k = 0; k < n_dir; k++) {
        const double theta = 2.0 * M_PI * k / n_dir;
        const double x = cx + r[i] * std::cos(theta);
        const double y = cy + r[i] * std::sin(theta);
        for (PetscInt s = 0; s < n_own; s++) {
          const double ux = x - q[s * dim];
          const double uy = cylinder ? y - q[s * dim + 1] : 0.0;
          const double arg = beta * (ux * ux + uy * uy);
          if (arg < 36.0)
            rho[i] += mass[s] * norm * std::exp(-arg) / n_dir;
        }
      }
  }
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, rho.data(), (PetscMPIInt)r.size(),
                             MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD));

  PetscCall(
      DMSwarmRestoreField(simulation.dm(), "mean-q", NULL, NULL, (void **)&q));
  PetscCall(
      DMSwarmRestoreField(simulation.dm(), "mean-p", NULL, NULL, (void **)&p));
  PetscCall(
      DMSwarmRestoreField(simulation.dm(), "mass", NULL, NULL, (void **)&mass));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/

/**
 * @brief Measure of the level set at distance r: one interface per unit area
 * (slab), circle per unit length of the axis (cylinder), sphere.
 */
static double LevelSetArea(double r, int n_open) {
  return n_open == 3 ? 4.0 * M_PI * r * r : n_open == 2 ? 2.0 * M_PI * r : 1.0;
}

/** @brief Continuous energy of the averaged profile (midpoint rule). */
static double ProfileEnergy(const std::vector<double> &r,
                            const std::vector<double> &rho, double epsilon,
                            int n_open) {
  double E = 0.0;
  for (size_t i = 0; i + 1 < r.size(); i++) {
    const double dr = r[i + 1] - r[i];
    const double s = 0.5 * (rho[i] + rho[i + 1]);
    const double ds = (rho[i + 1] - rho[i]) / dr;
    const double W = 0.25 * s * s * (s - 1.0) * (s - 1.0);
    const double w = LevelSetArea(0.5 * (r[i] + r[i + 1]), n_open);
    E += w * dr * (W / epsilon + 0.5 * epsilon * ds * ds);
  }
  return E;
}

/********************************************************************************/

int main(int argc, char **argv) {

  const char OutputFolder[MAXC] = "outputs";
  char OutputFile[MAXC];

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    HPC libs
    - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscFunctionBeginUser;
  //! PetscInitialize / PetscFinalize also start and stop MPI
  PetscCall(PetscInitialize(&argc, &argv, 0, help));
  PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size_MPI));
  PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &rank_MPI));

  {
    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Problem parameters
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    char geometry[64] = "sphere", name[256];
    PetscReal epsilon = 1.0, a = 1.0, cutoff_factor = 5.0;
    PetscReal tol = 5e-4, jitter = 0.0;
    PetscInt NumberSteps = 80, output_every = 10;
    DropGeometry g;
    g.size = 8.0;
    PetscReal penalty_factor = 1.0;

    PetscCall(PetscOptionsGetString(NULL, NULL, "-drop_geometry", geometry,
                                    sizeof(geometry), NULL));
    g.n_open = strcmp(geometry, "sphere") == 0     ? 3
               : strcmp(geometry, "cylinder") == 0 ? 2
               : strcmp(geometry, "slab") == 0     ? 1
                                                   : 0;
    PetscCheck(g.n_open > 0, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
               "-drop_geometry must be 'sphere', 'cylinder' or 'slab' "
               "(got '%s')",
               geometry);
    PetscCall(PetscStrncpy(name, geometry, sizeof(name)));
    PetscCall(PetscOptionsGetString(NULL, NULL, "-drop_name", name,
                                    sizeof(name), NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-drop_epsilon", &epsilon, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-drop_size", &g.size, NULL));
    PetscReal wall = 1.5 * g.size;
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-drop_wall", &wall, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-drop_penalty_factor",
                                  &penalty_factor, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-drop_blob_width", &a, NULL));
    //! Neighbors per particle are limited to maxneigh = 2000 (Macros.hpp)
    PetscReal dx = a / (g.n_open == 3 ? 1.45 : g.n_open == 2 ? 1.8 : 3.0);
    PetscReal dx_periodic = a / 0.9;
    PetscReal Delta_t = 15.0;
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-drop_dx", &dx, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-drop_dx_periodic", &dx_periodic,
                                  NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-drop_cutoff_factor",
                                  &cutoff_factor, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-drop_dt", &Delta_t, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-drop_tol", &tol, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-drop_jitter", &jitter, NULL));
    PetscCall(
        PetscOptionsGetInt(NULL, NULL, "-drop_steps", &NumberSteps, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-drop_output_every",
                                 &output_every, NULL));

    PetscInt mpi_grid[3] = {2, 2, 2}, mesh_div[3] = {40, 40, 40}, n3 = 3;
    PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-drop_mpi_grid", mpi_grid,
                                      &n3, NULL));
    n3 = 3;
    PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-drop_mesh_div", mesh_div,
                                      &n3, NULL));
    size_MPI_X = mpi_grid[0];
    size_MPI_Y = mpi_grid[1];
    size_MPI_Z = mpi_grid[2];
    ndiv_mesh_X = mesh_div[0];
    ndiv_mesh_Y = mesh_div[1];
    ndiv_mesh_Z = mesh_div[2];

    const PetscReal beta_value = 1.0 / (a * a);
    const PetscReal buffer = cutoff_factor * a;

    //! Smallest box accepted by CreateMesh: every subdomain must be wider
    //! than twice the neighbor radius (it loses up to one mesh cell).
    auto min_length = [&](int d) {
      return 1.001 * 2.0 * buffer /
             (1.0 / mpi_grid[d] - 1.0 / (PetscReal)mesh_div[d]);
    };

    //! Open directions: container and room for the barrier overshoot
    g.half_box = std::max(wall + buffer, 0.5 * min_length(0));
    for (int d = 1; d < g.n_open; d++)
      g.half_box = std::max(g.half_box, 0.5 * min_length(d));

    //! The lattice fits the slab / drop and the periodic lengths exactly
    g.dx = 2.0 * g.size / std::ceil(2.0 * g.size / dx - 1e-9);
    g.dy = g.n_open >= 2 ? g.dx : dx_periodic;
    g.dz = g.n_open == 3 ? g.dx : dx_periodic;
    g.Ly = g.n_open >= 2 ? 2.0 * g.half_box
                         : g.dy * std::ceil(min_length(1) / g.dy);
    g.Lz = g.n_open == 3 ? 2.0 * g.half_box
                         : g.dz * std::ceil(min_length(2) / g.dz);

    //! Unit density inside the sharp profile
    const PetscReal m_p = g.dx * g.dy * g.dz;

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Initial particles and simulation
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    dump_file dump = DropInitialDump(g, beta_value, jitter, 5489u);
    const PetscInt n_particles = dump.n_particles;

    PetscCall(PetscPrintf(
        PETSC_COMM_WORLD,
        "\n------------------------------------------------------------\n"
        "  Cahn-Hilliard equilibrium interface: %s\n"
        "------------------------------------------------------------\n"
        " epsilon = %g, size = %g, wall = %g, n = %" PetscInt_FMT ", m_p = %g\n"
        " a = %g (beta = %g), spacing = (%g, %g, %g), neighbor radius = %g\n"
        " box = (%g, %g, %g), dt = %g, max steps = %" PetscInt_FMT "\n"
        " theory: l = 2 sqrt(2) epsilon = %g\n\n",
        geometry, epsilon, g.size, wall, n_particles, m_p, a, beta_value, g.dx,
        g.dy, g.dz, buffer, 2.0 * g.half_box, g.Ly, g.Lz, Delta_t, NumberSteps,
        EquilibriumWidth(epsilon)));

    Simulation simulation;
    PetscCall(
        simulation.initialize(dump, BackgroundMeshType::DMDA_mesh, buffer));
    DMSwarmBlobsFreeDump(&dump);
    simulation.set_neighbor_cutoff_factor(cutoff_factor);

    Vec vec;
    PetscCall(
        DMSwarmCreateGlobalVectorFromField(simulation.dm(), "mass", &vec));
    PetscCall(VecSet(vec, m_p));
    PetscCall(
        DMSwarmDestroyGlobalVectorFromField(simulation.dm(), "mass", &vec));
    PetscCall(
        DMSwarmCreateGlobalVectorFromField(simulation.dm(), "mean-p", &vec));
    PetscCall(VecSet(vec, 0.0));
    PetscCall(
        DMSwarmDestroyGlobalVectorFromField(simulation.dm(), "mean-p", &vec));

    PetscCall(simulation.generate_topology(buffer));

    CahnHilliardEquations system_equations(epsilon);
    BC_Container barrier(wall, g.n_open, penalty_factor / Delta_t);

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Profile, tanh fit and history
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    const PetscInt n_bins = 400;
    //! Up to one blob width from the wall, where rho^h is not depleted
    const double r_max = wall - a;
    std::vector<double> r(n_bins + 1), rho, rho_0, rho_old;
    for (PetscInt i = 0; i <= n_bins; i++)
      r[i] = r_max * i / n_bins;

    const double E_ref = SurfaceTension() * LevelSetArea(g.size, g.n_open);
    InterfaceFit fit;
    fit.r0 = g.size;
    fit.l = a;

    FILE *history = nullptr;
    if (rank_MPI == 0) {
      snprintf(OutputFile, MAXC, "%s/%s-history.csv", OutputFolder, name);
      history = fopen(OutputFile, "w");
      PetscCheck(history, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN,
                 "Cannot open %s (does the outputs folder exist?)", OutputFile);
      fprintf(history, "step,time,width,position,plateau,vapour,fit_rms,energy,"
                       "energy_sharp,change,max_speed\n");
    }

    double time = 0.0, speed = 0.0, E = 0.0, change = 0.0;
    bool converged = false;
    PetscInt snapshot = 0;
    for (PetscInt step = 0; step <= NumberSteps && !converged; step++) {

      if (step > 0) {
        PetscCall(Mass_Trasport_Advection_Diffusion(
            Delta_t, simulation, system_equations, barrier, buffer));
        time += Delta_t;
        PetscCall(simulation.regenerate_topology(buffer));
      }

      rho_old = rho;
      PetscCall(DropProfile(simulation, g, beta_value, r, rho, &speed));
      if (step == 0)
        rho_0 = rho;
      fit = FitInterface(r, rho, fit);
      E = ProfileEnergy(r, rho, epsilon, g.n_open);
      change = 0.0;
      for (size_t i = 0; i < rho_old.size(); i++)
        change = std::max(change, std::abs(rho[i] - rho_old[i]));
      converged = step > 0 && change < tol;

      PetscCall(PetscPrintf(PETSC_COMM_WORLD,
                            "step %4" PetscInt_FMT
                            "  t = %9.4g  l/(2 sqrt2 eps) = %.4f  "
                            "r0 = %.4f  rho_in = %.4f  rho_out = %.4f  "
                            "E/E_sharp = %.4f  change = %.2e\n",
                            step, time, fit.l / EquilibriumWidth(epsilon),
                            fit.r0, fit.A, fit.B, E / E_ref, change));
      if (history) {
        fprintf(history,
                "%" PetscInt_FMT ",%.10e,%.10e,%.10e,%.10e,%.10e,%.4e,%.10e,"
                "%.10e,%.4e,%.4e\n",
                step, time, fit.l, fit.r0, fit.A, fit.B, fit.rms, E, E_ref,
                change, speed);
        fflush(history);
      }

      if (step % output_every == 0 || step == NumberSteps || converged) {
        snprintf(OutputFile, MAXC, "%s/%s-%" PetscInt_FMT ".vtp", OutputFolder,
                 name, snapshot++);
        PetscCall(DMSwarmBlobsViewVtk(simulation, OutputFile));
      }
    }
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "\n%s\n",
                          converged ? "Equilibrium reached"
                                    : "Stopped before equilibrium "
                                      "(increase -drop_steps)"));

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Final profile and summary
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    if (history) {
      fclose(history);

      snprintf(OutputFile, MAXC, "%s/%s-profile.csv", OutputFolder, name);
      FILE *fp = fopen(OutputFile, "w");
      PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "Cannot open %s",
                 OutputFile);
      //! Reference: theoretical width, centred at the fitted position
      InterfaceFit theory;
      theory.r0 = fit.r0;
      theory.l = EquilibriumWidth(epsilon);
      fprintf(fp, "r,rho_initial,rho,rho_fit,rho_theory\n");
      for (PetscInt i = 0; i <= n_bins; i++)
        fprintf(fp, "%.6e,%.6e,%.6e,%.6e,%.6e\n", r[i], rho_0[i], rho[i],
                fit(r[i]), theory(r[i]));
      fclose(fp);

      snprintf(OutputFile, MAXC, "%s/%s-summary.csv", OutputFolder, name);
      fp = fopen(OutputFile, "w");
      PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "Cannot open %s",
                 OutputFile);
      fprintf(fp,
              "geometry,epsilon,size,wall,a,dx,n,width,width_theory,position,"
              "plateau,vapour,fit_rms,energy,energy_sharp,converged\n");
      fprintf(fp,
              "%s,%g,%g,%g,%g,%g,%" PetscInt_FMT
              ",%.6e,%.6e,%.6e,%.6e,%.6e,%.4e,%.6e,%.6e,%d\n",
              geometry, epsilon, g.size, wall, a, g.dx, n_particles, fit.l,
              EquilibriumWidth(epsilon), fit.r0, fit.A, fit.B, fit.rms, E,
              E_ref, (int)converged);
      fclose(fp);
    }

    //! Destroy list of neighbors and ghosts while PETSc is alive
    PetscCall(simulation.destroy_topology());
  }

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Finalize HPC libs (PetscFinalize also finalizes MPI, since
    PetscInitialize started it)
    - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscCall(PetscFinalize());
  return 0;
}

/********************************************************************************/
