/**
 * @file examples/coalescence/main.cpp
 * @author Miguel Molinos (migmolper)
 * @brief Coalescence of two Cahn-Hilliard drops with the blob method.
 * @version 0.1
 * @date 2026-12-09
 *
 * Two sharp spheres (rho = 1 inside) of radii R1 and R2, separated by a gap g
 * along x, relax by the JKO scheme with mobility m(rho) = rho. The mollified
 * densities overlap across the gap, a neck forms and the pair relaxes to one
 * drop of radius close to Rf = (R1^3 + R2^3)^{1/3} (less the vapour).
 *
 * The drops sit in a closed capsule: the points within R_c of the segment
 * joining the two centres, R_c = max(R1, R2) + margin. It holds the initial
 * pair and the final drop with little extra volume, so the vapour takes about
 * the same fraction of the mass as in the single drop of examples/droplet.
 *
 * Parameters (PETSc options):
 *   -pair_epsilon 0.8
 *   -pair_radius1 6  -pair_radius2 <radius1>   (left, right drop)
 *   -pair_gap 1.0                               (between the two surfaces)
 *   -pair_wall_margin 3.5                       (R_c = max(R1, R2) + margin)
 *   -pair_penalty_factor 1.0                    (wall stiffness C = factor/dt)
 *   -pair_blob_width 1.0                        (a = beta^{-1/2})
 *   -pair_dx <a/1.45>                           (lattice spacing)
 *   -pair_cutoff_factor 5.0                     (neighbor radius / a)
 *   -pair_dt 15  -pair_steps 300
 *   -pair_tol 5e-4         (stop when the axial profile changes less than tol
 *   -pair_shape_tol 0.05    in one step and the aspect ratio is below
 *                           1 + shape_tol)
 *   -pair_jitter 0.1       (random offset of the lattice, in spacings)
 *   -pair_output_every 10  -pair_name pair
 *   -pair_mpi_grid 2,2,2   -pair_mesh_div 40,40,40
 *
 * Diagnostics, every step (rho^h = sum_p m_p (beta/pi)^{3/2} exp(-beta|x-x_p|^2)):
 *   neck_density  min of rho^h on the axis between the two initial centres,
 *                 at x = x_neck
 *   neck_radius   radius of the level rho^h = 1/2 in the plane x = x_neck
 *                 (average over 16 angles); 0 while the neck is below 1/2
 *   length        distance between the two crossings rho^h = 1/2 on the axis
 *   aspect        sqrt(largest / smallest eigenvalue) of the mass gyration
 *                 tensor of all blobs; 1 for a sphere
 *   r0, width     tanh fit of the angular average around the centre of mass
 *                 (meaningful once the drops have merged)
 *
 * Outputs (folder "outputs", <name> = -pair_name): <name>-<k>.vtp,
 * <name>-history.csv, <name>-axial.csv (axial profile at every output step)
 * and <name>-summary.csv.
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
const char help[] = "Blob3D: coalescence of two Cahn-Hilliard drops";

/********************************************************************************/

/**
 * @brief Capsule container: V = C/2 (d - R_c)^2 where d > R_c, with d the
 * distance from x to the segment [x_a, x_b] on the x axis.
 */
class BC_Capsule : public boundaryCondition {
public:
  BC_Capsule(PetscScalar x_a, PetscScalar x_b, PetscScalar radius,
             PetscScalar penalty)
      : x_a(x_a), x_b(x_b), radius(radius), penalty(penalty) {}

  ~BC_Capsule() override {}

  PetscErrorCode
  add_barrier_potential(PetscScalar *V,
                        const Eigen::Vector3d x_u_k1) const override {
    const PetscScalar gap = offset(x_u_k1).norm() - radius;
    *V = gap > 0.0 ? 0.5 * penalty * gap * gap : 0.0;
    return PETSC_SUCCESS;
  }

  PetscErrorCode
  add_barrier_forces(Eigen::Vector3d &D_V_Dq_u,
                     const Eigen::Vector3d x_u_k1) const override {
    const Eigen::Vector3d u = offset(x_u_k1);
    const PetscScalar d = u.norm();
    D_V_Dq_u.setZero();
    if (d > radius)
      D_V_Dq_u = penalty * (d - radius) / d * u;
    return PETSC_SUCCESS;
  }

private:
  //! x minus its closest point on the segment
  Eigen::Vector3d offset(const Eigen::Vector3d &x) const {
    Eigen::Vector3d u = x;
    u(0) -= std::min(std::max(x(0), x_a), x_b);
    return u;
  }

  PetscScalar x_a, x_b, radius, penalty;
};

/********************************************************************************/

struct PairGeometry {
  double R1, R2;         //! radii of the left and right drops
  double c1, c2;         //! x of their centres
  double R_c;            //! radius of the capsule around [c1, c2]
  double half_x, half_y; //! half lengths of the box (y and z alike)
  double dx;             //! lattice spacing
};

/**
 * @brief In-memory dump with the particles of the two sharp drops on one
 * lattice (the same sequence on every rank).
 */
static dump_file PairInitialDump(const PairGeometry &g, double beta,
                                 double jitter, std::uint64_t seed) {
  const unsigned int dim = NumberDimensions;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> U(-jitter, jitter);

  std::vector<double> q;
  const double x_min = g.c1 - g.R1, x_max = g.c2 + g.R2;
  const double R = std::max(g.R1, g.R2);
  const int nx = (int)std::ceil((x_max - x_min) / g.dx);
  const int ny = (int)std::ceil(2.0 * R / g.dx);
  for (int i = 0; i < nx; i++)
    for (int j = 0; j < ny; j++)
      for (int k = 0; k < ny; k++) {
        const double x = x_min + (i + 0.5) * g.dx;
        const double y = (j + 0.5 - 0.5 * ny) * g.dx;
        const double z = (k + 0.5 - 0.5 * ny) * g.dx;
        const double d1 = (x - g.c1) * (x - g.c1) + y * y + z * z;
        const double d2 = (x - g.c2) * (x - g.c2) + y * y + z * z;
        if (d1 > g.R1 * g.R1 && d2 > g.R2 * g.R2)
          continue;
        q.push_back(x + g.dx * U(rng));
        q.push_back(y + g.dx * U(rng));
        q.push_back(z + g.dx * U(rng));
      }

  const size_t n = q.size() / dim;
  dump_file dump;
  dump.n_particles = (int)n;
  dump.box_x_min = -g.half_x;
  dump.box_x_max = g.half_x;
  dump.box_y_min = -g.half_y;
  dump.box_y_max = g.half_y;
  dump.box_z_min = -g.half_y;
  dump.box_z_max = g.half_y;
  dump.bx = DM_BOUNDARY_NONE;
  dump.by = DM_BOUNDARY_NONE;
  dump.bz = DM_BOUNDARY_NONE;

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

/** @brief Global moments of the swarm. */
struct PairMoments {
  double mass{0.0};
  Eigen::Vector3d centre{Eigen::Vector3d::Zero()};
  double aspect{1.0};
  double max_speed{0.0};
};

/**
 * @brief Mollified density rho^h at the points x (3 per point), the centre of
 * mass, the aspect ratio of the gyration tensor and the largest speed.
 *
 * @param n_radial  if > 0, the last n_radial entries of rho are the angular
 * average of a Gaussian centred at distance s from the centre of mass, at the
 * distances r_radial (exact for a sphere):
 *   (beta/pi)^{3/2} exp(-beta (r-s)^2) (1 - exp(-4 beta r s)) / (4 beta r s).
 */
static PetscErrorCode PairFields(Simulation &simulation, double beta,
                                 const std::vector<double> &x,
                                 const std::vector<double> &r_radial,
                                 std::vector<double> &rho,
                                 std::vector<double> &rho_radial,
                                 PairMoments &moments,
                                 const Eigen::Vector3d *centre_in) {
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

  //! Centre of mass, then second moments about it
  double m[4] = {0.0, 0.0, 0.0, 0.0};
  double speed = 0.0;
  for (PetscInt i = 0; i < n_own; i++) {
    m[0] += mass[i];
    for (unsigned int d = 0; d < dim; d++)
      m[1 + d] += mass[i] * q[i * dim + d];
    Eigen::Map<const Eigen::Vector3d> p_i(&p[i * dim]);
    speed = std::max(speed, p_i.norm() / mass[i]);
  }
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, m, 4, MPI_DOUBLE, MPI_SUM,
                             PETSC_COMM_WORLD));
  PetscCallMPI(MPI_Allreduce(&speed, &moments.max_speed, 1, MPI_DOUBLE,
                             MPI_MAX, PETSC_COMM_WORLD));
  moments.mass = m[0];
  moments.centre = Eigen::Vector3d(m[1], m[2], m[3]) / m[0];
  const Eigen::Vector3d c = centre_in ? *centre_in : moments.centre;

  Eigen::Matrix3d G = Eigen::Matrix3d::Zero();
  for (PetscInt i = 0; i < n_own; i++) {
    const Eigen::Vector3d u =
        Eigen::Map<const Eigen::Vector3d>(&q[i * dim]) - moments.centre;
    G += mass[i] * u * u.transpose();
  }
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, G.data(), 9, MPI_DOUBLE, MPI_SUM,
                             PETSC_COMM_WORLD));
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(G / m[0]);
  moments.aspect = std::sqrt(eig.eigenvalues()(2) /
                             std::max(eig.eigenvalues()(0), 1e-300));

  //! rho^h at the points
  const size_t n_pts = x.size() / 3;
  rho.assign(n_pts, 0.0);
  const double norm = std::pow(beta / M_PI, 1.5);
  for (PetscInt i = 0; i < n_own; i++) {
    Eigen::Map<const Eigen::Vector3d> q_i(&q[i * dim]);
    for (size_t k = 0; k < n_pts; k++) {
      const Eigen::Vector3d u = Eigen::Map<const Eigen::Vector3d>(&x[3 * k]) - q_i;
      const double arg = beta * u.squaredNorm();
      if (arg < 36.0)
        rho[k] += mass[i] * norm * std::exp(-arg);
    }
  }

  //! Angular average around the centre
  rho_radial.assign(r_radial.size(), 0.0);
  for (PetscInt i = 0; i < n_own; i++) {
    const double s =
        (Eigen::Map<const Eigen::Vector3d>(&q[i * dim]) - c).norm();
    for (size_t k = 0; k < r_radial.size(); k++) {
      const double arg = beta * (r_radial[k] - s) * (r_radial[k] - s);
      const double t = 4.0 * beta * r_radial[k] * s;
      if (arg < 36.0)
        rho_radial[k] += mass[i] * norm * std::exp(-arg) *
                         (t > 1e-12 ? -std::expm1(-t) / t : 1.0);
    }
  }
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, rho.data(), (PetscMPIInt)rho.size(),
                             MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD));
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, rho_radial.data(),
                             (PetscMPIInt)rho_radial.size(), MPI_DOUBLE,
                             MPI_SUM, PETSC_COMM_WORLD));

  PetscCall(
      DMSwarmRestoreField(simulation.dm(), "mean-q", NULL, NULL, (void **)&q));
  PetscCall(
      DMSwarmRestoreField(simulation.dm(), "mean-p", NULL, NULL, (void **)&p));
  PetscCall(
      DMSwarmRestoreField(simulation.dm(), "mass", NULL, NULL, (void **)&mass));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/** @brief Linear interpolation of the abscissa where f crosses level. */
static double Crossing(double x0, double f0, double x1, double f1,
                       double level) {
  return f1 == f0 ? x0 : x0 + (level - f0) * (x1 - x0) / (f1 - f0);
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
    char name[256] = "pair";
    PetscReal epsilon = 0.8, a = 1.0, cutoff_factor = 5.0;
    PetscReal gap = 1.0, margin = 3.5, penalty_factor = 1.0;
    PetscReal tol = 5e-4, shape_tol = 0.05, jitter = 0.1;
    PetscReal Delta_t = 15.0;
    PetscInt NumberSteps = 300, output_every = 10;
    PairGeometry g;
    g.R1 = 6.0;

    PetscCall(PetscOptionsGetString(NULL, NULL, "-pair_name", name,
                                    sizeof(name), NULL));
    PetscCall(
        PetscOptionsGetReal(NULL, NULL, "-pair_epsilon", &epsilon, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-pair_radius1", &g.R1, NULL));
    g.R2 = g.R1;
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-pair_radius2", &g.R2, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-pair_gap", &gap, NULL));
    PetscCall(
        PetscOptionsGetReal(NULL, NULL, "-pair_wall_margin", &margin, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-pair_penalty_factor",
                                  &penalty_factor, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-pair_blob_width", &a, NULL));
    //! Neighbors per particle are limited to maxneigh = 2000 (Macros.hpp)
    g.dx = a / 1.45;
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-pair_dx", &g.dx, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-pair_cutoff_factor",
                                  &cutoff_factor, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-pair_dt", &Delta_t, NULL));
    PetscCall(
        PetscOptionsGetInt(NULL, NULL, "-pair_steps", &NumberSteps, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-pair_tol", &tol, NULL));
    PetscCall(
        PetscOptionsGetReal(NULL, NULL, "-pair_shape_tol", &shape_tol, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-pair_jitter", &jitter, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-pair_output_every",
                                 &output_every, NULL));
    PetscCheck(g.R1 > 0.0 && g.R2 > 0.0 && gap >= 0.0 && margin > 0.0,
               PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
               "Radii and margin must be positive and the gap non-negative");

    PetscInt mpi_grid[3] = {2, 2, 2}, mesh_div[3] = {40, 40, 40}, n3 = 3;
    PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-pair_mpi_grid", mpi_grid,
                                      &n3, NULL));
    n3 = 3;
    PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-pair_mesh_div", mesh_div,
                                      &n3, NULL));
    PetscCheck(mpi_grid[0] * mpi_grid[1] * mpi_grid[2] == size_MPI,
               PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
               "-pair_mpi_grid %" PetscInt_FMT ",%" PetscInt_FMT
               ",%" PetscInt_FMT " needs %" PetscInt_FMT " ranks (got %d)",
               mpi_grid[0], mpi_grid[1], mpi_grid[2],
               mpi_grid[0] * mpi_grid[1] * mpi_grid[2], size_MPI);
    size_MPI_X = mpi_grid[0];
    size_MPI_Y = mpi_grid[1];
    size_MPI_Z = mpi_grid[2];
    ndiv_mesh_X = mesh_div[0];
    ndiv_mesh_Y = mesh_div[1];
    ndiv_mesh_Z = mesh_div[2];

    const PetscReal beta_value = 1.0 / (a * a);
    const PetscReal buffer = cutoff_factor * a;

    //! Centres: the gap midpoint at x = (R1 - R2)/2, so that the capsule
    //! [c1, c2] is centred at the origin
    const double shift = 0.5 * (g.R1 - g.R2);
    g.c1 = shift - 0.5 * gap - g.R1;
    g.c2 = shift + 0.5 * gap + g.R2;
    g.R_c = std::max(g.R1, g.R2) + margin;

    //! Smallest box accepted by CreateMesh: every subdomain must be wider
    //! than twice the neighbor radius (it loses up to one mesh cell).
    auto min_length = [&](int d) {
      return 1.001 * 2.0 * buffer /
             (1.0 / mpi_grid[d] - 1.0 / (PetscReal)mesh_div[d]);
    };
    g.half_x = std::max(g.c2 + g.R_c + buffer, 0.5 * min_length(0));
    g.half_y = std::max(
        {g.R_c + buffer, 0.5 * min_length(1), 0.5 * min_length(2)});

    //! Unit density inside the sharp drops
    const PetscReal m_p = g.dx * g.dx * g.dx;

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Initial particles and simulation
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    dump_file dump = PairInitialDump(g, beta_value, jitter, 5489u);
    const PetscInt n_particles = dump.n_particles;
    const double M = n_particles * m_p;
    //! Radius of one sphere of unit density with all the mass
    const double R_f = std::cbrt(3.0 * M / (4.0 * M_PI));

    PetscCall(PetscPrintf(
        PETSC_COMM_WORLD,
        "\n------------------------------------------------------------\n"
        "  Cahn-Hilliard coalescence of two drops\n"
        "------------------------------------------------------------\n"
        " epsilon = %g, radii = (%g, %g), gap = %g, centres x = (%g, %g)\n"
        " capsule radius = %g, n = %" PetscInt_FMT ", m_p = %g, mass = %g\n"
        " a = %g (beta = %g), spacing = %g, neighbor radius = %g\n"
        " box = (%g, %g, %g), dt = %g, max steps = %" PetscInt_FMT "\n"
        " theory: l = 2 sqrt(2) epsilon = %g, merged radius Rf = %g\n\n",
        epsilon, g.R1, g.R2, gap, g.c1, g.c2, g.R_c, n_particles, m_p, M, a,
        beta_value, g.dx, buffer, 2.0 * g.half_x, 2.0 * g.half_y,
        2.0 * g.half_y, Delta_t, NumberSteps, EquilibriumWidth(epsilon),
        R_f));

    Simulation simulation;
    PetscCall(
        simulation.initialize(dump, BackgroundMeshType::DMDA_mesh, buffer));
    DMSwarmBlobsFreeDump(&dump);
    simulation.set_neighbor_cutoff_factor(cutoff_factor);

    Vec vec;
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

    CahnHilliardEquations system_equations(epsilon);
    BC_Capsule barrier(g.c1, g.c2, g.R_c, penalty_factor / Delta_t);

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Sampling points: axis, neck plane, radial average
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    //! Axis: x in [c1 - R_c, c2 + R_c]
    const PetscInt n_axis = 400, n_angles = 16, n_neck = 160, n_bins = 300;
    const double x_lo = g.c1 - g.R_c, x_hi = g.c2 + g.R_c;
    std::vector<double> x_axis(n_axis + 1);
    for (PetscInt i = 0; i <= n_axis; i++)
      x_axis[i] = x_lo + (x_hi - x_lo) * i / n_axis;
    std::vector<double> r_neck(n_neck + 1);
    for (PetscInt i = 0; i <= n_neck; i++)
      r_neck[i] = g.R_c * i / n_neck;
    //! Radial average up to one blob width from the capsule
    std::vector<double> r_radial(n_bins + 1);
    for (PetscInt i = 0; i <= n_bins; i++)
      r_radial[i] = (g.R_c - a) * i / n_bins;

    InterfaceFit fit;
    fit.r0 = R_f;
    fit.l = EquilibriumWidth(epsilon);

    FILE *history = nullptr, *axial = nullptr;
    if (rank_MPI == 0) {
      snprintf(OutputFile, MAXC, "%s/%s-history.csv", OutputFolder, name);
      history = fopen(OutputFile, "w");
      PetscCheck(history, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN,
                 "Cannot open %s (does the outputs folder exist?)", OutputFile);
      fprintf(history,
              "step,time,neck_x,neck_density,neck_radius,length,aspect,"
              "r0,width,plateau,vapour,fit_rms,change,max_speed\n");
      snprintf(OutputFile, MAXC, "%s/%s-axial.csv", OutputFolder, name);
      axial = fopen(OutputFile, "w");
      PetscCheck(axial, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "Cannot open %s",
                 OutputFile);
      fprintf(axial, "step,time,x,rho\n");
    }

    std::vector<double> pts, rho, rho_radial, rho_axis, rho_old;
    PairMoments moments;
    double time = 0.0, change = 0.0;
    double neck_x = 0.0, neck_density = 0.0, neck_radius = 0.0, length = 0.0;
    bool converged = false;
    PetscInt snapshot = 0;
    for (PetscInt step = 0; step <= NumberSteps && !converged; step++) {

      if (step > 0) {
        PetscCall(Mass_Trasport_Advection_Diffusion(
            Delta_t, simulation, system_equations, barrier, buffer));
        time += Delta_t;
        PetscCall(simulation.regenerate_topology(buffer));
      }

      //! 1) Axis through the centre of mass (and the radial average)
      PetscCall(PairFields(simulation, beta_value, {}, {}, rho, rho_radial,
                           moments, nullptr));
      const Eigen::Vector3d c = moments.centre;
      pts.resize(3 * (n_axis + 1));
      for (PetscInt i = 0; i <= n_axis; i++) {
        pts[3 * i] = x_axis[i];
        pts[3 * i + 1] = c(1);
        pts[3 * i + 2] = c(2);
      }
      rho_old = rho_axis;
      PetscCall(PairFields(simulation, beta_value, pts, r_radial, rho_axis,
                           rho_radial, moments, &c));

      //! Neck: minimum of the axial profile between the initial centres
      PetscInt i_neck = -1;
      for (PetscInt i = 0; i <= n_axis; i++)
        if (x_axis[i] > g.c1 && x_axis[i] < g.c2 &&
            (i_neck < 0 || rho_axis[i] < rho_axis[i_neck]))
          i_neck = i;
      neck_x = x_axis[i_neck];
      neck_density = rho_axis[i_neck];

      //! Length: outermost crossings of 1/2 on the axis
      length = 0.0;
      PetscInt i_l = 0, i_r = n_axis;
      while (i_l < n_axis && rho_axis[i_l + 1] < 0.5)
        i_l++;
      while (i_r > 0 && rho_axis[i_r - 1] < 0.5)
        i_r--;
      if (i_l < i_r)
        length = Crossing(x_axis[i_r - 1], rho_axis[i_r - 1], x_axis[i_r],
                          rho_axis[i_r], 0.5) -
                 Crossing(x_axis[i_l], rho_axis[i_l], x_axis[i_l + 1],
                          rho_axis[i_l + 1], 0.5);

      //! 2) Neck plane x = neck_x, radial lines at n_angles angles
      pts.resize(3 * (n_neck + 1) * n_angles);
      for (PetscInt k = 0; k < n_angles; k++) {
        const double theta = 2.0 * M_PI * k / n_angles;
        for (PetscInt i = 0; i <= n_neck; i++) {
          double *x = &pts[3 * (k * (n_neck + 1) + i)];
          x[0] = neck_x;
          x[1] = c(1) + r_neck[i] * std::cos(theta);
          x[2] = c(2) + r_neck[i] * std::sin(theta);
        }
      }
      std::vector<double> unused;
      PetscCall(PairFields(simulation, beta_value, pts, {}, rho, unused,
                           moments, &c));
      std::vector<double> rho_neck(n_neck + 1, 0.0);
      for (PetscInt k = 0; k < n_angles; k++)
        for (PetscInt i = 0; i <= n_neck; i++)
          rho_neck[i] += rho[k * (n_neck + 1) + i] / n_angles;
      neck_radius = 0.0;
      if (rho_neck[0] >= 0.5) {
        PetscInt i = 0;
        while (i < n_neck && rho_neck[i + 1] >= 0.5)
          i++;
        neck_radius = i < n_neck ? Crossing(r_neck[i], rho_neck[i],
                                            r_neck[i + 1], rho_neck[i + 1], 0.5)
                                 : r_neck[n_neck];
      }

      //! 3) tanh fit of the radial average
      fit = FitInterface(r_radial, rho_radial, fit);

      change = 0.0;
      for (size_t i = 0; i < rho_old.size(); i++)
        change = std::max(change, std::abs(rho_axis[i] - rho_old[i]));
      converged =
          step > 0 && change < tol && moments.aspect < 1.0 + shape_tol;

      PetscCall(PetscPrintf(
          PETSC_COMM_WORLD,
          "step %4" PetscInt_FMT "  t = %9.4g  neck: rho = %.4f  r = %.4f  "
          "length/(2 Rf) = %.4f  aspect = %.4f  r0/Rf = %.4f  "
          "l/(2 sqrt2 eps) = %.4f  change = %.2e\n",
          step, time, neck_density, neck_radius, length / (2.0 * R_f),
          moments.aspect, fit.r0 / R_f, fit.l / EquilibriumWidth(epsilon),
          change));
      if (history) {
        fprintf(history,
                "%" PetscInt_FMT ",%.10e,%.6e,%.10e,%.10e,%.10e,%.10e,%.10e,"
                "%.10e,%.10e,%.10e,%.4e,%.4e,%.4e\n",
                step, time, neck_x, neck_density, neck_radius, length,
                moments.aspect, fit.r0, fit.l, fit.A, fit.B, fit.rms, change,
                moments.max_speed);
        fflush(history);
      }

      if (step % output_every == 0 || step == NumberSteps || converged) {
        snprintf(OutputFile, MAXC, "%s/%s-%" PetscInt_FMT ".vtp", OutputFolder,
                 name, snapshot++);
        PetscCall(DMSwarmBlobsViewVtk(simulation, OutputFile));
        if (axial) {
          for (PetscInt i = 0; i <= n_axis; i++)
            fprintf(axial, "%" PetscInt_FMT ",%.6e,%.6e,%.6e\n", step, time,
                    x_axis[i], rho_axis[i]);
          fflush(axial);
        }
      }
    }
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "\n%s\n",
                          converged ? "One drop in equilibrium"
                                    : "Stopped before equilibrium "
                                      "(increase -pair_steps)"));

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Summary
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    if (history) {
      fclose(history);
      fclose(axial);

      snprintf(OutputFile, MAXC, "%s/%s-summary.csv", OutputFolder, name);
      FILE *fp = fopen(OutputFile, "w");
      PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "Cannot open %s",
                 OutputFile);
      fprintf(fp, "epsilon,radius1,radius2,gap,capsule,a,dx,n,mass,"
                  "merged_radius,time,neck_radius,length,aspect,r0,width,"
                  "width_theory,plateau,vapour,converged\n");
      fprintf(fp,
              "%g,%g,%g,%g,%g,%g,%g,%" PetscInt_FMT
              ",%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%d\n",
              epsilon, g.R1, g.R2, gap, g.R_c, a, g.dx, n_particles, M, R_f,
              time, neck_radius, length, moments.aspect, fit.r0, fit.l,
              EquilibriumWidth(epsilon), fit.A, fit.B, (int)converged);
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
