/**
 * @file examples/ripening/main.cpp
 * @author Miguel Molinos (migmolper)
 * @brief Ostwald ripening of Cahn-Hilliard drops with the blob method.
 * @version 0.1
 * @date 2026-12-10
 *
 * K sharp spheres (rho = 1 inside) of different radii, far enough apart not
 * to touch, relax by the JKO scheme with mobility m(rho) = rho. A curved drop
 * has a chemical potential mu ~ 2 sigma / R (Gibbs-Thomson), so the vapour in
 * contact with a small drop is denser than near a large one. Linearising the
 * double well W = rho^2 (rho-1)^2 / 4 at rho = 0 (W' ~ rho/2) gives
 *   rho_vapour(R) ~ 2 epsilon mu = 4 epsilon sigma / R,  sigma = 1/(6 sqrt 2).
 * Mass diffuses through the vapour from the small drops to the large ones:
 * the small drops shrink and vanish, the large ones grow (coarsening), and the
 * closed system ends as one drop of radius close to Rf = (sum R_i^3)^{1/3}
 * (less the vapour). Unlike examples/coalescence the drops never touch: the
 * gap must be several interface widths l = 2 sqrt(2) epsilon.
 *
 * Layouts (-ripen_layout):
 *   line     the drops on the x axis, a gap g between neighbouring surfaces,
 *            in the capsule of radius R_c = max R_i + margin around the
 *            segment joining the first and last centres (as in coalescence)
 *   cluster  the drops at random in a cubic box of side L, periodic in x, y
 *            and z (no wall), at least g apart surface to surface (minimum
 *            image). The drops are sorted by radius: drop 0 is the largest.
 *            Periodic directions need at least 2 MPI ranks each.
 *
 * Parameters (PETSc options):
 *   -ripen_layout line
 *   -ripen_epsilon 0.8
 *   -ripen_radii 5,3                (radii, at most 64 drops)
 *   -ripen_gap 6.0                  (between neighbouring surfaces)
 *   -ripen_wall_margin 3.5          (line: from the drops to the wall)
 *   -ripen_n_drops 8                (cluster, when -ripen_radii is not given:
 *   -ripen_radius_min 2.5            radii uniform in [min, max])
 *   -ripen_radius_max 4.5
 *   -ripen_box_length <auto>        (cluster: L; by default the drops,
 *                                    swollen by g/2, fill 25% of the box. It
 *                                    is rounded up to a multiple of dx and to
 *                                    the smallest box the mesh accepts)
 *   -ripen_seed 5489                (cluster: radii and positions)
 *   -ripen_penalty_factor 1.0       (line: wall stiffness C = factor/dt)
 *   -ripen_blob_width 1.0           (a = beta^{-1/2})
 *   -ripen_dx <a/1.45>              (lattice spacing)
 *   -ripen_cutoff_factor 5.0        (neighbor radius / a)
 *   -ripen_dt 15  -ripen_steps 3000
 *   -ripen_energy_tol 1e-7          (stop when the total energy changes less
 *   -ripen_energy_steps 5            than tol, relative to |E|, in each of
 *                                    energy_steps consecutive steps)
 *   -ripen_jitter 0.1               (random offset of the lattice, in spacings)
 *   -ripen_output_every 10  -ripen_name ripen
 *   -ripen_mpi_grid 2,2,2   -ripen_mesh_div 40,40,40
 *
 * Diagnostics, every step (rho^h = sum_p m_p (beta/pi)^{3/2} exp(-beta|x-x_p|^2)):
 *   Each blob belongs to the live drop k that minimises |x - c_k| - r_k (the
 *   distance to its surface, with the minimum image in the periodic box), so
 *   the vapour is split at the middle of the gaps. For every live drop:
 *   centre          centre of mass of its blobs
 *   mass            mass of its blobs (drop and its share of the vapour)
 *   centre_density  rho^h at the centre (all blobs)
 *   r0, width       tanh fit of the angular average of its blobs around the
 *                   centre, up to half the gap to the nearest live drop
 *   plateau, vapour inner and outer levels of the fit (the vapour level is
 *                   compared with 4 epsilon sigma / r0)
 *   A drop is dissolved when its centre density falls below 1/2: it gets
 *   r0 = 0 and its blobs go to the other drops from then on.
 *
 * Total energy, every step (the free energy the JKO step minimises, without
 * the transport term; the same kernels and neighbor lists as the solver):
 *   E = sum_u m_u [ (epsilon/2) sum_j m_j K_beta(x_u - x_j)
 *                   + psi(rho_u)/epsilon + V(x_u) ],
 *   rho_u = sum_j m_j phi_beta(x_u - x_j),  psi(s) = s (s-1)^2 / 4,
 * with j over the neighbor list of u (u included) and V the wall (line).
 *
 * Outputs (folder "outputs", <name> = -ripen_name): <name>-<k>.vtp,
 * <name>-history.csv (one row per step), <name>-drops.csv (one row per drop
 * and step), <name>-summary.csv and, for ParaView, <name>-box.vtk (the
 * computational box: the periodic cell in the cluster layout) and, in the
 * line layout, <name>-wall.vtk (the capsule wall).
 *
 * @copyright Copyright (c) 2026
 */

#include "Blobs/Blob-Function.hpp"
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
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <vector>

//! Set help message
const char help[] = "Blob3D: Ostwald ripening of Cahn-Hilliard drops";

//! Largest number of drops read from -ripen_radii
#define MAX_DROPS 64

/********************************************************************************/

/**
 * @brief Capsule container: V = C/2 (d - R_c)^2 where d > R_c, with d the
 * distance from x to the segment [x_a, x_b] on the x axis. With x_a = x_b = 0
 * it is a sphere of radius R_c centred at the origin.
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

  //! Distance from x to the wall (negative outside)
  PetscScalar distance_to_wall(const Eigen::Vector3d &x) const {
    return radius - offset(x).norm();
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

/** @brief No wall: the periodic box closes the system. */
class BC_None : public boundaryCondition {
public:
  ~BC_None() override {}

  PetscErrorCode add_barrier_potential(PetscScalar *V,
                                       const Eigen::Vector3d) const override {
    *V = 0.0;
    return PETSC_SUCCESS;
  }

  PetscErrorCode add_barrier_forces(Eigen::Vector3d &D_V_Dq_u,
                                    const Eigen::Vector3d) const override {
    D_V_Dq_u.setZero();
    return PETSC_SUCCESS;
  }
};

/********************************************************************************/

struct Layout {
  std::vector<Eigen::Vector3d> c; //! initial centres
  std::vector<double> R;          //! initial radii
  double x_a{0.0}, x_b{0.0};      //! capsule segment on the x axis
  double R_c{0.0};                //! capsule (or sphere) radius
  double half_x{0.0}, half_y{0.0}; //! half lengths of the box (y and z alike)
  double dx{0.0};                 //! lattice spacing
  bool periodic{false};           //! cluster: periodic cube of side 2 half_x

  //! x - y, with the minimum image in the periodic box
  Eigen::Vector3d delta(const Eigen::Vector3d &x,
                        const Eigen::Vector3d &y) const {
    Eigen::Vector3d u = x - y;
    if (periodic) {
      const double L = 2.0 * half_x;
      for (int d = 0; d < 3; d++)
        u(d) -= L * std::round(u(d) / L);
    }
    return u;
  }

  //! x moved into the box [-half_x, half_x)^3 (periodic only)
  Eigen::Vector3d wrap(Eigen::Vector3d x) const {
    if (periodic) {
      const double L = 2.0 * half_x;
      for (int d = 0; d < 3; d++)
        x(d) -= L * std::floor((x(d) + half_x) / L);
    }
    return x;
  }
};

/** @brief Drops on the x axis, centred at the origin, gap between surfaces. */
static void LineLayout(const std::vector<double> &R, double gap, double margin,
                       Layout &L) {
  const size_t K = R.size();
  L.R = R;
  L.c.assign(K, Eigen::Vector3d::Zero());
  for (size_t i = 1; i < K; i++)
    L.c[i](0) = L.c[i - 1](0) + R[i - 1] + gap + R[i];
  const double shift = 0.5 * (L.c[0](0) + L.c[K - 1](0));
  for (size_t i = 0; i < K; i++)
    L.c[i](0) -= shift;
  L.x_a = L.c[0](0);
  L.x_b = L.c[K - 1](0);
  L.R_c = *std::max_element(R.begin(), R.end()) + margin;
}

/**
 * @brief Drops at random in the periodic cube [-L/2, L/2)^3 (random sequential
 * addition, largest first, minimum image distances). L = 2 half_x must be set.
 * Returns false if a drop does not fit.
 */
static bool ClusterLayout(std::vector<double> R, double gap,
                          std::mt19937_64 &rng, Layout &L) {
  std::sort(R.begin(), R.end(), std::greater<double>());
  L.R = R;
  L.c.clear();
  L.x_a = L.x_b = 0.0;
  L.R_c = 0.0;
  L.periodic = true;
  L.half_y = L.half_x;

  //! A drop and its gap must not overlap their own image
  if (2.0 * R[0] + gap > 2.0 * L.half_x)
    return false;

  std::uniform_real_distribution<double> U(-L.half_x, L.half_x);
  for (size_t i = 0; i < R.size(); i++) {
    bool placed = false;
    for (int t = 0; t < 200000 && !placed; t++) {
      const Eigen::Vector3d c(U(rng), U(rng), U(rng));
      placed = true;
      for (size_t j = 0; j < L.c.size() && placed; j++)
        placed = L.delta(c, L.c[j]).norm() >= R[i] + R[j] + gap;
      if (placed)
        L.c.push_back(c);
    }
    if (!placed)
      return false;
  }
  return true;
}

/**
 * @brief In-memory dump with the particles of the sharp drops on one lattice
 * (the same sequence on every rank).
 */
static dump_file RipeningInitialDump(const Layout &L, double beta,
                                     double jitter, std::uint64_t seed) {
  const unsigned int dim = NumberDimensions;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> U(-jitter, jitter);

  //! Bounding box of the drops, or the whole box if periodic (its side is a
  //! multiple of dx, so the lattice is continuous across the faces)
  Eigen::Vector3d lo = Eigen::Vector3d::Constant(1e300), hi = -lo;
  for (size_t k = 0; k < L.c.size(); k++) {
    lo = lo.cwiseMin(L.c[k] - Eigen::Vector3d::Constant(L.R[k]));
    hi = hi.cwiseMax(L.c[k] + Eigen::Vector3d::Constant(L.R[k]));
  }
  if (L.periodic) {
    lo = Eigen::Vector3d::Constant(-L.half_x);
    hi = Eigen::Vector3d::Constant(L.half_x);
  }
  int n[3];
  for (int d = 0; d < 3; d++)
    n[d] = (int)std::lround((hi(d) - lo(d)) / L.dx);

  std::vector<double> q;
  for (int i = 0; i < n[0]; i++)
    for (int j = 0; j < n[1]; j++)
      for (int k = 0; k < n[2]; k++) {
        const Eigen::Vector3d x =
            lo + L.dx * Eigen::Vector3d(i + 0.5, j + 0.5, k + 0.5);
        bool inside = false;
        for (size_t p = 0; p < L.c.size() && !inside; p++)
          inside = L.delta(x, L.c[p]).squaredNorm() <= L.R[p] * L.R[p];
        if (!inside)
          continue;
        Eigen::Vector3d y = x;
        for (int d = 0; d < 3; d++)
          y(d) += L.dx * U(rng);
        y = L.wrap(y);
        for (int d = 0; d < 3; d++)
          q.push_back(y(d));
      }

  const size_t np = q.size() / dim;
  dump_file dump;
  dump.n_particles = (int)np;
  dump.box_x_min = -L.half_x;
  dump.box_x_max = L.half_x;
  dump.box_y_min = -L.half_y;
  dump.box_y_max = L.half_y;
  dump.box_z_min = -L.half_y;
  dump.box_z_max = L.half_y;
  const DMBoundaryType b = L.periodic ? DM_BOUNDARY_PERIODIC : DM_BOUNDARY_NONE;
  dump.bx = b;
  dump.by = b;
  dump.bz = b;

  //! calloc: released by DMSwarmBlobsFreeDump
  dump.beta = (double *)calloc(np, sizeof(double));
  dump.beta_bcc = (int *)calloc(np, sizeof(int));
  dump.gamma = (double *)calloc(np, sizeof(double));
  dump.gamma_bcc = (int *)calloc(np, sizeof(int));
  dump.mean_q = (double *)calloc(np * dim, sizeof(double));
  dump.stdv_q = (double *)calloc(np, sizeof(double));
  dump.xi = (double *)calloc(np, sizeof(double));
  dump.type = (int *)calloc(np, sizeof(int));
  std::copy(q.begin(), q.end(), dump.mean_q);
  std::fill(dump.beta, dump.beta + np, beta);
  return dump;
}

/********************************************************************************/

/** @brief Legacy VTK polydata (ASCII) with quadrilateral faces. */
static PetscErrorCode WriteVtkQuads(const char *file,
                                    const std::vector<Eigen::Vector3d> &pts,
                                    const std::vector<std::array<int, 4>> &quads,
                                    const char *title) {
  PetscFunctionBeginUser;
  FILE *fp = fopen(file, "w");
  PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN,
             "Cannot open %s (does the outputs folder exist?)", file);
  fprintf(fp, "# vtk DataFile Version 3.0\n%s\nASCII\nDATASET POLYDATA\n",
          title);
  fprintf(fp, "POINTS %zu double\n", pts.size());
  for (const Eigen::Vector3d &x : pts)
    fprintf(fp, "%.10e %.10e %.10e\n", x(0), x(1), x(2));
  fprintf(fp, "POLYGONS %zu %zu\n", quads.size(), 5 * quads.size());
  for (const std::array<int, 4> &f : quads)
    fprintf(fp, "4 %d %d %d %d\n", f[0], f[1], f[2], f[3]);
  fclose(fp);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/** @brief The computational box [-half_x, half_x] x [-half_y, half_y]^2. */
static PetscErrorCode WriteBoxVtk(const char *file, const Layout &L) {
  PetscFunctionBeginUser;
  //! Corner i: bit 0 -> x, bit 1 -> y, bit 2 -> z
  std::vector<Eigen::Vector3d> pts(8);
  for (int i = 0; i < 8; i++)
    pts[i] = Eigen::Vector3d((i & 1) ? L.half_x : -L.half_x,
                             (i & 2) ? L.half_y : -L.half_y,
                             (i & 4) ? L.half_y : -L.half_y);
  const std::vector<std::array<int, 4>> quads = {
      {0, 2, 6, 4}, {1, 3, 7, 5}, {0, 1, 5, 4},
      {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 5, 7, 6}};
  PetscCall(WriteVtkQuads(file, pts, quads,
                          L.periodic ? "Blob3D ripening: periodic cell"
                                     : "Blob3D ripening: computational box"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/**
 * @brief The capsule wall: the profile of two hemispheres of radius R_c at
 * x_a and x_b joined by a cylinder, revolved about the x axis.
 */
static PetscErrorCode WriteCapsuleVtk(const char *file, const Layout &L) {
  PetscFunctionBeginUser;
  const int n_phi = 16, n_theta = 48;
  //! Profile (x, r): left cap from the pole to the equator, then right cap
  std::vector<std::array<double, 2>> profile;
  for (int i = 0; i <= n_phi; i++) {
    const double phi = M_PI - 0.5 * M_PI * i / n_phi;
    profile.push_back({L.x_a + L.R_c * std::cos(phi), L.R_c * std::sin(phi)});
  }
  for (int i = 0; i <= n_phi; i++) {
    const double phi = 0.5 * M_PI - 0.5 * M_PI * i / n_phi;
    profile.push_back({L.x_b + L.R_c * std::cos(phi), L.R_c * std::sin(phi)});
  }
  std::vector<Eigen::Vector3d> pts;
  for (const auto &xr : profile)
    for (int j = 0; j < n_theta; j++) {
      const double theta = 2.0 * M_PI * j / n_theta;
      pts.emplace_back(xr[0], xr[1] * std::cos(theta),
                       xr[1] * std::sin(theta));
    }
  std::vector<std::array<int, 4>> quads;
  for (int i = 0; i + 1 < (int)profile.size(); i++)
    for (int j = 0; j < n_theta; j++) {
      const int jn = (j + 1) % n_theta;
      quads.push_back({i * n_theta + j, i * n_theta + jn,
                       (i + 1) * n_theta + jn, (i + 1) * n_theta + j});
    }
  PetscCall(WriteVtkQuads(file, pts, quads, "Blob3D ripening: capsule wall"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/

/** @brief State of one drop. */
struct DropState {
  bool alive{true};
  double death_time{-1.0};
  Eigen::Vector3d c{Eigen::Vector3d::Zero()}; //! centre of mass of its blobs
  double r{0.0};                //! radius: tanh fit (initial R at step 0)
  double mass{0.0};             //! mass of its blobs
  double centre_density{1.0};   //! rho^h at c
  InterfaceFit fit;
  std::vector<double> r_radial, rho_radial;
};

/** @brief Global moments of the swarm. */
struct SwarmMoments {
  double mass{0.0};
  double max_speed{0.0};
};

/**
 * @brief Splits the blobs among the live drops, updates their centres and
 * masses, the density at the centres and the angular average of each drop
 * around its centre at the distances r_radial (exact for a sphere):
 *   (beta/pi)^{3/2} exp(-beta (r-s)^2) (1 - exp(-4 beta r s)) / (4 beta r s).
 */
static PetscErrorCode DropFields(Simulation &simulation, double beta,
                                 const Layout &L,
                                 std::vector<DropState> &drops,
                                 SwarmMoments &moments) {
  PetscFunctionBeginUser;

  const unsigned int dim = NumberDimensions;
  const size_t K = drops.size();
  const PetscInt n_own = simulation.n_sites_local();
  const PetscReal *q, *p, *mass;
  PetscCall(
      DMSwarmGetField(simulation.dm(), "mean-q", NULL, NULL, (void **)&q));
  PetscCall(
      DMSwarmGetField(simulation.dm(), "mean-p", NULL, NULL, (void **)&p));
  PetscCall(
      DMSwarmGetField(simulation.dm(), "mass", NULL, NULL, (void **)&mass));

  //! 1) Owner of each blob, mass and centre of mass of each drop (offsets
  //! from the previous centre, so a drop across a periodic face is whole)
  std::vector<int> owner(n_own, -1);
  std::vector<double> m(4 * K + 1, 0.0);
  double speed = 0.0;
  for (PetscInt i = 0; i < n_own; i++) {
    Eigen::Map<const Eigen::Vector3d> q_i(&q[i * dim]);
    double best = std::numeric_limits<double>::max();
    for (size_t k = 0; k < K; k++) {
      if (!drops[k].alive)
        continue;
      const double s = L.delta(q_i, drops[k].c).norm() - drops[k].r;
      if (s < best) {
        best = s;
        owner[i] = (int)k;
      }
    }
    m[4 * K] += mass[i];
    if (owner[i] >= 0) {
      const size_t k = owner[i];
      const Eigen::Vector3d u = L.delta(q_i, drops[k].c);
      m[4 * k] += mass[i];
      for (unsigned int d = 0; d < dim; d++)
        m[4 * k + 1 + d] += mass[i] * u(d);
    }
    Eigen::Map<const Eigen::Vector3d> p_i(&p[i * dim]);
    speed = std::max(speed, p_i.norm() / mass[i]);
  }
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, m.data(), (PetscMPIInt)m.size(),
                             MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD));
  PetscCallMPI(MPI_Allreduce(&speed, &moments.max_speed, 1, MPI_DOUBLE,
                             MPI_MAX, PETSC_COMM_WORLD));
  moments.mass = m[4 * K];
  for (size_t k = 0; k < K; k++) {
    if (!drops[k].alive)
      continue;
    drops[k].mass = m[4 * k];
    if (m[4 * k] > 0.0)
      drops[k].c = L.wrap(
          drops[k].c +
          Eigen::Vector3d(m[4 * k + 1], m[4 * k + 2], m[4 * k + 3]) / m[4 * k]);
  }

  //! 2) Density at the centres (all blobs) and radial average (own blobs)
  std::vector<size_t> offset(K + 1, 0);
  for (size_t k = 0; k < K; k++)
    offset[k + 1] =
        offset[k] + (drops[k].alive ? drops[k].r_radial.size() : 0);
  std::vector<double> acc(offset[K] + K, 0.0);
  const double norm = std::pow(beta / M_PI, 1.5);
  for (PetscInt i = 0; i < n_own; i++) {
    Eigen::Map<const Eigen::Vector3d> q_i(&q[i * dim]);
    for (size_t k = 0; k < K; k++) {
      if (!drops[k].alive)
        continue;
      const double arg = beta * L.delta(q_i, drops[k].c).squaredNorm();
      if (arg < 36.0)
        acc[offset[K] + k] += mass[i] * norm * std::exp(-arg);
    }
    if (owner[i] < 0)
      continue;
    const size_t k = owner[i];
    const double s = L.delta(q_i, drops[k].c).norm();
    const std::vector<double> &r = drops[k].r_radial;
    for (size_t b = 0; b < r.size(); b++) {
      const double arg = beta * (r[b] - s) * (r[b] - s);
      const double t = 4.0 * beta * r[b] * s;
      if (arg < 36.0)
        acc[offset[k] + b] += mass[i] * norm * std::exp(-arg) *
                              (t > 1e-12 ? -std::expm1(-t) / t : 1.0);
    }
  }
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, acc.data(),
                             (PetscMPIInt)acc.size(), MPI_DOUBLE, MPI_SUM,
                             PETSC_COMM_WORLD));
  for (size_t k = 0; k < K; k++) {
    if (!drops[k].alive)
      continue;
    drops[k].centre_density = acc[offset[K] + k];
    drops[k].rho_radial.assign(acc.begin() + offset[k],
                               acc.begin() + offset[k + 1]);
  }

  PetscCall(
      DMSwarmRestoreField(simulation.dm(), "mean-q", NULL, NULL, (void **)&q));
  PetscCall(
      DMSwarmRestoreField(simulation.dm(), "mean-p", NULL, NULL, (void **)&p));
  PetscCall(
      DMSwarmRestoreField(simulation.dm(), "mass", NULL, NULL, (void **)&mass));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/

/** @brief Parts of the total energy. */
struct Energy {
  double gradient{0.0}; //! (epsilon/2) sum m_u m_j K_beta
  double well{0.0};     //! sum m_u psi(rho_u) / epsilon
  double wall{0.0};     //! sum m_u V(x_u)
  double total() const { return gradient + well + wall; }
};

/**
 * @brief Total energy of the swarm with the neighbor lists of the last
 * generate/regenerate_topology (owned and ghost blobs). Distances use the
 * minimum image, so it does not matter whether the ghosts are stored shifted.
 */
static PetscErrorCode TotalEnergy(Simulation &simulation, const Layout &L,
                                  double epsilon,
                                  boundaryCondition &wall, Energy &E) {
  PetscFunctionBeginUser;

  const unsigned int dim = NumberDimensions;
  const PetscInt n_own = simulation.n_sites_local();
  IS *neighs = simulation.mechanical_neighs_idx();
  const PetscReal *q, *mass, *beta;
  PetscCall(
      DMSwarmGetField(simulation.dm(), "mean-q", NULL, NULL, (void **)&q));
  PetscCall(
      DMSwarmGetField(simulation.dm(), "mass", NULL, NULL, (void **)&mass));
  PetscCall(
      DMSwarmGetField(simulation.dm(), "beta", NULL, NULL, (void **)&beta));

  Blob shapefunc;
  double e[3] = {0.0, 0.0, 0.0};
  for (PetscInt u = 0; u < n_own; u++) {
    PetscInt n_list = 0;
    const PetscInt *list = nullptr;
    PetscCall(ISGetSize(neighs[u], &n_list));
    if (n_list > 0)
      PetscCall(ISGetIndices(neighs[u], &list));

    const Eigen::Vector3d x_u = Eigen::Map<const Eigen::Vector3d>(&q[u * dim]);
    double rho_u = 0.0, interaction = 0.0;
    for (PetscInt idx = 0; idx < n_list; idx++) {
      const PetscInt j = list[idx];
      //! Image of x_j closest to x_u
      const Eigen::Vector3d x_j =
          x_u - L.delta(x_u, Eigen::Map<const Eigen::Vector3d>(&q[j * dim]));
      rho_u += mass[j] * shapefunc.N_i(x_u, x_j, beta[j]);
      interaction += mass[j] * shapefunc.K(x_u, x_j, beta[u]);
    }
    if (n_list > 0)
      PetscCall(ISRestoreIndices(neighs[u], &list));

    PetscScalar V = 0.0;
    PetscCall(wall.add_barrier_potential(&V, x_u));
    e[0] += 0.5 * epsilon * mass[u] * interaction;
    e[1] += mass[u] * 0.25 * rho_u * (rho_u - 1.0) * (rho_u - 1.0) / epsilon;
    e[2] += mass[u] * V;
  }
  PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, e, 3, MPI_DOUBLE, MPI_SUM,
                             PETSC_COMM_WORLD));
  E.gradient = e[0];
  E.well = e[1];
  E.wall = e[2];

  PetscCall(
      DMSwarmRestoreField(simulation.dm(), "mean-q", NULL, NULL, (void **)&q));
  PetscCall(
      DMSwarmRestoreField(simulation.dm(), "mass", NULL, NULL, (void **)&mass));
  PetscCall(
      DMSwarmRestoreField(simulation.dm(), "beta", NULL, NULL, (void **)&beta));
  PetscFunctionReturn(PETSC_SUCCESS);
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
    char name[256] = "ripen", layout[32] = "line";
    PetscReal epsilon = 0.8, a = 1.0, cutoff_factor = 5.0;
    PetscReal gap = 6.0, margin = 3.5, penalty_factor = 1.0;
    PetscReal radius_min = 2.5, radius_max = 4.5, box_length = -1.0;
    PetscReal energy_tol = 1e-7, jitter = 0.1;
    PetscInt energy_steps = 5;
    PetscReal Delta_t = 15.0;
    PetscInt NumberSteps = 3000, output_every = 10, n_drops = 8, seed = 5489;
    Layout L;

    PetscCall(PetscOptionsGetString(NULL, NULL, "-ripen_name", name,
                                    sizeof(name), NULL));
    PetscCall(PetscOptionsGetString(NULL, NULL, "-ripen_layout", layout,
                                    sizeof(layout), NULL));
    const bool cluster = std::strcmp(layout, "cluster") == 0;
    PetscCheck(cluster || std::strcmp(layout, "line") == 0, PETSC_COMM_WORLD,
               PETSC_ERR_ARG_WRONG,
               "-ripen_layout %s: expected line or cluster", layout);
    PetscCall(
        PetscOptionsGetReal(NULL, NULL, "-ripen_epsilon", &epsilon, NULL));

    PetscReal radii[MAX_DROPS] = {5.0, 3.0};
    PetscInt n_radii = MAX_DROPS;
    PetscBool radii_set = PETSC_FALSE;
    PetscCall(PetscOptionsGetRealArray(NULL, NULL, "-ripen_radii", radii,
                                       &n_radii, &radii_set));
    if (!radii_set)
      n_radii = 2;
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-ripen_n_drops", &n_drops, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-ripen_radius_min", &radius_min,
                                  NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-ripen_radius_max", &radius_max,
                                  NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-ripen_box_length", &box_length,
                                  NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-ripen_seed", &seed, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-ripen_gap", &gap, NULL));
    PetscCall(
        PetscOptionsGetReal(NULL, NULL, "-ripen_wall_margin", &margin, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-ripen_penalty_factor",
                                  &penalty_factor, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-ripen_blob_width", &a, NULL));
    //! Neighbors per particle are limited to maxneigh = 2000 (Macros.hpp)
    L.dx = a / 1.45;
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-ripen_dx", &L.dx, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-ripen_cutoff_factor",
                                  &cutoff_factor, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-ripen_dt", &Delta_t, NULL));
    PetscCall(
        PetscOptionsGetInt(NULL, NULL, "-ripen_steps", &NumberSteps, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-ripen_energy_tol", &energy_tol,
                                  NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-ripen_energy_steps",
                                 &energy_steps, NULL));
    PetscCheck(energy_steps >= 1, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
               "-ripen_energy_steps must be at least 1");
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-ripen_jitter", &jitter, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-ripen_output_every",
                                 &output_every, NULL));
    PetscCheck(gap > 0.0 && margin > 0.0, PETSC_COMM_WORLD,
               PETSC_ERR_ARG_OUTOFRANGE, "Gap and margin must be positive");

    PetscInt mpi_grid[3] = {2, 2, 2}, mesh_div[3] = {40, 40, 40}, n3 = 3;
    PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-ripen_mpi_grid", mpi_grid,
                                      &n3, NULL));
    n3 = 3;
    PetscCall(PetscOptionsGetIntArray(NULL, NULL, "-ripen_mesh_div", mesh_div,
                                      &n3, NULL));
    PetscCheck(mpi_grid[0] * mpi_grid[1] * mpi_grid[2] == size_MPI,
               PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
               "-ripen_mpi_grid %" PetscInt_FMT ",%" PetscInt_FMT
               ",%" PetscInt_FMT " needs %" PetscInt_FMT " ranks (got %d)",
               mpi_grid[0], mpi_grid[1], mpi_grid[2],
               mpi_grid[0] * mpi_grid[1] * mpi_grid[2], size_MPI);
    PetscCheck(!cluster || (mpi_grid[0] >= 2 && mpi_grid[1] >= 2 &&
                            mpi_grid[2] >= 2),
               PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
               "The periodic cluster needs at least 2 ranks in each direction "
               "of -ripen_mpi_grid");
    size_MPI_X = mpi_grid[0];
    size_MPI_Y = mpi_grid[1];
    size_MPI_Z = mpi_grid[2];
    ndiv_mesh_X = mesh_div[0];
    ndiv_mesh_Y = mesh_div[1];
    ndiv_mesh_Z = mesh_div[2];

    const PetscReal beta_value = 1.0 / (a * a);
    const PetscReal buffer = cutoff_factor * a;

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Drops and container
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    //! The same sequence on every rank
    std::mt19937_64 rng((std::uint64_t)seed);
    std::vector<double> R;
    if (cluster && !radii_set) {
      PetscCheck(n_drops > 0 && n_drops <= MAX_DROPS &&
                     radius_min > 0.0 && radius_max >= radius_min,
                 PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
                 "Need 0 < n_drops <= %d and 0 < radius_min <= radius_max",
                 MAX_DROPS);
      std::uniform_real_distribution<double> U(radius_min, radius_max);
      for (PetscInt k = 0; k < n_drops; k++)
        R.push_back(U(rng));
    } else {
      R.assign(radii, radii + n_radii);
    }
    PetscCheck(R.size() >= 2, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
               "Ripening needs at least two drops");
    for (double r : R)
      PetscCheck(r > 0.0, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
                 "Radii must be positive");

    //! Smallest box accepted by CreateMesh: every subdomain must be wider
    //! than twice the neighbor radius (it loses up to one mesh cell).
    auto min_length = [&](int d) {
      return 1.001 * 2.0 * buffer /
             (1.0 / mpi_grid[d] - 1.0 / (PetscReal)mesh_div[d]);
    };

    if (cluster) {
      //! Cube side: the drops swollen by g/2 fill 25% of it by default; a
      //! multiple of dx, so the lattice is continuous across the faces
      if (box_length <= 0.0) {
        double v = 0.0;
        for (double r : R)
          v += 4.0 / 3.0 * M_PI * std::pow(r + 0.5 * gap, 3);
        box_length = std::cbrt(v / 0.25);
      }
      box_length = std::max({box_length, min_length(0), min_length(1),
                             min_length(2)});
      box_length = L.dx * std::ceil(box_length / L.dx - 1e-9);
      L.half_x = 0.5 * box_length;
      PetscCheck(ClusterLayout(R, gap, rng, L), PETSC_COMM_WORLD,
                 PETSC_ERR_ARG_OUTOFRANGE,
                 "The drops do not fit in the box of side %g: increase "
                 "-ripen_box_length or reduce the gap",
                 (double)box_length);
    } else {
      LineLayout(R, gap, margin, L);
      L.half_x = std::max(L.x_b + L.R_c + buffer, 0.5 * min_length(0));
      L.half_y = std::max(
          {L.R_c + buffer, 0.5 * min_length(1), 0.5 * min_length(2)});
    }
    const size_t K = L.R.size();

    //! Unit density inside the sharp drops
    const PetscReal m_p = L.dx * L.dx * L.dx;

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Initial particles and simulation
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    dump_file dump = RipeningInitialDump(L, beta_value, jitter, 5489u);
    const PetscInt n_particles = dump.n_particles;
    const double M = n_particles * m_p;
    //! Radius of one sphere of unit density with all the mass
    const double R_f = std::cbrt(3.0 * M / (4.0 * M_PI));
    const double R_min = *std::min_element(L.R.begin(), L.R.end());
    const double R_max = *std::max_element(L.R.begin(), L.R.end());
    //! Linearised Gibbs-Thomson vapour: rho_v = 4 epsilon sigma / R
    auto vapour_theory = [&](double r) {
      return 4.0 * epsilon * SurfaceTension() / r;
    };

    PetscCall(PetscPrintf(
        PETSC_COMM_WORLD,
        "\n------------------------------------------------------------\n"
        "  Cahn-Hilliard Ostwald ripening (%s layout, %d drops)\n"
        "------------------------------------------------------------\n"
        " epsilon = %g, radii in [%g, %g], gap = %g, %s = %g\n"
        " n = %" PetscInt_FMT ", m_p = %g, mass = %g\n"
        " a = %g (beta = %g), spacing = %g, neighbor radius = %g\n"
        " box = (%g, %g, %g), dt = %g, max steps = %" PetscInt_FMT "\n"
        " theory: l = 2 sqrt(2) epsilon = %g, final radius Rf = %g\n"
        "         vapour 4 eps sigma / R = %.4f (R = %g), %.4f (R = %g)\n",
        layout, (int)K, epsilon, R_min, R_max, gap,
        cluster ? "periodic box side" : "capsule radius",
        cluster ? 2.0 * L.half_x : L.R_c, n_particles, m_p, M, a,
        beta_value, L.dx, buffer, 2.0 * L.half_x, 2.0 * L.half_y,
        2.0 * L.half_y, Delta_t, NumberSteps, EquilibriumWidth(epsilon), R_f,
        vapour_theory(R_min), R_min, vapour_theory(R_max), R_max));
    for (size_t k = 0; k < K; k++)
      PetscCall(PetscPrintf(PETSC_COMM_WORLD,
                            "   drop %2d: R = %6.3f  centre = (%g, %g, %g)\n",
                            (int)k, L.R[k], L.c[k](0), L.c[k](1), L.c[k](2)));
    if (gap < 2.0 * EquilibriumWidth(epsilon) + 2.0 * a)
      PetscCall(PetscPrintf(PETSC_COMM_WORLD,
                            " WARNING: gap %g < 2 l + 2 a = %g, the drops may "
                            "coalesce instead of ripening\n",
                            gap, 2.0 * EquilibriumWidth(epsilon) + 2.0 * a));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "\n"));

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
    BC_Capsule capsule(L.x_a, L.x_b, L.R_c, penalty_factor / Delta_t);
    BC_None no_wall;
    boundaryCondition &barrier =
        cluster ? static_cast<boundaryCondition &>(no_wall) : capsule;

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Drops and output files
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    const PetscInt n_bins = 200;
    std::vector<DropState> drops(K);
    for (size_t k = 0; k < K; k++) {
      drops[k].c = L.c[k];
      drops[k].r = L.R[k];
      drops[k].fit.r0 = L.R[k];
      drops[k].fit.l = EquilibriumWidth(epsilon);
    }

    FILE *history = nullptr, *drops_csv = nullptr;
    if (rank_MPI == 0) {
      //! Geometry for ParaView
      snprintf(OutputFile, MAXC, "%s/%s-box.vtk", OutputFolder, name);
      PetscCall(WriteBoxVtk(OutputFile, L));
      if (!cluster) {
        snprintf(OutputFile, MAXC, "%s/%s-wall.vtk", OutputFolder, name);
        PetscCall(WriteCapsuleVtk(OutputFile, L));
      }

      snprintf(OutputFile, MAXC, "%s/%s-history.csv", OutputFolder, name);
      history = fopen(OutputFile, "w");
      PetscCheck(history, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN,
                 "Cannot open %s (does the outputs folder exist?)", OutputFile);
      fprintf(history, "step,time,n_drops,mean_radius,mean_radius3,"
                       "largest_radius,total_mass,change,max_speed,energy,"
                       "energy_gradient,energy_well,energy_wall,"
                       "energy_change\n");
      snprintf(OutputFile, MAXC, "%s/%s-drops.csv", OutputFolder, name);
      drops_csv = fopen(OutputFile, "w");
      PetscCheck(drops_csv, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN,
                 "Cannot open %s", OutputFile);
      fprintf(drops_csv,
              "step,time,drop,initial_radius,alive,x,y,z,mass,mass_radius,"
              "centre_density,r0,width,plateau,vapour,vapour_theory,"
              "fit_rms\n");
    }

    SwarmMoments moments;
    double time = 0.0, change = 0.0;
    size_t n_alive = K;
    bool converged = false;
    Energy energy;
    double energy_old = 0.0, energy_change = 0.0;
    PetscInt quiet_steps = 0; //! consecutive steps with |dE| < tol |E|
    PetscInt snapshot = 0;
    for (PetscInt step = 0; step <= NumberSteps && !converged; step++) {

      if (step > 0) {
        PetscCall(Mass_Trasport_Advection_Diffusion(
            Delta_t, simulation, system_equations, barrier, buffer));
        time += Delta_t;
        PetscCall(simulation.regenerate_topology(buffer));
      }

      //! 1) Radial grid of each live drop: up to half the gap to the nearest
      //! live drop and one blob width from the wall
      for (size_t k = 0; k < K; k++) {
        DropState &D = drops[k];
        if (!D.alive)
          continue;
        double r_max = cluster ? L.half_x - a : capsule.distance_to_wall(D.c) - a;
        for (size_t j = 0; j < K; j++)
          if (j != k && drops[j].alive)
            r_max = std::min(r_max,
                             D.r + 0.5 * (L.delta(D.c, drops[j].c).norm() -
                                          D.r - drops[j].r));
        r_max = std::max(r_max, std::max(D.r + a, 3.0 * a));
        D.r_radial.resize(n_bins + 1);
        for (PetscInt i = 0; i <= n_bins; i++)
          D.r_radial[i] = r_max * i / n_bins;
      }

      //! 2) Blobs of each drop, centres, densities and radial profiles
      PetscCall(DropFields(simulation, beta_value, L, drops, moments));

      //! 3) tanh fit of every live drop; dissolution when rho^h(c) < 1/2
      change = 0.0;
      for (size_t k = 0; k < K; k++) {
        DropState &D = drops[k];
        if (!D.alive)
          continue;
        const InterfaceFit fit = FitInterface(D.r_radial, D.rho_radial, D.fit);
        const bool sane = fit.r0 > 0.0 && fit.r0 < D.r_radial.back() &&
                          fit.l > 0.0 && std::isfinite(fit.r0);
        if (sane) {
          if (step > 0)
            change = std::max(change, std::abs(fit.r0 - D.r));
          D.fit = fit;
          D.r = fit.r0;
        }
        if (D.centre_density < 0.5) {
          D.alive = false;
          D.death_time = time;
          D.r = 0.0;
          PetscCall(PetscPrintf(PETSC_COMM_WORLD,
                                "  drop %d (R = %g) dissolved at t = %g\n", (int)k,
                                L.R[k], time));
        }
      }

      n_alive = 0;
      double mean_r = 0.0, mean_r3 = 0.0, largest = 0.0;
      for (const DropState &D : drops)
        if (D.alive) {
          n_alive++;
          mean_r += D.r;
          mean_r3 += D.r * D.r * D.r;
          largest = std::max(largest, D.r);
        }
      if (n_alive > 0) {
        mean_r /= n_alive;
        mean_r3 /= n_alive;
      }
      //! 4) Total energy: stop when it does not change in energy_steps
      //! consecutive steps
      PetscCall(TotalEnergy(simulation, L, epsilon, barrier, energy));
      if (step > 0) {
        energy_change = std::abs(energy.total() - energy_old) /
                        std::max(std::abs(energy.total()), 1e-300);
        quiet_steps = energy_change < energy_tol ? quiet_steps + 1 : 0;
      }
      energy_old = energy.total();
      converged = quiet_steps >= energy_steps;

      //! Screen: the radii of the first 8 drops
      char line[512];
      int len = 0;
      for (size_t k = 0; k < std::min<size_t>(K, 8); k++)
        len += snprintf(line + len, sizeof(line) - len, " %6.3f", drops[k].r);
      if (K > 8)
        snprintf(line + len, sizeof(line) - len, " ...");
      PetscCall(PetscPrintf(
          PETSC_COMM_WORLD,
          "step %5" PetscInt_FMT "  t = %9.4g  drops = %d  <r> = %.4f  "
          "r_max/Rf = %.4f  E = %.8e  dE/E = %.2e (%d/%d)  r:%s\n",
          step, time, (int)n_alive, mean_r, largest / R_f, energy.total(),
          energy_change, (int)quiet_steps, (int)energy_steps, line));

      if (history) {
        fprintf(history,
                "%" PetscInt_FMT ",%.10e,%zu,%.10e,%.10e,%.10e,%.10e,%.4e,"
                "%.4e,%.12e,%.12e,%.12e,%.12e,%.4e\n",
                step, time, n_alive, mean_r, mean_r3, largest, moments.mass,
                change, moments.max_speed, energy.total(), energy.gradient,
                energy.well, energy.wall, energy_change);
        fflush(history);
        for (size_t k = 0; k < K; k++) {
          const DropState &D = drops[k];
          fprintf(drops_csv,
                  "%" PetscInt_FMT ",%.10e,%zu,%.6e,%d,%.6e,%.6e,%.6e,%.10e,"
                  "%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.4e\n",
                  step, time, k, L.R[k], (int)D.alive, D.c(0), D.c(1), D.c(2),
                  D.alive ? D.mass : 0.0,
                  D.alive ? std::cbrt(3.0 * D.mass / (4.0 * M_PI)) : 0.0,
                  D.alive ? D.centre_density : 0.0, D.r,
                  D.alive ? D.fit.l : 0.0, D.alive ? D.fit.A : 0.0,
                  D.alive ? D.fit.B : 0.0,
                  D.alive && D.r > 0.0 ? vapour_theory(D.r) : 0.0,
                  D.alive ? D.fit.rms : 0.0);
        }
        fflush(drops_csv);
      }

      if (step % output_every == 0 || step == NumberSteps || converged) {
        snprintf(OutputFile, MAXC, "%s/%s-%" PetscInt_FMT ".vtp", OutputFolder,
                 name, snapshot++);
        PetscCall(DMSwarmBlobsViewVtk(simulation, OutputFile));
      }
    }
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "\n%s\n",
                          converged ? "Energy stationary: converged"
                                    : "Stopped before the energy became "
                                      "stationary (increase -ripen_steps)"));

    /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Summary
      - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
    if (history) {
      fclose(history);
      fclose(drops_csv);

      //! Largest live drop
      size_t big = 0;
      for (size_t k = 0; k < K; k++)
        if (drops[k].alive && (!drops[big].alive || drops[k].r > drops[big].r))
          big = k;
      const DropState &D = drops[big];

      snprintf(OutputFile, MAXC, "%s/%s-summary.csv", OutputFolder, name);
      FILE *fp = fopen(OutputFile, "w");
      PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "Cannot open %s",
                 OutputFile);
      fprintf(fp, "epsilon,layout,n_initial,n_final,gap,container,a,dx,n,mass,"
                  "final_radius,time,r0,width,width_theory,plateau,vapour,"
                  "vapour_theory,converged\n");
      fprintf(fp,
              "%g,%s,%zu,%zu,%g,%g,%g,%g,%" PetscInt_FMT
              ",%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%d\n",
              epsilon, layout, K, n_alive, gap,
              cluster ? 2.0 * L.half_x : L.R_c, a, L.dx, n_particles, M,
              R_f, time, D.r, D.fit.l, EquilibriumWidth(epsilon), D.fit.A,
              D.fit.B, D.r > 0.0 ? vapour_theory(D.r) : 0.0, (int)converged);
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
