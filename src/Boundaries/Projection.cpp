/**
 * @file Boundaries/Projection.cpp
 * @author your name (you@domain.com)
 * @brief 
 * @version 0.1
 * @date 2026-12-06
 * 
 * @copyright Copyright (c) 2026
 * 
 */

#include "Boundaries/Projection.hpp"

#include "Mesh/Coordinates.hpp"
#include "Simulation.hpp"
#include "Variables.hpp"
#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

static bool InLocalReferencePartition(const PetscReal norm[3],
                                      const PetscReal lmin_ref[3],
                                      const PetscReal lmax_ref[3]);
static PetscErrorCode InjectParticles(Simulation &simulation,
                                      const PracticleFactory &bc,
                                      PetscInt n_new, double time,
                                      std::mt19937_64 &rng);

static PetscErrorCode RemoveParticles(Simulation &simulation,
                                      const std::vector<PetscInt> &layer_local,
                                      PetscInt n_layer, PetscInt n_remove,
                                      std::mt19937_64 &rng);

/********************************************************************************/

PetscErrorCode
DMSwarmProjectionStep(Simulation &simulation,
                      const std::vector<PracticleFactory *> &bcs,
                      double time, double dt)
{
  PetscFunctionBeginUser;

  const unsigned int dim = NumberDimensions;
  DM dm = simulation.dm();

  for (std::size_t l = 0; l < bcs.size(); l++)
  {
    PracticleFactory &bc = *bcs[l];

    //! Rng shared by all ranks, distinct per call and per boundary
    std::seed_seq seq{(std::uint64_t)simulation.exchange_seed(),
                      (std::uint64_t)simulation.exchange_counter(),
                      (std::uint64_t)l};
    std::mt19937_64 rng(seq);

    //! 1: Local particles inside the layer (owned particles only: ghosts
    //! must have been destroyed before calling this function)
    PetscInt n_local;
    PetscCall(DMSwarmGetLocalSize(dm, &n_local));
    const PetscReal *mean_q;
    PetscCall(DMSwarmGetField(dm, "mean-q", NULL, NULL, (void **)&mean_q));
    std::vector<PetscInt> layer_local;
    for (PetscInt p = 0; p < n_local; p++)
    {
      Eigen::Map<const Eigen::Vector3d> x(&mean_q[p * dim]);
      if (bc.layer().contains(x))
        layer_local.push_back(p);
    }
    PetscCall(
        DMSwarmRestoreField(dm, "mean-q", NULL, NULL, (void **)&mean_q));

    //! 2: Global population of the layer
    PetscInt n_layer_local = (PetscInt)layer_local.size();
    PetscInt n_layer = 0;
    PetscCallMPI(MPIU_Allreduce(&n_layer_local, &n_layer, 1, MPIU_INT,
                                MPI_SUM, PETSC_COMM_WORLD));

    //! 3: Projection onto the constraint set
    PetscInt delta = bc.particle_change(n_layer, time, dt);
    delta = std::max(delta, -n_layer);

    bc.last_layer_count = n_layer;
    bc.last_injected = std::max<PetscInt>(delta, 0);
    bc.last_removed = std::max<PetscInt>(-delta, 0);

    if (delta > 0)
    {
      PetscCall(InjectParticles(simulation, bc, delta, time, rng));
    }
    else if (delta < 0)
    {
      PetscCall(RemoveParticles(simulation, layer_local, n_layer, -delta, rng));
    }
  }

  simulation.exchange_counter()++;

  //! Refresh the particle counts of the simulation
  PetscCall(DMSwarmGetLocalSize(dm, &simulation.n_sites_local()));
  PetscCall(DMSwarmGetSize(dm, &simulation.n_sites_global()));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/

/**
 * @brief Half-open membership of a normalized point in the local DMDA brick.
 *
 * Same convention as the particle initialization (Blobs.cpp): each point of
 * the global box is owned by exactly one rank.
 */
static bool InLocalReferencePartition(const PetscReal norm[3],
                                      const PetscReal lmin_ref[3],
                                      const PetscReal lmax_ref[3])
{
  for (unsigned int d = 0; d < NumberDimensions; d++)
  {
    if (norm[d] < lmin_ref[d])
      return false;
    const PetscReal upper_tol =
        (lmax_ref[d] >= 1.0 - PETSC_SQRT_MACHINE_EPSILON)
            ? PETSC_SQRT_MACHINE_EPSILON
            : 0.0;
    if (norm[d] >= lmax_ref[d] + upper_tol)
      return false;
  }
  return true;
}

/********************************************************************************/

/**
 * @brief Insert @p n_new particles uniformly in the layer of @p bc.
 *
 * Every rank draws the same @p n_new positions from @p rng and keeps those in
 * its own partition, so no communication of particle data is needed.
 */
static PetscErrorCode InjectParticles(Simulation &simulation,
                                      const PracticleFactory &bc,
                                      PetscInt n_new, double time,
                                      std::mt19937_64 &rng)
{
  PetscFunctionBeginUser;

  const unsigned int dim = NumberDimensions;
  DM dm = simulation.dm();

  //! Bounding boxes of the background mesh
  DM background_mesh;
  PetscReal gmin[3], gmax[3], lmin_ref[3], lmax_ref[3];
  PetscCall(DMSwarmGetCellDM(dm, &background_mesh));
  PetscCall(DMGetPhysicalBoundingBox(background_mesh, gmin, gmax, NULL));
  PetscCall(DMGetLocalBoundingBox(background_mesh, lmin_ref, lmax_ref));

  //! Draw all positions (identical on every rank) and keep the local ones
  std::vector<Eigen::Vector3d> x_new;
  std::vector<Eigen::Vector3d> norm_new;
  for (PetscInt k = 0; k < n_new; k++)
  {
    const Eigen::Vector3d x = bc.layer().sample(rng);
    PetscScalar nx, ny, nz;
    RealToNormalized(gmin, gmax, x(0), x(1), x(2), &nx, &ny, &nz);
    const PetscReal norm[3] = {PetscRealPart(nx), PetscRealPart(ny),
                               PetscRealPart(nz)};
    if (InLocalReferencePartition(norm, lmin_ref, lmax_ref))
    {
      x_new.push_back(x);
      norm_new.emplace_back(norm[0], norm[1], norm[2]);
    }
  }

  //! Every drawn position must be owned by exactly one rank
  PetscInt n_keep = (PetscInt)x_new.size();
  PetscInt n_keep_global = 0;
  PetscCallMPI(MPIU_Allreduce(&n_keep, &n_keep_global, 1, MPIU_INT, MPI_SUM,
                              PETSC_COMM_WORLD));
  PetscCheck(n_keep_global == n_new, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
             "Boundary '%s': %" PetscInt_FMT " of %" PetscInt_FMT
             " injected particles fall outside the background mesh. Enlarge "
             "the simulation box so that it contains every boundary layer.",
             bc.name().c_str(), n_new - n_keep_global, n_new);

  //! Permanent ids: contiguous block [next_id, next_id + n_new)
  PetscInt id_offset = 0;
  PetscCallMPI(MPI_Exscan(&n_keep, &id_offset, 1, MPIU_INT, MPI_SUM,
                          PETSC_COMM_WORLD));
  if (rank_MPI == 0)
    id_offset = 0;
  const PetscInt id_start = simulation.next_particle_id() + id_offset;
  simulation.next_particle_id() += n_new;

  if (n_keep == 0)
    PetscFunctionReturn(PETSC_SUCCESS);

  //! Append the new points to the local swarm
  PetscInt n_old;
  PetscCall(DMSwarmGetLocalSize(dm, &n_old));
  PetscCall(DMSwarmAddNPoints(dm, n_keep));

  PetscReal *mean_q, *mean_p, *rho, *beta, *mass, *birth, *coor;
  PetscInt *idx, *local_idx, *ghost, *box_idx, *mpi_rank, *swarm_rank,
      *bcc_q, *bcc_beta;
  PetscCall(DMSwarmGetField(dm, "mean-q", NULL, NULL, (void **)&mean_q));
  PetscCall(DMSwarmGetField(dm, "mean-p", NULL, NULL, (void **)&mean_p));
  PetscCall(DMSwarmGetField(dm, "rho", NULL, NULL, (void **)&rho));
  PetscCall(DMSwarmGetField(dm, "beta", NULL, NULL, (void **)&beta));
  PetscCall(DMSwarmGetField(dm, "mass", NULL, NULL, (void **)&mass));
  PetscCall(DMSwarmGetField(dm, "birth-time", NULL, NULL, (void **)&birth));
  PetscCall(DMSwarmGetField(dm, DMSwarmPICField_coor, NULL, NULL,
                            (void **)&coor));
  PetscCall(DMSwarmGetField(dm, "idx", NULL, NULL, (void **)&idx));
  PetscCall(DMSwarmGetField(dm, "local-idx", NULL, NULL, (void **)&local_idx));
  PetscCall(DMSwarmGetField(dm, "ghost", NULL, NULL, (void **)&ghost));
  PetscCall(DMSwarmGetField(dm, "box-idx", NULL, NULL, (void **)&box_idx));
  PetscCall(DMSwarmGetField(dm, "MPI-rank", NULL, NULL, (void **)&mpi_rank));
  PetscCall(DMSwarmGetField(dm, DMSwarmField_rank, NULL, NULL,
                            (void **)&swarm_rank));
  PetscCall(DMSwarmGetField(dm, "idx-bcc-mean-q", NULL, NULL,
                            (void **)&bcc_q));
  PetscCall(DMSwarmGetField(dm, "idx-bcc-beta", NULL, NULL,
                            (void **)&bcc_beta));

  const ParticleTemplate &tp = bc.particle();
  for (PetscInt k = 0; k < n_keep; k++)
  {
    const PetscInt p = n_old + k;
    for (unsigned int a = 0; a < dim; a++)
    {
      mean_q[p * dim + a] = x_new[k](a);
      mean_p[p * dim + a] = 0.0;
      coor[p * dim + a] = norm_new[k](a);
    }
    rho[p] = tp.rho;
    beta[p] = tp.beta;
    mass[p] = tp.mass;
    birth[p] = time;
    idx[p] = id_start + k;
    local_idx[p] = 0; //! renumbered after migration
    ghost[p] = 0;
    box_idx[p] = 0;
    mpi_rank[p] = rank_MPI;
    swarm_rank[p] = rank_MPI;
    bcc_q[p] = 0;
    bcc_beta[p] = 0;
  }

  PetscCall(DMSwarmRestoreField(dm, "mean-q", NULL, NULL, (void **)&mean_q));
  PetscCall(DMSwarmRestoreField(dm, "mean-p", NULL, NULL, (void **)&mean_p));
  PetscCall(DMSwarmRestoreField(dm, "rho", NULL, NULL, (void **)&rho));
  PetscCall(DMSwarmRestoreField(dm, "beta", NULL, NULL, (void **)&beta));
  PetscCall(DMSwarmRestoreField(dm, "mass", NULL, NULL, (void **)&mass));
  PetscCall(
      DMSwarmRestoreField(dm, "birth-time", NULL, NULL, (void **)&birth));
  PetscCall(DMSwarmRestoreField(dm, DMSwarmPICField_coor, NULL, NULL,
                                (void **)&coor));
  PetscCall(DMSwarmRestoreField(dm, "idx", NULL, NULL, (void **)&idx));
  PetscCall(
      DMSwarmRestoreField(dm, "local-idx", NULL, NULL, (void **)&local_idx));
  PetscCall(DMSwarmRestoreField(dm, "ghost", NULL, NULL, (void **)&ghost));
  PetscCall(DMSwarmRestoreField(dm, "box-idx", NULL, NULL, (void **)&box_idx));
  PetscCall(
      DMSwarmRestoreField(dm, "MPI-rank", NULL, NULL, (void **)&mpi_rank));
  PetscCall(DMSwarmRestoreField(dm, DMSwarmField_rank, NULL, NULL,
                                (void **)&swarm_rank));
  PetscCall(DMSwarmRestoreField(dm, "idx-bcc-mean-q", NULL, NULL,
                                (void **)&bcc_q));
  PetscCall(DMSwarmRestoreField(dm, "idx-bcc-beta", NULL, NULL,
                                (void **)&bcc_beta));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/

/**
 * @brief Remove @p n_remove particles chosen uniformly at random among the
 * @p n_layer_global particles of the layer.
 *
 * @param layer_local Local swarm indices of the particles in the layer
 * (ascending)
 */
static PetscErrorCode RemoveParticles(Simulation &simulation,
                                      const std::vector<PetscInt> &layer_local,
                                      PetscInt n_layer_global,
                                      PetscInt n_remove,
                                      std::mt19937_64 &rng)
{
  PetscFunctionBeginUser;

  //! Global position of this rank's block in the layer enumeration
  PetscInt n_local = (PetscInt)layer_local.size();
  PetscInt offset = 0;
  PetscCallMPI(MPI_Exscan(&n_local, &offset, 1, MPIU_INT, MPI_SUM,
                          PETSC_COMM_WORLD));
  if (rank_MPI == 0)
    offset = 0;

  //! Shared random selection (partial Fisher-Yates, same on every rank)
  std::vector<PetscInt> perm(n_layer_global);
  std::iota(perm.begin(), perm.end(), 0);
  for (PetscInt k = 0; k < n_remove; k++)
  {
    std::uniform_int_distribution<PetscInt> pick(k, n_layer_global - 1);
    std::swap(perm[k], perm[pick(rng)]);
  }

  //! Local victims
  std::vector<PetscInt> victims;
  for (PetscInt k = 0; k < n_remove; k++)
  {
    const PetscInt g = perm[k];
    if (g >= offset && g < offset + n_local)
      victims.push_back(layer_local[g - offset]);
  }

  //! Remove in descending order: DMSwarmRemovePointAtIndex moves the last
  //! point into the freed slot, which is never a pending victim.
  std::sort(victims.begin(), victims.end(), std::greater<PetscInt>());
  for (PetscInt p : victims)
  {
    PetscCall(DMSwarmRemovePointAtIndex(simulation.dm(), p));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/
