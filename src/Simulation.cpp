/**
 * @file Simulation.cpp
 * @author Miguel Molinos ([migmolper](https://github.com/migmolper))
 * @brief RAII helpers for Blob3D Simulation.
 * @version 0.1
 * @date 2026-07-16
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "Simulation.hpp"

#include "Blobs/Ghosts.hpp"
#include "Boundaries/particle-exchange.hpp"
#include "Blobs/Neighbors.hpp"
#include "Mesh/Boundary-Conditions.hpp"
#include "Mesh/Coordinates.hpp"

extern PetscMPIInt rank_MPI;

/********************************************************************************/

/* ParticleSwarm */

/********************************************************************************/

ParticleSwarm::~ParticleSwarm() { release(); }

ParticleSwarm::ParticleSwarm(ParticleSwarm &&other) noexcept
    : dm_(other.dm_), dump2petsc_(other.dump2petsc_),
      n_global_(other.n_global_), n_local_(other.n_local_),
      n_ghost_(other.n_ghost_)
{
  other.dm_ = nullptr;
  other.dump2petsc_ = nullptr;
  other.n_global_ = 0;
  other.n_local_ = 0;
  other.n_ghost_ = 0;
}

ParticleSwarm &ParticleSwarm::operator=(ParticleSwarm &&other) noexcept
{
  if (this != &other)
  {
    release();
    dm_ = other.dm_;
    dump2petsc_ = other.dump2petsc_;
    n_global_ = other.n_global_;
    n_local_ = other.n_local_;
    n_ghost_ = other.n_ghost_;
    other.dm_ = nullptr;
    other.dump2petsc_ = nullptr;
    other.n_global_ = 0;
    other.n_local_ = 0;
    other.n_ghost_ = 0;
  }
  return *this;
}

void ParticleSwarm::release() noexcept
{
  PetscBool petsc_alive = PETSC_FALSE;
  PetscInitialized(&petsc_alive);
  if (!petsc_alive)
  {
    /* PetscFinalize / MPI_Finalize already ran: drop handles without MPI. */
    dm_ = nullptr;
    dump2petsc_ = nullptr;
    n_global_ = 0;
    n_local_ = 0;
    n_ghost_ = 0;
    return;
  }

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Destroy the background mesh attached to the swarm
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  if (dm_)
  {
    DM fe_mesh = nullptr;
    if (DMSwarmGetCellDM(dm_, &fe_mesh) == PETSC_SUCCESS && fe_mesh)
    {
      DMDestroy(&fe_mesh);
    }
    DMDestroy(&dm_);
    dm_ = nullptr;
  }

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Destroy dump ? PETSc mapping
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  if (dump2petsc_)
  {
    AODestroy(&dump2petsc_);
    dump2petsc_ = nullptr;
  }

  n_global_ = 0;
  n_local_ = 0;
  n_ghost_ = 0;
}

void ParticleSwarm::adopt(DM dm, AO dump2petsc, PetscInt n_global,
                          PetscInt n_local)
{
  release();
  dm_ = dm;
  dump2petsc_ = dump2petsc;
  n_global_ = n_global;
  n_local_ = n_local;
  n_ghost_ = 0;
}

/********************************************************************************/

/* NeighborTopology */

/********************************************************************************/

NeighborTopology::~NeighborTopology()
{
  PetscBool petsc_alive = PETSC_FALSE;
  PetscInitialized(&petsc_alive);
  if (!petsc_alive)
  {
    neighs_ = nullptr;
    n_ = 0;
    return;
  }
  if (neighs_)
  {
    for (PetscInt i = 0; i < n_; ++i)
    {
      if (neighs_[i])
      {
        ISDestroy(&neighs_[i]);
      }
    }
    PetscFree(neighs_);
    neighs_ = nullptr;
    n_ = 0;
  }
}

NeighborTopology::NeighborTopology(NeighborTopology &&other) noexcept
    : neighs_(other.neighs_), n_(other.n_)
{
  other.neighs_ = nullptr;
  other.n_ = 0;
}

NeighborTopology &
NeighborTopology::operator=(NeighborTopology &&other) noexcept
{
  if (this != &other)
  {
    clear();
    neighs_ = other.neighs_;
    n_ = other.n_;
    other.neighs_ = nullptr;
    other.n_ = 0;
  }
  return *this;
}

void NeighborTopology::adopt(IS *neighs, PetscInt n)
{
  clear();
  neighs_ = neighs;
  n_ = n;
}

PetscErrorCode NeighborTopology::clear()
{
  PetscFunctionBeginUser;

  if (!neighs_)
  {
    n_ = 0;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   Destroy mechanical neighs
   - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  for (PetscInt i = 0; i < n_; ++i)
  {
    PetscCall(ISDestroy(&neighs_[i]));
  }
  PetscCall(PetscFree(neighs_));
  neighs_ = nullptr;
  n_ = 0;

  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/

/* Simulation */

/********************************************************************************/

Simulation::~Simulation()
{
  PetscBool petsc_alive = PETSC_FALSE;
  PetscInitialized(&petsc_alive);
  if (!petsc_alive)
  {
    return;
  }
  //! Destroy topology while the DM is still alive, then release particles
  if (dm())
  {
    (void)destroy_topology();
  }
}

/********************************************************************************/

PetscErrorCode Simulation::generate_topology(double buffer_width)
{

  PetscFunctionBeginUser;

  //! 1: Rebin particles to the owning MPI rank
  PetscCall(DMSwarmSetMigrateType(dm(), DMSWARM_MIGRATE_DMCELLNSCATTER));
  PetscCall(DMSwarmMigrate(dm(), PETSC_TRUE));
  PetscCall(DMSwarmGetLocalSize(dm(), &n_sites_local()));

  //! 2: Keep custom MPI-rank in sync (DestroyGhostBlobs relies on it)
  {
    PetscInt *rank_ptr;
    PetscCall(DMSwarmGetField(dm(), "MPI-rank", NULL, NULL, (void **)&rank_ptr));
    for (PetscInt site_u = 0; site_u < n_sites_local(); site_u++)
    {
      rank_ptr[site_u] = rank_MPI;
    }
    PetscCall(
        DMSwarmRestoreField(dm(), "MPI-rank", NULL, NULL, (void **)&rank_ptr));
  }

  //! 3: Contiguous local-idx for VecCreateGhostWithArray (before ghosts)
  PetscCall(renumber_local_indices());

  //! 4: Create ghost blobs
  PetscCall(DMSwarmSetMigrateType(dm(), DMSWARM_MIGRATE_BASIC));
  PetscCall(DMSwarmCreateGhostBlobs(*this, buffer_width));

  //! 5: Compute list of mechanical neighs
  PetscCall(DMSwarmCreateNeighborsBlobs(*this));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/

PetscErrorCode Simulation::regenerate_topology(double buffer_width)
{
  PetscFunctionBeginUser;
  PetscCall(regenerate_topology_impl(buffer_width, nullptr, 0.0, 0.0));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/

PetscErrorCode
Simulation::regenerate_topology(double buffer_width,
                                const std::vector<PracticleFactory *> &bcs,
                                double time, double dt)
{
  PetscFunctionBeginUser;
  PetscCall(regenerate_topology_impl(buffer_width, &bcs, time, dt));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/

PetscErrorCode Simulation::regenerate_topology_impl(
    double buffer_width, const std::vector<PracticleFactory *> *bcs,
    double time, double dt)
{

  PetscFunctionBeginUser;

  PetscInt n_sites_global = 0;

  //! 1: Destroy topology
  PetscCall(DMSwarmDestroyNeighborsBlobs(*this));

  //! 2: Destroy ghost particles
  PetscCall(DMSwarmDestroyGhostBlobs(*this));

  //! 3: Enforce periodic conditions over physical particles
  PetscCall(DMSwarmEnforceBlobsPeriodic(*this, buffer_width));

  //! 4: Projection step: inject / remove particles in the boundary layers
  //! (Dirichlet and Neumann conditions). Only owned particles exist here.
  if (bcs && !bcs->empty())
  {
    PetscCall(DMSwarmGetLocalSize(dm(), &n_sites_local()));
    PetscCall(DMSwarmProjectionStep(*this, *bcs, time, dt));
  }

  //! 5: Rebin particles
  PetscCall(DMSwarmSyncCoorFromMeanQ(*this));
  PetscCall(DMSwarmSetMigrateType(dm(), DMSWARM_MIGRATE_DMCELLNSCATTER));
  PetscCall(DMSwarmMigrate(dm(), PETSC_TRUE));

  //! 6: Update number of particles and check consistency (particles may only
  //! enter / leave the system through the exchange step)
  PetscCall(DMSwarmGetSize(dm(), &n_sites_global));
  PetscCall(DMSwarmGetLocalSize(dm(), &n_sites_local()));
  if (n_sites_global != this->n_sites_global())
  {
    SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_RETURN,
            "Number of particles is not consistent: %" PetscInt_FMT
            " (new), %" PetscInt_FMT " (old). Particles probably left the "
            "background mesh.",
            n_sites_global, this->n_sites_global());
  }

  //! 7: Update "MPI-rank"
  PetscInt *rank_ptr;
  PetscCall(DMSwarmGetField(dm(), "MPI-rank", NULL, NULL, (void **)&rank_ptr));
  for (PetscInt site_u = 0; site_u < n_sites_local(); site_u++)
  {
    rank_ptr[site_u] = rank_MPI;
  }
  PetscCall(
      DMSwarmRestoreField(dm(), "MPI-rank", NULL, NULL, (void **)&rank_ptr));

  //! 8: Refresh local-idx for the new partition (idx stays permanent)
  PetscCall(renumber_local_indices());

  //! 9: create new ghost particles and impose periodicity over them
  PetscCall(DMSwarmSetMigrateType(dm(), DMSWARM_MIGRATE_BASIC));
  PetscCall(DMSwarmCreateGhostBlobs(*this, buffer_width));

  //! 10: Update topology
  PetscCall(DMSwarmCreateNeighborsBlobs(*this));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/

PetscErrorCode Simulation::renumber_local_indices()
{

  PetscFunctionBeginUser;

  PetscInt n_local = n_sites_local();
  PetscInt rstart = 0;
  PetscCallMPI(MPI_Exscan(&n_local, &rstart, 1, MPIU_INT, MPI_SUM,
                          PETSC_COMM_WORLD));
  if (rank_MPI == 0)
  {
    rstart = 0;
  }

  PetscInt *local_idx_ptr = nullptr;
  PetscCall(DMSwarmGetField(dm(), "local-idx", NULL, NULL,
                            (void **)&local_idx_ptr));
  for (PetscInt site_u = 0; site_u < n_local; site_u++)
  {
    local_idx_ptr[site_u] = rstart + site_u;
  }
  PetscCall(DMSwarmRestoreField(dm(), "local-idx", NULL, NULL,
                                (void **)&local_idx_ptr));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/

PetscErrorCode Simulation::destroy_topology()
{

  PetscFunctionBeginUser;

  //! 1: Destroy list of neighs
  PetscCall(DMSwarmDestroyNeighborsBlobs(*this));

  //! 2: Destroy ghost particles
  PetscCall(DMSwarmDestroyGhostBlobs(*this));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/********************************************************************************/
