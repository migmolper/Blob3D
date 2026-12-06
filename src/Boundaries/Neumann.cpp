/**
 * @file Boundaries/particle-exchange.cpp
 * @author Miguel Molinos ([migmolper](https://github.com/migmolper))
 * @brief Particle injection / removal for Dirichlet and Neumann boundaries.
 * @version 0.1
 * @date 2026-12-04
 *
 * @copyright Copyright (c) 2026
 */

#include "Boundaries/particle-exchange.hpp"

#include "Mesh/Coordinates.hpp"
#include "Simulation.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
#ifdef USE_MPI
#include <mpi.h>
#endif

extern PetscMPIInt rank_MPI;

/********************************************************************************/

/* Exchange rules */



PetscInt NeumannParticleBC::particle_change(PetscInt n_layer, double time,
                                            double dt) {
  (void)time;

  //! Eq. (35): Delta m_l = int_{t_k}^{t_k+1} int_{A_l} f dA dt
  pending_ += flux_ * layer_.base_area() * dt / particle_.mass;

  //! Integer part (rounded toward zero) is exchanged now
  PetscInt n = (PetscInt)std::trunc(pending_);

  //! An outlet cannot remove more particles than the layer holds. The deficit
  //! is dropped (not carried over) to avoid bursts once the layer refills.
  if (n < -n_layer) {
    n = -n_layer;
    pending_ -= std::trunc(pending_);
  } else {
    pending_ -= (double)n;
  }

  return n;
}

/********************************************************************************/

/* Parallel exchange driver */

/********************************************************************************/

