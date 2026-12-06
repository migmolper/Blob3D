/**
 * @file Boundaries/particle-exchange.hpp
 * @author Miguel Molinos ([migmolper](https://github.com/migmolper))
 * @brief Dirichlet / Neumann boundary conditions enforced by particle
 * injection and removal in a boundary layer.
 * @version 0.1
 * @date 2026-12-04
 *
 * Implements the projection (corrector) step of
 *
 *   A. Pandolfi, I. Romero, M. Ortiz. An optimal-transport finite-particle
 *   method for driven mass diffusion. CMAME 442 (2025) 118013, Sec. 4.2.
 *
 * After the unconstrained diffusion step, each boundary patch A_l owns a
 * layer B_l (a region of thickness b adjacent to A_l). Particles are inserted
 * at random positions of B_l, or random particles of B_l are deleted, so that
 *
 *  - Dirichlet (rho = g on A_l):   n(B_l^int) = floor(g |B_l^int| / m_p)   (34)
 *  - Neumann   (k grad(rho).nu = f): Delta n  = f |A_l| Delta_t / m_p      (35)
 *
 * The exchange is MPI-parallel: the global layer population is reduced over
 * all ranks, every rank draws the same random numbers (shared seed), and each
 * new particle is created directly on the rank that owns its position.
 *
 * @copyright Copyright (c) 2026
 */

#ifndef PROJECTION_HPP
#define PROJECTION_HPP

#include "Macros.hpp"
#include <Eigen/Dense>
#include <random>
#include <string>
#include <vector>

/*******************************************************/

/**
 * @brief Properties assigned to newly injected particles
 */
struct ParticleTemplate {
  //! @param mass: particle mass m_p
  double mass{0.0};
  //! @param beta: width parameter of the Gaussian blob
  double beta{0.0};
  //! @param rho: initial value of the density field (recomputed by the solver)
  double rho{0.0};
};

/*******************************************************/

class Simulation;

/**
 * @brief Projection step: inject/remove particles in every boundary layer.
 *
 * Must be called when no ghost particles exist (between destroy_topology()
 * and the rebuild of the topology). Boundaries are processed sequentially.
 * Normally invoked through Simulation::regenerate_topology(buffer, bcs, t, dt).
 *
 * @param simulation Particle system
 * @param bcs Particle-exchange boundary conditions
 * @param time Current time (stored as birth time of new particles)
 * @param dt Time step
 * @return PetscErrorCode
 */
PetscErrorCode
DMSwarmProjectionStep(Simulation &simulation,
                                 const std::vector<PracticleFactory *> &bcs,
                                 double time, double dt);

#endif /* PROJECTION_HPP */