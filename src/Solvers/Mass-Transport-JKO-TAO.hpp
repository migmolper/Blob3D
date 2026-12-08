/**
 * @file Kinetics/Mass-Transport-JKO-TAO.hpp
 */

#ifndef MASS_TRANSPORT_JKO_TAO_HPP
#define MASS_TRANSPORT_JKO_TAO_HPP

#include "Simulation.hpp"

/**
 * Advect with simulation.advection_velocity() (zero unless the caller sets it),
 * then take the JKO diffusion step.
 */
PetscErrorCode
Mass_Trasport_Advection_Diffusion(PetscReal dt, Simulation &simulation,
                                  GoverningEquations &system_equations,
                                  boundaryCondition &boundary_conditions,
                                  PetscReal buffer_width);

#endif /* MASS_TRANSPORT_JKO_TAO_HPP */
