#include "Boundaries/Dirichlet.hpp"

#include <cmath>

/********************************************************************************/

PetscInt DirichletParticleBC::target_particles() const {
  //! Eq. (34): m_l = b * int_{A_l} g dA = g |B_l^int|
  return (PetscInt)std::floor(rho_bar_ * layer_.volume() / particle_.mass);
}

PetscInt DirichletParticleBC::particle_change(PetscInt n_layer, double time,
                                              double dt) {
  (void)time;
  (void)dt;
  return target_particles() - n_layer;
}

/********************************************************************************/