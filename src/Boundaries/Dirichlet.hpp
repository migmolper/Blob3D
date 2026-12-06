/**
 * @file Boundaries/Dirichlet.hpp
 * @brief Dirichlet condition enforced by particle injection / removal.
 */

#ifndef DIRICHLET_PARTICLE_BC_HPP
#define DIRICHLET_PARTICLE_BC_HPP

#include "Macros.hpp"
#include <string>

/**
 * @brief Dirichlet condition rho = g on A_l (thermodynamic equilibrium with
 * an external chemical potential, g = mu^{-1}(mu_ext)).
 *
 * The target population of the internal layer B_l^int is
 * n_D = floor(g |B_l^int| / m_p), Eq. (34) and Algorithm 1 (lines 7-13).
 * Pair it with a barrier placed a distance b *outside* A_l so that the external
 * half B_l^ext acts as a particle buffer (Sec. 4.2).
 */
class DirichletParticleBC : public PracticleFactory {
public:
  /**
   * @param layer Internal layer B_l^int
   * @param particle Properties of injected particles
   * @param rho_bar Prescribed boundary density g
   * @param name Label for logs
   */
  DirichletParticleBC(const ParticleRegion &layer, ParticleTemplate particle,
                      double rho_bar, std::string name = "Dirichlet")
      : PracticleFactory(layer, particle, std::move(name)),
        rho_bar_(rho_bar) {}

  PetscInt particle_change(PetscInt n_layer, double time, double dt) override;

  /** @brief Target number of particles in the layer */
  PetscInt target_particles() const;

  void set_density(double rho_bar) { rho_bar_ = rho_bar; }
  double density() const { return rho_bar_; }

private:
  double rho_bar_;
};

#endif /* DIRICHLET_PARTICLE_BC_HPP */