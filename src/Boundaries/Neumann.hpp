

/**
 * @file Boundaries/Neumann.hpp
 * @brief Neumann condition enforced by particle injection / removal.
 */

#ifndef NEUMANN_PARTICLE_BC_HPP
#define NEUMANN_PARTICLE_BC_HPP

#include "Macros.hpp"
#include <string>

/**
 * @brief Neumann condition: prescribed mass flux through A_l.
 *
 * @p flux is the mass per unit area and unit time *entering* the domain
 * (positive: inlet, particles are injected; negative: outlet, particles are
 * removed). The exchanged number per step follows Eq. (35)/(50). Unlike the
 * plain floor in the paper, the fractional remainder is carried over to the
 * next step, so the exchanged mass matches f |A_l| t exactly in the long run
 * even when f |A_l| dt < m_p.
 */
class NeumannParticleBC : public PracticleFactory {
public:
  /**
   * @param layer Layer B_l attached to A_l (inside the domain)
   * @param particle Properties of injected particles
   * @param flux Inward mass flux per unit area (> 0 inlet, < 0 outlet)
   * @param name Label for logs
   */
  NeumannParticleBC(const ParticleRegion &layer, ParticleTemplate particle,
                    double flux, std::string name = "Neumann")
      : PracticleFactory(layer, particle, std::move(name)), flux_(flux) {}

  PetscInt particle_change(PetscInt n_layer, double time, double dt) override;

  void set_flux(double flux) { flux_ = flux; }
  double flux() const { return flux_; }

  /** @brief Particles owed to / by the environment that could not be
   * exchanged yet (fraction of a particle, or a removal deficit) */
  double pending() const { return pending_; }

private:
  double flux_;
  double pending_{0.0};
};

#endif /* NEUMANN_PARTICLE_BC_HPP */