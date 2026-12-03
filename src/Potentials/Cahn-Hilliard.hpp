/**
 * @file Potentials/Cahn-Hilliard.hpp
 * @author Miguel Molinos (@migmolper)
 * @brief Cahn-Hilliard realization of GoverningEquations.
 * @version 0.1
 * @date 2023-05-19
 *
 * @copyright Copyright (c) 2023
 *
 */

#ifndef CAHN_HILLIARD_POTENTIAL_HPP
#define CAHN_HILLIARD_POTENTIAL_HPP

#include "Macros.hpp"

/**
 * @brief Cahn-Hillird equations expressed following the JKO formalism (entropy
 * + Wasserstein transport).
 *
 * Concrete GoverningEquations used by the blob mass-transport solver. Derive
 * further classes from GoverningEquations (or from this one) to swap potentials
 * or transport models without changing the TAO driver.
 */
class CahnHilliardEquations : public GoverningEquations {
public:
  CahnHilliardEquations(PetscScalar varepsilon, PetscScalar Kappa)
      : varepsilon(varepsilon), Kappa(Kappa) {}

  ~CahnHilliardEquations() override {}

  PetscErrorCode
  evaluate_meassure_JKO(Vec rho, const Vec q_k1, const Vec beta_k1,
                        const Vec mass,
                        const ParticleTopology *particle_topology) override;

  PetscErrorCode
  evaluate_JKO(PetscScalar *JKO_system, PetscScalar Delta_t, const Vec rho,
               const Vec q_k1, const Vec q_k, const Vec beta_k1,
               const Vec beta_k, const Vec mass,
               const ParticleTopology *particle_topology) override;

  PetscErrorCode
  evaluate_D_JKO_Dq(Vec D_JKO_Dq, PetscScalar Delta_t, const Vec rho_k1,
                    const Vec x_k1, const Vec x_k, const Vec beta_k1,
                    const Vec mass,
                    const ParticleTopology *particle_topology) override;

public:
  /** @brief Regularization parameter */
  PetscScalar varepsilon;
  /** @brief Double-well parameter */
  PetscScalar Kappa;
};

#endif /* CAHN_HILLIARD_POTENTIAL_HPP */