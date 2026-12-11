/**
 * @file Potentials/Fokker-Planck.hpp
 * @author Miguel Molinos (@migmolper)
 * @brief Fokker-Planck realization of GoverningEquations.
 * @version 0.1
 * @date 2023-05-19
 *
 * @copyright Copyright (c) 2023
 *
 */

#ifndef FOKKER_PLANCK_POTENTIAL_HPP
#define FOKKER_PLANCK_POTENTIAL_HPP

#include "Macros.hpp"

/**
 * @brief Fokker-Plank equations expressed following the JKO formalism (entropy
 * + Wasserstein transport).
 *
 * Concrete GoverningEquations used by the blob mass-transport solver. Derive
 * further classes from GoverningEquations (or from this one) to swap potentials
 * or transport models without changing the TAO driver.
 */
class FokkerPlanckEquations : public GoverningEquations {
public:
  FokkerPlanckEquations(PetscScalar kappa, PetscScalar rho_ref)
      : kappa(kappa), rho_ref(rho_ref) {}

  ~FokkerPlanckEquations() override {}

  PetscErrorCode
  evaluate_meassure_JKO(Vec rho, const Vec q_k1, const Vec beta_k1,
                        const Vec mass,
                        const ParticleTopology *particle_topology) override;

  PetscErrorCode
  evaluate_JKO(PetscScalar *JKO_system, PetscScalar Delta_t, const Vec rho,
               const Vec q_k1, const Vec q_k, const Vec beta_k1,
               const Vec beta_k, const Vec mass,
               const ParticleTopology *particle_topology,
               const boundaryCondition &boundary_conditions) override;

  PetscErrorCode
  evaluate_D_JKO_Dq(Vec D_JKO_Dq, PetscScalar Delta_t, const Vec rho_k1,
                    const Vec x_k1, const Vec x_k, const Vec beta_k1,
                    const Vec mass, const ParticleTopology *particle_topology,
                    const boundaryCondition &boundary_conditions) override;

public:
  /** @brief Diffusion coefficient */
  PetscScalar kappa;
  /** @brief Reference density of the system */
  PetscScalar rho_ref;
};

#endif /* FOKKER_PLANCK_POTENTIAL_HPP */
