/**
 * @file Potentials/Cahn-Hilliard.hpp
 * @author Miguel Molinos (@migmolper)
 * @brief Two-species nonlocal Cahn-Hilliard blob method (cell sorting).
 * @version 0.1
 * @date 2026-12-03
 *
 * @copyright Copyright (c) 2026
 *
 */

#ifndef CAHN_HILLIARD_POTENTIAL_HPP
#define CAHN_HILLIARD_POTENTIAL_HPP

#include "Macros.hpp"
#include <Eigen/Dense>
#include <vector>

/**
 * @brief Parameters of the two-species (cell sorting) model, notes Sec. 6.
 *
 * Species A (density rho) and B (density eta) follow
 *   d_t rho = div(rho grad(kappa B[rho] + alpha B[eta] - gamma rho - beta_c eta))
 *   d_t eta = div(eta grad(alpha B[rho] + B[eta] - beta_c rho - eta))
 * with B[u] = (u - omega_sigma * u)/sigma^2. The species of each particle is
 * read from the DMSwarm field "type" (dump column "type").
 */
struct CellSortingParameters {
  /** @brief Interfacial stiffness of A (A_AA); requires kappa > alpha^2 */
  PetscScalar kappa{1.0};
  /** @brief Cross interfacial stiffness (A_AB) */
  PetscScalar alpha{0.0};
  /** @brief Self-adhesion of A (Gamma_AA); the one of B is 1 */
  PetscScalar gamma{1.0};
  /** @brief Cross-adhesion (Gamma_AB); beta_c < 0 is cross-repulsion */
  PetscScalar beta_c{0.0};
  /** @brief Nonlocal interaction length */
  PetscScalar sigma{1.0};
  /** @brief Total-population pressure: Gamma -> Gamma - nu 1 1^T (Sec. 6.4) */
  PetscScalar nu{0.0};
  /** @brief Optional double well (1/eps_i) W for species A (0 = off) */
  PetscScalar varepsilon_A{0.0};
  /** @brief Optional double well (1/eps_i) W for species B (0 = off) */
  PetscScalar varepsilon_B{0.0};
  /** @brief Value of the dump "type" column for species A */
  PetscInt type_A{1};
  /** @brief Value of the dump "type" column for species B */
  PetscInt type_B{2};
};

/**
 * @brief Two-species blob method for the nonlocal cell-sorting system of
 * Carrillo-Elbar-Skrzeczkowski (revised working notes, Sec. 6).
 *
 * With A = [[kappa, alpha], [alpha, 1]] (stiffness),
 * Gamma = [[gamma, beta_c], [beta_c, 1]] - nu 1 1^T (adhesion) and
 * Q = A/sigma^2 - Gamma, the particle energy is (notes eq. 14)
 \f[
   E^N = \frac12 \sum_{a,b} m_a m_b
         \Big[ Q_{ij}\, \varphi_\delta(z_a - z_b)
               - \frac{A_{ij}}{\sigma^2}\, \omega_\sigma(z_a - z_b) \Big]
         + \sum_{i \in \{A,B\}} \frac{e_i}{\varepsilon_i}
           \sum_{a \in i} m_a \psi(s^i_a),
 \f]
 * i = sp(a), j = sp(b), s^i_a = sum_{b in i} m_b phi_delta(z_a - z_b), and
 * e_i = 1 if species i carries the optional double well. The JKO step uses
 * the product (fixed-label) Wasserstein proximal term (notes eq. 15).
 *
 * The density vector "rho" stores s^{sp(a)}_a, the mollified density of the
 * particle's own species, at each particle.
 */
class CahnHilliardEquations : public GoverningEquations {
public:
  explicit CahnHilliardEquations(const CellSortingParameters &params);

  ~CahnHilliardEquations() override {}

  PetscErrorCode begin_JKO(Simulation &simulation) override;

  PetscErrorCode end_JKO(Simulation &simulation) override;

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

  /**
   * @brief Bind the per-particle "type" array directly (local ghosted
   * ordering). begin_JKO does this from the DMSwarm; this entry point is for
   * tests and drivers that do not use a DMSwarm. The array must outlive the
   * evaluations; pass nullptr to unbind.
   *
   * @param type_ptr Particle types (owned + ghosts), length n_sites_ghosted
   * @param n_sites_ghosted Length of type_ptr
   */
  PetscErrorCode set_species(const PetscInt *type_ptr,
                             PetscInt n_sites_ghosted);

  /** @brief Stiffness matrix A */
  const Eigen::Matrix2d &stiffness() const { return A_; }
  /** @brief Adhesion matrix Gamma (including nu) */
  const Eigen::Matrix2d &adhesion() const { return Gamma_; }
  /** @brief Q_sigma = A/sigma^2 - Gamma */
  const Eigen::Matrix2d &Q() const { return Q_; }

public:
  CellSortingParameters params;

private:
  /** @brief Species index (0 = A, 1 = B) of each local (ghosted) particle */
  inline int species(PetscInt site) const { return species_[site]; }

  /** @brief Double-well prefactor e_i/eps_i of species i (0 if off) */
  PetscScalar dw_coeff_[2];

  Eigen::Matrix2d A_;
  Eigen::Matrix2d Gamma_;
  Eigen::Matrix2d Q_;

  /** @brief Species index per local (ghosted) particle */
  std::vector<int> species_;

  /** @brief Field pointer held between begin_JKO and end_JKO */
  PetscInt *type_field_ptr_{nullptr};

  bool parameters_checked_{false};
};

#endif /* CAHN_HILLIARD_POTENTIAL_HPP */
