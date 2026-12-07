/**
 * @file Potentials/Cahn-Hilliard.hpp
 * @brief Blob particle JKO step for the Cahn-Hilliard equation.
 *
 * Fully discrete functional of the working notes, uniform blob width beta:
 *   F = 1/(2 dt) sum_p m_p ( |x_p,k+1 - x_p,k|^2
 *         + (d/2) |beta_{k+1}^{-1/2} - beta_k^{-1/2}|^2 )
 *     + (epsilon/2) sum_{p,q} m_p m_q K_beta(x_p - x_q)
 *     + (1/epsilon) sum_p m_p psi(s_p)
 * with s_p = sum_q m_q phi_beta(x_p - x_q) and psi(s) = W(s)/s,
 * W(s) = s^2 (s-1)^2 / 4.
 *
 * The TAO driver minimises F with respect to the positions. The width
 * proximal term is part of F; its position gradient vanishes. Beta itself
 * is not a TAO unknown.
 */

#ifndef CAHN_HILLIARD_POTENTIAL_HPP
#define CAHN_HILLIARD_POTENTIAL_HPP

#include "Macros.hpp"
#include <cmath>

/**
 * @brief Cahn-Hilliard blob energy as a GoverningEquations.
 * @param epsilon Interface scale. The Dirichlet energy carries epsilon/2
 * and the double well carries 1/epsilon.
 */
class CahnHilliardEquations : public GoverningEquations {
public:
  explicit CahnHilliardEquations(PetscScalar epsilon) : epsilon(epsilon) {}

  ~CahnHilliardEquations() override {}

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

  /** @brief Interface scale epsilon. */
  PetscScalar epsilon;

private:
  //! phi_beta(u) = (beta/pi)^{d/2} exp(-beta ||u||^2), integral 1.
  static double phi(const Eigen::Vector3d &u, double beta) {
    const double norm = std::pow(beta / M_PI, 0.5 * NumberDimensions);
    return norm * std::exp(-beta * u.squaredNorm());
  }

  //! grad phi_beta(u) = -2 beta u phi_beta(u).
  static Eigen::Vector3d grad_phi(const Eigen::Vector3d &u, double beta) {
    return (-2.0 * beta * phi(u, beta)) * u;
  }

  //! d phi_beta / d beta = (d/(2 beta) - ||u||^2) phi_beta(u).
  static double dphi_dbeta(const Eigen::Vector3d &u, double beta) {
    return (0.5 * NumberDimensions / beta - u.squaredNorm()) * phi(u, beta);
  }

  /**
   * Convolution phi_beta * phi_beta, a Gaussian of precision beta/2:
   * (beta/(2 pi))^{d/2} exp(-(beta/2) ||u||^2).
   */
  static double phi_convolution(const Eigen::Vector3d &u, double beta) {
    const double norm =
        std::pow(beta / (2.0 * M_PI), 0.5 * NumberDimensions);
    return norm * std::exp(-0.5 * beta * u.squaredNorm());
  }

  /**
   * Interface kernel
   * K_beta(u) = (beta/(2 pi))^{d/2} beta (d - beta ||u||^2)
   *             exp(-(beta/2) ||u||^2).
   * K_beta(0) = d beta (beta/(2 pi))^{d/2} is nonzero.
   */
  static double K(const Eigen::Vector3d &u, double beta) {
    const double r2 = u.squaredNorm();
    return phi_convolution(u, beta) * beta * (NumberDimensions - beta * r2);
  }

  /**
   * grad K_beta(u) = -(beta/(2 pi))^{d/2} beta^2 ((d+2) - beta ||u||^2)
   *                  exp(-(beta/2) ||u||^2) u.
   * Odd, so grad K_beta(0) = 0.
   */
  static Eigen::Vector3d grad_K(const Eigen::Vector3d &u, double beta) {
    const double r2 = u.squaredNorm();
    const double scale = -phi_convolution(u, beta) * beta * beta *
                         ((NumberDimensions + 2.0) - beta * r2);
    return scale * u;
  }

  /**
   * d K_beta / d beta = (1/2) (beta/(2 pi))^{d/2}
   *   (beta^2 ||u||^4 - 2(d+2) beta ||u||^2 + d(d+2))
   *   exp(-(beta/2) ||u||^2).
   */
  static double dK_dbeta(const Eigen::Vector3d &u, double beta) {
    const double r2 = u.squaredNorm();
    const double poly =
        beta * beta * r2 * r2 - 2.0 * (NumberDimensions + 2.0) * beta * r2 +
        static_cast<double>(NumberDimensions) * (NumberDimensions + 2.0);
    return 0.5 * std::pow(beta / (2.0 * M_PI), 0.5 * NumberDimensions) *
           poly * std::exp(-0.5 * beta * u.squaredNorm());
  }

  //! psi(s) = W(s)/s = s (s-1)^2 / 4, with psi(0) = 0.
  static double psi(double s) { return 0.25 * s * (s - 1.0) * (s - 1.0); }

  //! psi'(s) = (3 s^2 - 4 s + 1)/4 = (s-1)(3s-1)/4.
  static double psi_prime(double s) {
    return 0.25 * (3.0 * s * s - 4.0 * s + 1.0);
  }
};

#endif /* CAHN_HILLIARD_POTENTIAL_HPP */
