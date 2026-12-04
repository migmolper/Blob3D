/**
 * @file Potentials/Blob-Kernels.hpp
 * @author Miguel Molinos ([migmolper](https://github.com/migmolper))
 * @brief Gaussian kernels shared by the (nonlocal) Cahn-Hilliard blob methods.
 * @version 0.2
 * @date 2026-12-03
 *
 * Notation follows the revised working notes "A Nonlocal Blob Particle Method
 * for the Degenerate Cahn-Hilliard Equation" (after Carrillo-Elbar-
 * Skrzeczkowski 2025):
 *
 *  - phi_delta(u) = (2 pi delta^2)^{-d/2} exp(-|u|^2 / (2 delta^2)),
 *    written with beta = 1/(2 delta^2) as (beta/pi)^{d/2} exp(-beta |u|^2).
 *    This is exactly Blob::N_i.
 *  - omega_sigma(u) = (4 pi sigma^2)^{-d/2} exp(-|u|^2 / (4 sigma^2)),
 *    normalised so that int omega_sigma = 1 and
 *    int y (x) y omega_sigma(y) dy = 2 sigma^2 I (2 I for omega_1, Remark 1).
 *  - psi(s) = W(s)/s = s (s-1)^2 / 4, with W(s) = s^2 (s-1)^2 / 4.
 *
 * Only Eigen is needed, so the kernels can be unit-tested without PETSc.
 * The code base is three-dimensional (Eigen::Vector3d, Blob::N_i), so d = 3.
 *
 * @copyright Copyright (c) 2026
 */

#ifndef BLOB_KERNELS_HPP
#define BLOB_KERNELS_HPP

#include <Eigen/Dense>
#include <cmath>

namespace blob_kernels {

/** @brief Spatial dimension of the kernels (the code base is 3D). */
constexpr double kDim = 3.0;

/** @brief Blob width delta from the blob parameter beta = 1/(2 delta^2). */
inline double delta_from_beta(double beta) { return 1.0 / std::sqrt(2.0 * beta); }

/** @brief Blob mollifier phi_delta(u) with beta = 1/(2 delta^2). */
inline double phi(const Eigen::Vector3d &u, double beta) {
  return std::pow(beta / M_PI, 0.5 * kDim) * std::exp(-beta * u.squaredNorm());
}

/** @brief Gradient of phi_delta: -2 beta u phi = -(u/delta^2) phi. */
inline Eigen::Vector3d grad_phi(const Eigen::Vector3d &u, double beta) {
  return (-2.0 * beta * phi(u, beta)) * u;
}

/** @brief Nonlocal interaction kernel omega_sigma(u) (std. dev. sqrt(2) sigma). */
inline double omega(const Eigen::Vector3d &u, double sigma) {
  const double s2 = sigma * sigma;
  return std::pow(4.0 * M_PI * s2, -0.5 * kDim) *
         std::exp(-u.squaredNorm() / (4.0 * s2));
}

/** @brief Gradient of omega_sigma: -u/(2 sigma^2) omega. */
inline Eigen::Vector3d grad_omega(const Eigen::Vector3d &u, double sigma) {
  return (-omega(u, sigma) / (2.0 * sigma * sigma)) * u;
}

/** @brief psi(s) = W(s)/s = s (s-1)^2 / 4. */
inline double psi(double s) { return 0.25 * s * (s - 1.0) * (s - 1.0); }

/** @brief psi'(s) = (3 s^2 - 4 s + 1) / 4. */
inline double psi_prime(double s) { return 0.25 * (3.0 * s * s - 4.0 * s + 1.0); }

} // namespace blob_kernels

#endif /* BLOB_KERNELS_HPP */
