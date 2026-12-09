/**
 * @file Blob-Function.hpp
 * @brief Gaussian Blob implementation derived from ShapeFunction.
 * @date 2026-03-21
 */

#ifndef BLOB_FUNCTION_HPP
#define BLOB_FUNCTION_HPP

#include <Eigen/Dense>
#include "Macros.hpp" 

class Blob : public ShapeFunction {
public:
    virtual ~Blob() {}

    /**
     * @brief Implements N_i(x, x_i) = norm * exp(-beta * |x - x_i|^2)
     */
    double N_i(const Eigen::Vector3d& x, const Eigen::Vector3d& x_i,
               double beta_i) const override;

    /**
     * @brief Implements DN_i = -2 * beta * N_i * (x - x_i)
     */
    Eigen::Vector3d dN_i(const Eigen::Vector3d& x, const Eigen::Vector3d& x_i,
                         double beta_i) const override;

    /**
     * @brief Convolution phi_beta * phi_beta.
     *
     * A Gaussian of precision beta/2, so it is N_i evaluated at beta/2:
     * (beta/(2 pi))^{d/2} exp(-(beta/2) ||x - x_i||^2).
     */
    double phi_convolution(const Eigen::Vector3d &x, const Eigen::Vector3d &x_i,
                           double beta) const;

    /**
     * @brief Interface kernel K_beta = -Laplacian(phi_beta * phi_beta).
     *
     * K_beta(0) = d beta (beta/(2 pi))^{d/2} is nonzero.
     */
    double K(const Eigen::Vector3d &x, const Eigen::Vector3d &x_i,
             double beta) const;

    /**
     * @brief Gradient of K_beta with respect to the first argument.
     * Odd, so it vanishes when x = x_i.
     */
    Eigen::Vector3d grad_K(const Eigen::Vector3d &x, const Eigen::Vector3d &x_i,
                           double beta) const;
};

#endif // BLOB_FUNCTION_HPP