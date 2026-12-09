/**
 * @file Blob-Function.cpp
 * @date 2026-03-21
 */

#include "Blobs/Blob-Function.hpp"
#include <cmath>

/************************************************************************/

double Blob::N_i(const Eigen::Vector3d& x, const Eigen::Vector3d& x_i,
                 double beta_i) const {

  double r2 = (x - x_i).squaredNorm();

  return std::pow((beta_i / M_PI), 1.5) * std::exp(-beta_i * r2);
}

/************************************************************************/

Eigen::Vector3d Blob::dN_i(const Eigen::Vector3d& x, const Eigen::Vector3d& x_i,
                           double beta_i) const {

  Eigen::Vector3d dx = x - x_i;

  return -N_i(x, x_i, beta_i) * 2.0 * beta_i * dx;
}

/************************************************************************/

double Blob::phi_convolution(const Eigen::Vector3d &x,
                             const Eigen::Vector3d &x_i, double beta) const {
  return N_i(x, x_i, 0.5 * beta);
}

/************************************************************************/

double Blob::K(const Eigen::Vector3d &x, const Eigen::Vector3d &x_i,
               double beta) const {
  const double r2 = (x - x_i).squaredNorm();
  return phi_convolution(x, x_i, beta) * beta *
         (static_cast<double>(NumberDimensions) - beta * r2);
}

/************************************************************************/

Eigen::Vector3d Blob::grad_K(const Eigen::Vector3d &x,
                             const Eigen::Vector3d &x_i, double beta) const {
  const double r2 = (x - x_i).squaredNorm();
  //! dN_i at precision beta/2 equals -beta * phi_convolution * (x - x_i),
  //! which turns the notes' formula into this factor times dN_i.
  return (beta * ((static_cast<double>(NumberDimensions) + 2.0) - beta * r2)) *
         dN_i(x, x_i, 0.5 * beta);
}

/************************************************************************/