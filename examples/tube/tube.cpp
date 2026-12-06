/**
 * @file Boundaries/tube.cpp
 * @author Miguel Molinos ([migmolper](https://github.com/migmolper))
 * @brief Barrier potential confining particles to a circular tube.
 * @version 0.1
 * @date 2026-12-04
 *
 * @copyright Copyright (c) 2026
 */

#include "Boundaries/tube.hpp"

#include "petscsys.h"
#include "petscvec.h"
#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef USE_OPENMP
#include <omp.h>
#endif

/************************************************************************/

Eigen::Vector3d BC_Tube::penetration(const Eigen::Vector3d &x) const {

  Eigen::Vector3d d = Eigen::Vector3d::Zero();

  //! Lateral wall: radial excess beyond R
  const Eigen::Vector2d rho_xy(x(0) - axis_xy(0), x(1) - axis_xy(1));
  const double r = rho_xy.norm();
  if (r > radius) {
    d(0) = (r - radius) * rho_xy(0) / r;
    d(1) = (r - radius) * rho_xy(1) / r;
  }

  //! End walls
  if (x(2) < z_lo) {
    d(2) = x(2) - z_lo;
  } else if (x(2) > z_hi) {
    d(2) = x(2) - z_hi;
  }

  return d;
}

/************************************************************************/

PetscErrorCode BC_Tube::add_barrier_potential(PetscScalar *V,
                                              const Eigen::Vector3d x_u_k1) {
  PetscFunctionBeginUser;

  *V = 0.5 * penalty * penetration(x_u_k1).squaredNorm();

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/

PetscErrorCode BC_Tube::add_barrier_forces(Eigen::Vector3d &D_V_Dq_u,
                                           const Eigen::Vector3d x_u_k1) {
  PetscFunctionBeginUser;

  const unsigned int dim = NumberDimensions;

  D_V_Dq_u = penalty * penetration(x_u_k1);

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/

/********************************************************************************/

CylinderSegmentRegion::CylinderSegmentRegion(const Eigen::Vector3d &origin,
                                             const Eigen::Vector3d &axis,
                                             double s_min, double s_max,
                                             double radius)
    : origin_(origin), axis_(axis.normalized()), s_min_(s_min), s_max_(s_max),
      radius_(radius) {
  //! Orthonormal basis {e1, e2} of the plane normal to the axis
  Eigen::Vector3d trial = (std::fabs(axis_(0)) < 0.9)
                              ? Eigen::Vector3d::UnitX()
                              : Eigen::Vector3d::UnitY();
  e1_ = (trial - trial.dot(axis_) * axis_).normalized();
  e2_ = axis_.cross(e1_);
}

bool CylinderSegmentRegion::contains(const Eigen::Vector3d &x) const {
  const Eigen::Vector3d d = x - origin_;
  const double s = d.dot(axis_);
  if (s < s_min_ || s > s_max_)
    return false;
  return (d - s * axis_).squaredNorm() <= radius_ * radius_;
}

Eigen::Vector3d CylinderSegmentRegion::sample(std::mt19937_64 &rng) const {
  std::uniform_real_distribution<double> U(0.0, 1.0);
  //! Uniform in the disc: r = R sqrt(u) (area-preserving)
  const double r = radius_ * std::sqrt(U(rng));
  const double theta = 2.0 * M_PI * U(rng);
  const double s = s_min_ + (s_max_ - s_min_) * U(rng);
  return origin_ + s * axis_ +
         r * (std::cos(theta) * e1_ + std::sin(theta) * e2_);
}

double CylinderSegmentRegion::volume() const {
  return base_area() * (s_max_ - s_min_);
}

double CylinderSegmentRegion::base_area() const {
  return M_PI * radius_ * radius_;
}
