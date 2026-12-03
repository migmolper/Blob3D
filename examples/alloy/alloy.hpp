/**
 * @file alloy.hpp
 * @author Miguel Molinos (@migmolper)
 * @brief Null boundary condition for periodic alloy domains.
 * @version 0.1
 * @date 2026-03-12
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "Macros.hpp"

/**
 * @brief No-op barrier for fully periodic boxes (pp pp pp).
 */
class BC_None : public boundaryCondition {
public:
  ~BC_None() override {}

  PetscScalar potential(const Eigen::Vector3d &x) const override {
    (void)x;
    return 0.0;
  }

  Eigen::Vector3d gradient_potential(const Eigen::Vector3d &x) const override {
    (void)x;
    return Eigen::Vector3d::Zero();
  }
};
