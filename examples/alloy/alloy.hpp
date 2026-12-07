/**
 * @file alloy.hpp
 * @brief Null barrier for a periodic box.
 */

#ifndef ALLOY_HPP
#define ALLOY_HPP

#include "Macros.hpp"

/**
 * @brief No-op barrier. The periodic box is enforced by the mesh, not by a
 * potential.
 */
class BC_None : public boundaryCondition {
public:
  ~BC_None() override {}

  PetscErrorCode
  add_barrier_potential(PetscScalar *V,
                        const Eigen::Vector3d x_u_k1) const override {
    (void)x_u_k1;
    *V = 0.0;
    return PETSC_SUCCESS;
  }

  PetscErrorCode
  add_barrier_forces(Eigen::Vector3d &D_V_Dq_u,
                     const Eigen::Vector3d x_u_k1) const override {
    (void)x_u_k1;
    D_V_Dq_u.setZero();
    return PETSC_SUCCESS;
  }
};

#endif /* ALLOY_HPP */
