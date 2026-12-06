

#include "Boundaries/sphere.hpp"

#include "petscsys.h"
#include "petscvec.h"
#include <cstdlib>
#if __APPLE__
#include <malloc/_malloc.h>
#endif
#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef USE_OPENMP
#include <omp.h>
#endif
#include "Blobs/Blob-Function.hpp"
#include "Blobs/Blobs.hpp"
#include "Macros.hpp"

extern PetscMPIInt size_MPI;
extern PetscMPIInt rank_MPI;

/************************************************************************/

PetscErrorCode BC_Sphere::add_barrier_potential(PetscScalar *V,
                                                const Eigen::Vector3d x_u_k1) {
  PetscFunctionBeginUser;

  //! @brief Compute the distance between the particle and the center of the
  //! sphere
  PetscScalar distance = (x_u_k1 - center_sphere).norm() - radius_sphere;

  //! @brief Add the barrier potential to the JKO system
  *V = 0.5 * penalty * DSQR(distance);

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/

PetscErrorCode BC_Sphere::add_barrier_forces(Eigen::Vector3d &D_V_Dq_u,
                                             const Eigen::Vector3d x_u_k1) {

  PetscFunctionBeginUser;

  unsigned int dim = NumberDimensions;

  //! @brief Compute the distance between the particle and the center of the
  //! sphere
  PetscScalar distance = (x_u_k1 - center_sphere).norm() - radius_sphere;

  //! @brief Compute the barrier forceforce_u
  D_V_Dq_u = -penalty * distance * (x_u_k1 - center_sphere).normalized();

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/