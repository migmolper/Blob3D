

#include "sphere.hpp"

#include "petscsys.h"
#include "petscvec.h"
#include <cmath>
#include <random>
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
                                                const Eigen::Vector3d x_u_k1) const {
  PetscFunctionBeginUser;

  //! One-sided distance to the sphere: 0 inside Ω, ||x-c|| - R outside
  const PetscScalar gap = (x_u_k1 - center_sphere).norm() - radius_sphere;
  *V = (gap > 0.0) ? 0.5 * penalty * DSQR(gap) : 0.0;

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/

PetscErrorCode BC_Sphere::add_barrier_forces(Eigen::Vector3d &D_V_Dq_u,
                                             const Eigen::Vector3d x_u_k1) const {

  PetscFunctionBeginUser;

  const Eigen::Vector3d radial = x_u_k1 - center_sphere;
  const PetscScalar radius = radial.norm();
  const PetscScalar gap = radius - radius_sphere;
  //! dV/dx = C * gap * e_r outside Ω, and 0 inside (minimizer pushes back in)
  if (gap > 0.0 && radius > 0.0)
    D_V_Dq_u = penalty * gap * (radial / radius);
  else
    D_V_Dq_u.setZero();

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/

Eigen::Vector3d InjectionPointRegion::sample(std::mt19937_64 &rng) const {
  if (jitter_ <= 0.0)
    return x_;

  std::normal_distribution<double> normal(0.0, jitter_);
  for (int attempt = 0; attempt < 64; attempt++) {
    Eigen::Vector3d x = x_;
    x(0) += normal(rng);
    x(1) += normal(rng);
    x(2) += normal(rng);
    if ((x - center_).norm() < radius_)
      return x;
  }
  return x_;
}

/************************************************************************/

PetscInt SphereInjectionBC::particle_change(PetscInt n_layer, double time,
                                            double dt) {
  (void)n_layer;
  (void)dt;

  //! Particle k = 0 is the seed at t = 0. Particle k is due at t = k T0/n,
  //! so at time t the count due is 1 + floor(n t / T0), capped at n.
  PetscInt due = n_total_;
  if (time < inject_time_) {
    due = 1 + (PetscInt)std::floor(n_total_ * time / inject_time_ + 1e-10);
    if (due > n_total_)
      due = n_total_;
    if (due < delivered_)
      due = delivered_;
  }

  const PetscInt delta = due - delivered_;
  delivered_ += delta;
  return delta;
}

/************************************************************************/