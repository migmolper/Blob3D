/**
 * @file Potentials/Cahn-Hilliard.cpp
 * @author Miguel Molinos ([migmolper](https://github.com/migmolper))
 * @brief Cahn-Hilliard GoverningEquations implementation.
 * @version 0.1
 * @date 2025-10-14
 *
 * @copyright Copyright (c) 2025
 *
 */

#include "Potentials/Cahn-Hilliard.hpp"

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

PetscErrorCode CahnHilliardEquations::evaluate_meassure_JKO(
    Vec rho_k1, const Vec x_k1, const Vec beta_k1, const Vec mass,
    const ParticleTopology *particle_topology) {

  PetscFunctionBeginUser;

  unsigned int dim = NumberDimensions;

  Blob shapefunc;

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Get local size
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscInt n_dof;
  PetscCall(VecGetLocalSize(x_k1, &n_dof));
  PetscInt n_sites = n_dof / dim;

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Acces to the local version of the vectors
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  Vec rho_k1_loc, mass_loc, x_k1_loc, beta_k1_loc;
  PetscCall(VecGhostGetLocalForm(rho_k1, &rho_k1_loc));
  PetscCall(VecGhostGetLocalForm(mass, &mass_loc));
  PetscCall(VecGhostGetLocalForm(x_k1, &x_k1_loc));
  PetscCall(VecGhostGetLocalForm(beta_k1, &beta_k1_loc));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Acces to raw data from PETSc local (ghosted) vectors
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscScalar *rho_k1_ptr;
  PetscCall(VecGetArray(rho_k1_loc, &rho_k1_ptr));

  const PetscScalar *x_k1_ptr;
  PetscCall(VecGetArrayRead(x_k1_loc, &x_k1_ptr));

  const PetscScalar *beta_k1_ptr;
  PetscCall(VecGetArrayRead(beta_k1_loc, &beta_k1_ptr));

  const PetscScalar *mass_ptr;
  PetscCall(VecGetArrayRead(mass_loc, &mass_ptr));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   Evaluate the density for the Jordan-Kinderlerhrer-Otto functional
    - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
#pragma omp parallel for schedule(runtime)
  for (int site_u = 0; site_u < n_sites; site_u++) {

    //! @brief Get particle information of site i
    PetscScalar rho_k1_u = 0.0;
    Eigen::Map<const Eigen::Vector3d> x_u_k1(&x_k1_ptr[dim * site_u]);

    //! Get topology data of subset Bu(rc)
    unsigned int size_Bu = particle_topology[site_u].size;
    const PetscInt *list_Bu = particle_topology[site_u].list;

    //! @brief Compute local sum
    for (int idx_i = 0; idx_i < size_Bu; idx_i++) {

      PetscInt site_i = list_Bu[idx_i];
      PetscScalar beta_i = beta_k1_ptr[site_i];
      PetscScalar m_i = mass_ptr[site_i];
      Eigen::Map<const Eigen::Vector3d> x_i_k1(&x_k1_ptr[dim * site_i]);

      rho_k1_u += shapefunc.N_i(x_u_k1, x_i_k1, beta_i) * m_i;
    }

    //! @brief Update local contribution of the residual equation
    rho_k1_ptr[site_u] = rho_k1_u;
  }

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   Restore raw data from PETSc local vector
   - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscCall(VecRestoreArray(rho_k1_loc, &rho_k1_ptr));
  PetscCall(VecRestoreArrayRead(x_k1_loc, &x_k1_ptr));
  PetscCall(VecRestoreArrayRead(beta_k1_loc, &beta_k1_ptr));
  PetscCall(VecRestoreArrayRead(mass_loc, &mass_ptr));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   Restore local version of the vectors
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscCall(VecGhostRestoreLocalForm(rho_k1, &rho_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(x_k1, &x_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(beta_k1, &beta_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(mass, &mass_loc));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/

PetscErrorCode CahnHilliardEquations::evaluate_JKO(
    PetscScalar *JKO_system, PetscScalar Delta_t, const Vec rho_k1,
    const Vec x_k1, const Vec x_k, const Vec beta_k1, const Vec beta_k,
    const Vec mass, const ParticleTopology *particle_topology) {

  PetscFunctionBeginUser;

  unsigned int dim = NumberDimensions;

  Blob shapefunc;

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Get local size
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscInt n_dof;
  PetscCall(VecGetLocalSize(x_k1, &n_dof));
  PetscInt n_sites = n_dof / dim;

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Acces to the local version of the vectors
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  Vec rho_k1_loc, x_k1_loc, x_k_loc, beta_k1_loc, beta_k_loc, mass_loc;
  PetscCall(VecGhostGetLocalForm(rho_k1, &rho_k1_loc));
  PetscCall(VecGhostGetLocalForm(x_k1, &x_k1_loc));
  PetscCall(VecGhostGetLocalForm(x_k, &x_k_loc));
  PetscCall(VecGhostGetLocalForm(beta_k1, &beta_k1_loc));
  PetscCall(VecGhostGetLocalForm(beta_k, &beta_k_loc));
  PetscCall(VecGhostGetLocalForm(mass, &mass_loc));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Acces to raw data from PETSc local (ghosted) vectors
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  const PetscScalar *rho_k1_ptr;
  PetscCall(VecGetArrayRead(rho_k1_loc, &rho_k1_ptr));

  const PetscScalar *x_k1_ptr;
  PetscCall(VecGetArrayRead(x_k1_loc, &x_k1_ptr));

  const PetscScalar *x_k_ptr;
  PetscCall(VecGetArrayRead(x_k_loc, &x_k_ptr));

  const PetscScalar *beta_k1_ptr;
  PetscCall(VecGetArrayRead(beta_k1_loc, &beta_k1_ptr));

  const PetscScalar *beta_k_ptr;
  PetscCall(VecGetArrayRead(beta_k_loc, &beta_k_ptr));

  const PetscScalar *mass_ptr;
  PetscCall(VecGetArrayRead(mass_loc, &mass_ptr));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   Evaluate the Jordan-Kinderlerhrer-Otto functional
    - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  double JKO_local = 0.0;

#pragma omp parallel for reduction(+ : JKO_local) schedule(runtime)
  for (int site_i = 0; site_i < n_sites; site_i++) {

    //! @brief Get particle information of site i
    PetscScalar rho_k1_i = rho_k1_ptr[site_i];
    Eigen::Map<const Eigen::Vector3d> x_i_k1(&x_k1_ptr[dim * site_i]);
    Eigen::Map<const Eigen::Vector3d> x_i_k(&x_k_ptr[dim * site_i]);
    Eigen::Vector3d Dphi = x_i_k1 - x_i_k;
    PetscScalar m_i = mass_ptr[site_i];
    PetscScalar L2_Dphi = Dphi.norm();

    PetscScalar dr_i_k1 = 1.0 / sqrt(beta_k1_ptr[site_i]);
    PetscScalar dr_i_k = 1.0 / sqrt(beta_k_ptr[site_i]);
    PetscScalar Dr_i = dr_i_k1 - dr_i_k;

    //! Get topology data of subset Bi(rc)
    unsigned int size_Bi = particle_topology[site_i].size;
    const PetscInt *list_Bi = particle_topology[site_i].list;

    //! @brief Compute the local contribution to the Wasserstein norm
    PetscScalar W2_i = L2_Dphi * L2_Dphi + Dr_i * Dr_i;

    //! @brief Compute local contribution to the internface energy term
    PetscScalar E_grad_i = 0.0;
    for (int idx_j = 0; idx_j < size_Bi; idx_j++) {

      PetscInt site_j = list_Bi[idx_j];
      PetscScalar beta_j = beta_k1_ptr[site_j];
      PetscScalar m_j = mass_ptr[site_j];
      Eigen::Map<const Eigen::Vector3d> x_j_k1(&x_k1_ptr[dim * site_j]);
      Eigen::Vector3d u = x_i_k1 - x_j_k1;
      PetscScalar L2_u = u.norm();

      E_grad_i += shapefunc.N_i(x_i_k1, x_j_k1, beta_j) * beta_j *
                  (3 - L2_u * L2_u) * m_j;
    }

    //! @brief Compute the double-well potential energy term
    PetscScalar E_pot_i =
        (1.0 / 4.0) * rho_k1_i * (rho_k1_i - 1) * (rho_k1_i - 1);

    //! @brief Compute the local contributuon to the JKO functional
    PetscScalar JKO_i = (0.5 / Delta_t) * W2_i * m_i +
                        (varepsilon / 2.0) * E_grad_i * m_i +
                        (1.0 / varepsilon) * E_pot_i * m_i;

    //! @brief Update local contribution of the residual equation
    JKO_local += JKO_i;
  }

  //! Perform partial sum reduction of each MPI process
  PetscCall(MPIU_Allreduce(&JKO_local, JKO_system, 1, MPI_DOUBLE, MPI_SUM,
                           MPI_COMM_WORLD));

  //! Check if the internal energy is a NAN
  if (PetscIsNanReal(*JKO_system) == PETSC_TRUE) {
    PetscCall(PetscError(PETSC_COMM_SELF, __LINE__, "evaluate_JKO", __FILE__,
                         PETSC_ERR_RETURN, PETSC_ERROR_INITIAL,
                         "The internal energy takes a NaN value"));
    PetscFunctionReturn(PETSC_ERR_RETURN);
  }

  //! Check if the internal energy is infinity
  if (PetscIsInfReal(*JKO_system) == PETSC_TRUE) {
    PetscCall(PetscError(PETSC_COMM_SELF, __LINE__, "evaluate_JKO", __FILE__,
                         PETSC_ERR_RETURN, PETSC_ERROR_INITIAL,
                         "The internal energy takes a infinity value"));
    PetscFunctionReturn(PETSC_ERR_RETURN);
  }

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   Restore raw data from PETSc local vector
   - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscCall(VecRestoreArrayRead(rho_k1_loc, &rho_k1_ptr));
  PetscCall(VecRestoreArrayRead(x_k1_loc, &x_k1_ptr));
  PetscCall(VecRestoreArrayRead(x_k_loc, &x_k_ptr));
  PetscCall(VecRestoreArrayRead(beta_k1_loc, &beta_k1_ptr));
  PetscCall(VecRestoreArrayRead(beta_k_loc, &beta_k_ptr));
  PetscCall(VecRestoreArrayRead(mass_loc, &mass_ptr));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   Restore local version of the vectors
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscCall(VecGhostRestoreLocalForm(rho_k1, &rho_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(x_k1, &x_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(x_k, &x_k_loc));
  PetscCall(VecGhostRestoreLocalForm(beta_k1, &beta_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(beta_k, &beta_k_loc));
  PetscCall(VecGhostRestoreLocalForm(mass, &mass_loc));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/

PetscErrorCode CahnHilliardEquations::evaluate_D_JKO_Dq(
    Vec D_JKO_Dq, PetscScalar Delta_t, const Vec rho_k1, const Vec x_k1,
    const Vec x_k, const Vec beta_k1, const Vec mass,
    const ParticleTopology *particle_topology) {
  PetscFunctionBeginUser;

  unsigned int dim = NumberDimensions;

  Blob shapefunc;

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Get local size
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscInt n_dof;
  PetscCall(VecGetLocalSize(x_k1, &n_dof));
  PetscInt n_sites = n_dof / dim;

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Acces to the local version of the vectors
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  Vec D_JKO_Dq_loc, rho_k1_loc, x_k1_loc, x_k_loc, beta_k1_loc, mass_loc;
  PetscCall(VecGhostGetLocalForm(D_JKO_Dq, &D_JKO_Dq_loc));
  PetscCall(VecGhostGetLocalForm(rho_k1, &rho_k1_loc));
  PetscCall(VecGhostGetLocalForm(x_k1, &x_k1_loc));
  PetscCall(VecGhostGetLocalForm(x_k, &x_k_loc));
  PetscCall(VecGhostGetLocalForm(beta_k1, &beta_k1_loc));
  PetscCall(VecGhostGetLocalForm(mass, &mass_loc));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Acces to raw data from PETSc local (ghosted) vectors
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscScalar *D_JKO_Dq_ptr;
  PetscCall(VecGetArray(D_JKO_Dq_loc, &D_JKO_Dq_ptr));

  const PetscScalar *rho_k1_ptr;
  PetscCall(VecGetArrayRead(rho_k1_loc, &rho_k1_ptr));

  const PetscScalar *x_k1_ptr;
  PetscCall(VecGetArrayRead(x_k1_loc, &x_k1_ptr));

  const PetscScalar *x_k_ptr;
  PetscCall(VecGetArrayRead(x_k_loc, &x_k_ptr));

  const PetscScalar *beta_k1_ptr;
  PetscCall(VecGetArrayRead(beta_k1_loc, &beta_k1_ptr));

  const PetscScalar *mass_ptr;
  PetscCall(VecGetArrayRead(mass_loc, &mass_ptr));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   Evaluate the Jordan-Kinderlerhrer-Otto functional
    - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
#pragma omp parallel for schedule(runtime)
  for (int site_u = 0; site_u < n_sites; site_u++) {

    //! @brief Get particle information of site i
    PetscScalar rho_k1_u = rho_k1_ptr[site_u];
    PetscScalar m_u = mass_ptr[site_u];
    Eigen::Vector3d d_rho_k1_dx_u = Eigen::Vector3d::Zero();
    Eigen::Map<const Eigen::Vector3d> x_u_k1(&x_k1_ptr[dim * site_u]);
    Eigen::Map<const Eigen::Vector3d> x_u_k(&x_k_ptr[dim * site_u]);
    Eigen::Vector3d Dphi = x_u_k1 - x_u_k;

    //! Get topology data of subset Bu(rc)
    unsigned int size_Bu = particle_topology[site_u].size;
    const PetscInt *list_Bu = particle_topology[site_u].list;

    //! @brief Density gradient and interface-energy contribution at site u
    Eigen::Vector3d D_E_grad_Dq_u = Eigen::Vector3d::Zero();
    for (int idx_j = 0; idx_j < size_Bu; idx_j++) {

      PetscInt site_j = list_Bu[idx_j];
      PetscScalar beta_j = beta_k1_ptr[site_j];
      PetscScalar m_j = mass_ptr[site_j];
      Eigen::Map<const Eigen::Vector3d> x_j_k1(&x_k1_ptr[dim * site_j]);
      Eigen::Vector3d u = x_u_k1 - x_j_k1;
      PetscScalar L2_u2 = u.squaredNorm();
      PetscScalar N_uj = shapefunc.N_i(x_u_k1, x_j_k1, beta_j);
      Eigen::Vector3d dN_uj = shapefunc.dN_i(x_u_k1, x_j_k1, beta_j);

      d_rho_k1_dx_u += dN_uj * m_j;
      D_E_grad_Dq_u +=
          (dN_uj * beta_j * (3.0 - L2_u2) - N_uj * beta_j * 2.0 * u) * m_j;
    }

    //! @brief Double-well potential chain rule: W'(rho) * drho/dq
    PetscScalar W_prime =
        (1.0 / 4.0) * (rho_k1_u - 1.0) * (3.0 * rho_k1_u - 1.0);
    Eigen::Vector3d D_E_pot_Dq_u = W_prime * d_rho_k1_dx_u;

    //! @brief Local contribution to the JKO functional gradient
    Eigen::Vector3d D_JKO_Dq_u = (Dphi / Delta_t) * m_u +
                                 (varepsilon / 2.0) * D_E_grad_Dq_u * m_u +
                                 (1.0 / varepsilon) * D_E_pot_Dq_u * m_u;

    //! Fill residual vector
    for (PetscInt alpha = 0; alpha < dim; alpha++) {
      D_JKO_Dq_ptr[site_u * dim + alpha] = D_JKO_Dq_u(alpha);
    }
  }

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   Restore raw data from PETSc local vector
   - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscCall(VecRestoreArray(D_JKO_Dq_loc, &D_JKO_Dq_ptr));
  PetscCall(VecRestoreArrayRead(rho_k1_loc, &rho_k1_ptr));
  PetscCall(VecRestoreArrayRead(x_k1_loc, &x_k1_ptr));
  PetscCall(VecRestoreArrayRead(x_k_loc, &x_k_ptr));
  PetscCall(VecRestoreArrayRead(beta_k1_loc, &beta_k1_ptr));
  PetscCall(VecRestoreArrayRead(mass_loc, &mass_ptr));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   Restore local version of the vectors
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscCall(VecGhostRestoreLocalForm(D_JKO_Dq, &D_JKO_Dq_loc));
  PetscCall(VecGhostRestoreLocalForm(rho_k1, &rho_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(x_k1, &x_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(x_k, &x_k_loc));
  PetscCall(VecGhostRestoreLocalForm(beta_k1, &beta_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(mass, &mass_loc));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/
