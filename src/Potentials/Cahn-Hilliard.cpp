/**
 * @file Potentials/Cahn-Hilliard.cpp
 * @author Miguel Molinos ([migmolper](https://github.com/migmolper))
 * @brief Cahn-Hilliard GoverningEquations implementation.
 * @version 0.1
 * @date 2025-10-14
 *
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
#include <cmath>

extern PetscMPIInt size_MPI;
extern PetscMPIInt rank_MPI;

/************************************************************************/
/* Interaction kernel K_beta and grad_K_beta from the Gaussian blob notes
 * (13),(19) */
/************************************************************************/

static inline PetscScalar K_beta(const Eigen::Vector3d &u, PetscScalar beta) {
  const unsigned int d = NumberDimensions;
  const PetscScalar r2 = u.squaredNorm();
  const PetscScalar pre_exp_factor =
      std::pow(beta / (2.0 * M_PI), 0.5 * d) * beta * (d - beta * r2);
  return pre_exp_factor * std::exp(-0.5 * beta * r2);
}

static inline Eigen::Vector3d grad_K_beta(const Eigen::Vector3d &u,
                                          PetscScalar beta) {
  const unsigned int d = NumberDimensions;
  const PetscScalar r2 = u.squaredNorm();
  const PetscScalar pre_exp_factor = -std::pow(beta / (2.0 * M_PI), 0.5 * d) *
                                     beta * beta * ((d + 2.0) - beta * r2);
  return pre_exp_factor * std::exp(-0.5 * beta * r2) * u;
}

/** psi(s) = W(s)/s = (1/4) s (s-1)^2 */
static inline PetscScalar psi_CH(PetscScalar s, PetscScalar Kappa) {
  return Kappa * 0.25 * s * (s - 1.0) * (s - 1.0);
}

/** d_psi(s) = (1/4)(3s^2 - 4s + 1) */
static inline PetscScalar psi_prime_CH(PetscScalar s, PetscScalar Kappa) {
  return Kappa * 0.25 * (3.0 * s * s - 4.0 * s + 1.0);
}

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
   Mollified density ρ_h(x_p) = SUM_q(m_q * phi_q(x_p - x_q, beta_q))
    - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
#pragma omp parallel for schedule(runtime)
  for (int site_u = 0; site_u < n_sites; site_u++) {

    PetscScalar rho_k1_u = 0.0;
    Eigen::Map<const Eigen::Vector3d> x_u_k1(&x_k1_ptr[dim * site_u]);

    unsigned int size_Bu = particle_topology[site_u].size;
    const PetscInt *list_Bu = particle_topology[site_u].list;

    for (int idx_i = 0; idx_i < size_Bu; idx_i++) {

      PetscInt site_i = list_Bu[idx_i];
      PetscScalar beta_i = beta_k1_ptr[site_i];
      PetscScalar m_i = mass_ptr[site_i];
      Eigen::Map<const Eigen::Vector3d> x_i_k1(&x_k1_ptr[dim * site_i]);

      rho_k1_u += shapefunc.N_i(x_u_k1, x_i_k1, beta_i) * m_i;
    }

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
   Discrete JKO functional F_h_epsilon (notes eq. 16)
    - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  double JKO_local = 0.0;

#pragma omp parallel for reduction(+ : JKO_local) schedule(runtime)
  for (int site_i = 0; site_i < n_sites; site_i++) {

    PetscScalar rho_k1_i = rho_k1_ptr[site_i];
    Eigen::Map<const Eigen::Vector3d> x_i_k1(&x_k1_ptr[dim * site_i]);
    Eigen::Map<const Eigen::Vector3d> x_i_k(&x_k_ptr[dim * site_i]);
    Eigen::Vector3d Dphi = x_i_k1 - x_i_k;
    PetscScalar m_i = mass_ptr[site_i];
    PetscScalar beta_i = beta_k1_ptr[site_i];

    PetscScalar dr_i_k1 = 1.0 / sqrt(beta_k1_ptr[site_i]);
    PetscScalar dr_i_k = 1.0 / sqrt(beta_k_ptr[site_i]);
    PetscScalar Dr_i = dr_i_k1 - dr_i_k;

    unsigned int size_Bi = particle_topology[site_i].size;
    const PetscInt *list_Bi = particle_topology[site_i].list;

    //! Wasserstein term: ||x_i_k1 - x_i_k||^2 + ||1/sqrt(beta_i_k1) -
    //! 1/sqrt(beta_i_k)||^2
    PetscScalar W2_i = Dphi.squaredNorm() + Dr_i * Dr_i;

    //! Interface energy term: (varepsilon/2) * SUM_j(m_j * K_beta(x_i - x_j))
    //! (notes eq. 12-13)
    PetscScalar E_grad_i = 0.0;
    for (int idx_j = 0; idx_j < size_Bi; idx_j++) {

      PetscInt site_j = list_Bi[idx_j];
      PetscScalar m_j = mass_ptr[site_j];
      Eigen::Map<const Eigen::Vector3d> x_j_k1(&x_k1_ptr[dim * site_j]);
      Eigen::Vector3d u = x_i_k1 - x_j_k1;

      E_grad_i += m_j * K_beta(u, beta_i);
    }

    //! Internal energy (Double-well) contribution via psi(rho_h) (notes eq. 15)
    PetscScalar E_pot_i = psi_CH(rho_k1_i, Kappa);

    PetscScalar JKO_i = (0.5 / Delta_t) * W2_i * m_i +
                        (varepsilon / 2.0) * E_grad_i * m_i +
                        (1.0 / varepsilon) * E_pot_i * m_i;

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
   Exact d_F_h_epsilon / d_x_q (notes eqs. 17, 19, 22)
    - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
#pragma omp parallel for schedule(runtime)
  for (int site_u = 0; site_u < n_sites; site_u++) {

    PetscScalar rho_k1_u = rho_k1_ptr[site_u];
    PetscScalar m_u = mass_ptr[site_u];
    PetscScalar beta_u = beta_k1_ptr[site_u];
    PetscScalar psi_prime_u = psi_prime_CH(rho_k1_u, Kappa);

    Eigen::Map<const Eigen::Vector3d> x_u_k1(&x_k1_ptr[dim * site_u]);
    Eigen::Map<const Eigen::Vector3d> x_u_k(&x_k_ptr[dim * site_u]);
    Eigen::Vector3d Dphi = x_u_k1 - x_u_k;

    unsigned int size_Bu = particle_topology[site_u].size;
    const PetscInt *list_Bu = particle_topology[site_u].list;

    //! d_E_grad_Dq = (varepsilon/2) * SUM_p(m_p * grad_K_beta(x_q - x_p))
    //! (notes eq. 19)
    Eigen::Vector3d D_E_grad_Dq_u = Eigen::Vector3d::Zero();

    //! d_E_pot_Dq = (1/varepsilon) * SUM_p(m_p * (d_psi(rho_q) + d_psi(rho_p))
    //! * grad_phi(x_q - x_p)) (notes eq. 22)
    Eigen::Vector3d D_E_pot_Dq_u = Eigen::Vector3d::Zero();

    for (int idx_p = 0; idx_p < size_Bu; idx_p++) {

      PetscInt site_p = list_Bu[idx_p];
      PetscScalar m_p = mass_ptr[site_p];
      PetscScalar beta_p = beta_k1_ptr[site_p];
      PetscScalar rho_k1_p = rho_k1_ptr[site_p];
      Eigen::Map<const Eigen::Vector3d> x_p_k1(&x_k1_ptr[dim * site_p]);
      Eigen::Vector3d u = x_u_k1 - x_p_k1;

      D_E_grad_Dq_u += m_p * grad_K_beta(u, beta_u);

      Eigen::Vector3d dphi_u = shapefunc.dN_i(x_u_k1, x_p_k1, beta_p);
      D_E_pot_Dq_u +=
          m_p * (psi_prime_u + psi_prime_CH(rho_k1_p, Kappa)) * dphi_u;
    }

    Eigen::Vector3d D_JKO_Dq_u = (Dphi / Delta_t) * m_u +
                                 varepsilon * m_u * D_E_grad_Dq_u +
                                 (1.0 / varepsilon) * m_u * D_E_pot_Dq_u;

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
