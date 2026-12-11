/**
 * @file Potentials/Cahn-Hilliard.cpp
 * @brief JKO energy and position gradient of the Cahn-Hilliard blob method.
 *
 * The sums run over the owned particles. Each owned particle sees its
 * neighbours, including ghosts and itself, so the double sum
 * (epsilon/2) sum_{p,q} m_p m_q K_beta is assembled once. The self
 * interaction K_beta(0) belongs in the energy and in the density; its
 * position gradient is zero.
 */

#include "Potentials/Cahn-Hilliard.hpp"

#include "petscsys.h"
#include "petscvec.h"
#include <cmath>
#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef USE_OPENMP
#include <omp.h>
#endif
#include "Blobs/Blob-Function.hpp"
#include "Blobs/Blobs.hpp"

namespace {

//! Proximal width increment of one particle: beta^{-1/2}_{k+1} - beta^{-1/2}_k.
inline double width_increment(double beta_new, double beta_old) {
  return 1.0 / std::sqrt(beta_new) - 1.0 / std::sqrt(beta_old);
}

} // namespace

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
    const Vec mass, const ParticleTopology *particle_topology,
    const boundaryCondition &boundary_conditions) {

  PetscFunctionBeginUser;

  PetscCheck(epsilon > 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE,
             "Cahn-Hilliard epsilon must be positive");
  PetscCheck(Delta_t > 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE,
             "Cahn-Hilliard time step must be positive");

  const unsigned int dim = NumberDimensions;

  Blob shapefunc;

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Get local size
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscInt n_dof;
  PetscCall(VecGetLocalSize(x_k1, &n_dof));
  const PetscInt n_sites = n_dof / dim;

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
    const Eigen::Vector3d Dphi = x_i_k1 - x_i_k;
    PetscScalar m_i = mass_ptr[site_i];
    PetscScalar L2_Dphi = Dphi.norm();

    PetscScalar dr_i_k1 = 1.0 / sqrt(beta_k1_ptr[site_i]);
    PetscScalar dr_i_k = 1.0 / sqrt(beta_k_ptr[site_i]);
    PetscScalar Dr_i = dr_i_k1 - dr_i_k;

    //! Compute intereaction term
    const PetscInt size_Bi = particle_topology[site_i].size;
    const PetscInt *list_Bi = particle_topology[site_i].list;
    double interaction = 0.0;
    for (PetscInt idx = 0; idx < size_Bi; idx++) {
      const PetscInt site_j = list_Bi[idx];
      Eigen::Map<const Eigen::Vector3d> x_j_k1(&x_k1_ptr[dim * site_j]);
      interaction +=
          mass_ptr[site_j] * shapefunc.K(x_i_k1, x_j_k1, beta_k1_ptr[site_i]);
    }

    //! Barrier potential of the example geometry (per particle)
    PetscScalar barrier_potential_i = 0.0;
    boundary_conditions.add_barrier_potential(&barrier_potential_i, x_i_k1);

    //! Compute the contribution of the JKO functional
    //! (d/2)|beta^{-1/2} difference|^2 is the Gaussian Wasserstein width cost.
    const double JKO_i =
        (0.5 / Delta_t) * (L2_Dphi * L2_Dphi + 0.5 * dim * Dr_i * Dr_i) * m_i +
        (epsilon / 2.0) * m_i * interaction + (m_i / epsilon) * psi(rho_k1_i) +
        barrier_potential_i * m_i;

    JKO_local += JKO_i;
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

  PetscCall(MPIU_Allreduce(&JKO_local, JKO_system, 1, MPI_DOUBLE, MPI_SUM,
                           MPI_COMM_WORLD));

  //! Perform partial sum reduction of each MPI process
  if (PetscIsNanReal(*JKO_system) == PETSC_TRUE ||
      PetscIsInfReal(*JKO_system) == PETSC_TRUE) {
    PetscCall(PetscError(PETSC_COMM_SELF, __LINE__, "evaluate_JKO", __FILE__,
                         PETSC_ERR_RETURN, PETSC_ERROR_INITIAL,
                         "The Cahn-Hilliard energy is not finite"));
    PetscFunctionReturn(PETSC_ERR_RETURN);
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/

PetscErrorCode CahnHilliardEquations::evaluate_D_JKO_Dq(
    Vec D_JKO_Dq, PetscScalar Delta_t, const Vec rho_k1, const Vec x_k1,
    const Vec x_k, const Vec beta_k1, const Vec mass,
    const ParticleTopology *particle_topology,
    const boundaryCondition &boundary_conditions) {

  PetscFunctionBeginUser;

  PetscCheck(epsilon > 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE,
             "Cahn-Hilliard epsilon must be positive");
  PetscCheck(Delta_t > 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE,
             "Cahn-Hilliard time step must be positive");

  const unsigned int dim = NumberDimensions;

  Blob shapefunc;

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Get local size
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscInt n_dof;
  PetscCall(VecGetLocalSize(x_k1, &n_dof));
  const PetscInt n_sites = n_dof / dim;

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

  /**
   * Position Euler-Lagrange residual:
   *   m_q (x_q,k+1 - x_q,k) / dt
   *   + epsilon m_q sum_p m_p grad K_beta(x_q - x_p)
   *   + (1/epsilon) m_q sum_p m_p (psi'(s_q) + psi'(s_p)) grad phi_beta.
   */
#pragma omp parallel for schedule(runtime)
  for (int site_u = 0; site_u < n_sites; site_u++) {

    //! @brief Get particle information of site i
    PetscScalar rho_k1_u = rho_k1_ptr[site_u];
    const double beta_u = beta_k1_ptr[site_u];
    PetscScalar m_u = mass_ptr[site_u];
    const double psi_q = psi_prime(rho_k1_ptr[site_u]);
    Eigen::Map<const Eigen::Vector3d> x_u_k1(&x_k1_ptr[dim * site_u]);
    Eigen::Map<const Eigen::Vector3d> x_u_k(&x_k_ptr[dim * site_u]);
    Eigen::Vector3d Dphi = x_u_k1 - x_u_k;

    //! Get topology data of subset Bu(rc)
    const PetscInt size_Bu = particle_topology[site_u].size;
    const PetscInt *list_Bu = particle_topology[site_u].list;

    Eigen::Vector3d grad_interaction = Eigen::Vector3d::Zero();
    Eigen::Vector3d grad_well = Eigen::Vector3d::Zero();
    for (PetscInt idx = 0; idx < size_Bu; idx++) {
      const PetscInt site_i = list_Bu[idx];
      Eigen::Map<const Eigen::Vector3d> x_i_k1(&x_k1_ptr[dim * site_i]);
      const double m_i = mass_ptr[site_i];
      grad_interaction += m_i * shapefunc.grad_K(x_u_k1, x_i_k1, beta_u);
      grad_well += m_i * (psi_q + psi_prime(rho_k1_ptr[site_i])) *
                   shapefunc.dN_i(x_u_k1, x_i_k1, beta_u);
    }

    //! Barrier force of the example geometry (per particle)
    Eigen::Vector3d D_V_Dq_u = Eigen::Vector3d::Zero();
    boundary_conditions.add_barrier_forces(D_V_Dq_u, x_u_k1);

    const Eigen::Vector3d D_JKO_Dq_us =
        (Dphi / Delta_t) * m_u + (epsilon * m_u) * grad_interaction +
        (m_u / epsilon) * grad_well + D_V_Dq_u * m_u;

    for (unsigned int alpha = 0; alpha < dim; alpha++) {
      D_JKO_Dq_ptr[site_u * dim + alpha] = D_JKO_Dq_us(alpha);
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
