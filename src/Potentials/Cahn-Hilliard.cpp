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

  const unsigned int dim = NumberDimensions;

  PetscInt n_dof;
  PetscCall(VecGetLocalSize(x_k1, &n_dof));
  const PetscInt n_sites = n_dof / dim;

  Vec rho_k1_loc, mass_loc, x_k1_loc, beta_k1_loc;
  PetscCall(VecGhostGetLocalForm(rho_k1, &rho_k1_loc));
  PetscCall(VecGhostGetLocalForm(mass, &mass_loc));
  PetscCall(VecGhostGetLocalForm(x_k1, &x_k1_loc));
  PetscCall(VecGhostGetLocalForm(beta_k1, &beta_k1_loc));

  PetscScalar *rho_k1_ptr;
  PetscCall(VecGetArray(rho_k1_loc, &rho_k1_ptr));
  const PetscScalar *x_k1_ptr;
  PetscCall(VecGetArrayRead(x_k1_loc, &x_k1_ptr));
  const PetscScalar *beta_k1_ptr;
  PetscCall(VecGetArrayRead(beta_k1_loc, &beta_k1_ptr));
  const PetscScalar *mass_ptr;
  PetscCall(VecGetArrayRead(mass_loc, &mass_ptr));

  //! s_a = sum_b m_b phi_beta(x_a - x_b), one beta (the particle's own).
#pragma omp parallel for schedule(runtime)
  for (int site_a = 0; site_a < n_sites; site_a++) {
    const double beta = beta_k1_ptr[site_a];
    Eigen::Map<const Eigen::Vector3d> x_a(&x_k1_ptr[dim * site_a]);

    const PetscInt size_Ba = particle_topology[site_a].size;
    const PetscInt *list_Ba = particle_topology[site_a].list;

    double s_a = 0.0;
    for (PetscInt idx = 0; idx < size_Ba; idx++) {
      const PetscInt site_b = list_Ba[idx];
      Eigen::Map<const Eigen::Vector3d> x_b(&x_k1_ptr[dim * site_b]);
      s_a += mass_ptr[site_b] * phi(x_a - x_b, beta);
    }
    rho_k1_ptr[site_a] = s_a;
  }

  PetscCall(VecRestoreArray(rho_k1_loc, &rho_k1_ptr));
  PetscCall(VecRestoreArrayRead(x_k1_loc, &x_k1_ptr));
  PetscCall(VecRestoreArrayRead(beta_k1_loc, &beta_k1_ptr));
  PetscCall(VecRestoreArrayRead(mass_loc, &mass_ptr));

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

  PetscInt n_dof;
  PetscCall(VecGetLocalSize(x_k1, &n_dof));
  const PetscInt n_sites = n_dof / dim;

  Vec rho_k1_loc, x_k1_loc, x_k_loc, beta_k1_loc, beta_k_loc, mass_loc;
  PetscCall(VecGhostGetLocalForm(rho_k1, &rho_k1_loc));
  PetscCall(VecGhostGetLocalForm(x_k1, &x_k1_loc));
  PetscCall(VecGhostGetLocalForm(x_k, &x_k_loc));
  PetscCall(VecGhostGetLocalForm(beta_k1, &beta_k1_loc));
  PetscCall(VecGhostGetLocalForm(beta_k, &beta_k_loc));
  PetscCall(VecGhostGetLocalForm(mass, &mass_loc));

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

  double JKO_local = 0.0;

#pragma omp parallel for reduction(+ : JKO_local) schedule(runtime)
  for (int site_a = 0; site_a < n_sites; site_a++) {
    const double beta = beta_k1_ptr[site_a];
    const double m_a = mass_ptr[site_a];
    const double s_a = rho_k1_ptr[site_a];
    Eigen::Map<const Eigen::Vector3d> x_a(&x_k1_ptr[dim * site_a]);
    Eigen::Map<const Eigen::Vector3d> x_a_old(&x_k_ptr[dim * site_a]);
    const Eigen::Vector3d dx = x_a - x_a_old;
    const double dsigma = width_increment(beta, beta_k_ptr[site_a]);

    const PetscInt size_Ba = particle_topology[site_a].size;
    const PetscInt *list_Ba = particle_topology[site_a].list;

    //! (epsilon/2) m_a sum_b m_b K_beta(x_a - x_b), self term included.
    double interaction = 0.0;
    for (PetscInt idx = 0; idx < size_Ba; idx++) {
      const PetscInt site_b = list_Ba[idx];
      Eigen::Map<const Eigen::Vector3d> x_b(&x_k1_ptr[dim * site_b]);
      interaction += mass_ptr[site_b] * K(x_a - x_b, beta);
    }

    PetscScalar barrier = 0.0;
    boundary_conditions.add_barrier_potential(&barrier, x_a);

    const double proximal =
        (0.5 / Delta_t) * m_a *
        (dx.squaredNorm() +
         0.5 * static_cast<double>(NumberDimensions) * dsigma * dsigma);

    JKO_local += proximal + (epsilon / 2.0) * m_a * interaction +
                 (m_a / epsilon) * psi(s_a) + barrier * m_a;
  }

  PetscCall(VecRestoreArrayRead(rho_k1_loc, &rho_k1_ptr));
  PetscCall(VecRestoreArrayRead(x_k1_loc, &x_k1_ptr));
  PetscCall(VecRestoreArrayRead(x_k_loc, &x_k_ptr));
  PetscCall(VecRestoreArrayRead(beta_k1_loc, &beta_k1_ptr));
  PetscCall(VecRestoreArrayRead(beta_k_loc, &beta_k_ptr));
  PetscCall(VecRestoreArrayRead(mass_loc, &mass_ptr));

  PetscCall(VecGhostRestoreLocalForm(rho_k1, &rho_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(x_k1, &x_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(x_k, &x_k_loc));
  PetscCall(VecGhostRestoreLocalForm(beta_k1, &beta_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(beta_k, &beta_k_loc));
  PetscCall(VecGhostRestoreLocalForm(mass, &mass_loc));

  PetscCall(MPIU_Allreduce(&JKO_local, JKO_system, 1, MPI_DOUBLE, MPI_SUM,
                           MPI_COMM_WORLD));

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

  PetscInt n_dof;
  PetscCall(VecGetLocalSize(x_k1, &n_dof));
  const PetscInt n_sites = n_dof / dim;

  Vec D_JKO_Dq_loc, rho_k1_loc, x_k1_loc, x_k_loc, beta_k1_loc, mass_loc;
  PetscCall(VecGhostGetLocalForm(D_JKO_Dq, &D_JKO_Dq_loc));
  PetscCall(VecGhostGetLocalForm(rho_k1, &rho_k1_loc));
  PetscCall(VecGhostGetLocalForm(x_k1, &x_k1_loc));
  PetscCall(VecGhostGetLocalForm(x_k, &x_k_loc));
  PetscCall(VecGhostGetLocalForm(beta_k1, &beta_k1_loc));
  PetscCall(VecGhostGetLocalForm(mass, &mass_loc));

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
  for (int site_q = 0; site_q < n_sites; site_q++) {
    const double beta = beta_k1_ptr[site_q];
    const double m_q = mass_ptr[site_q];
    const double psi_q = psi_prime(rho_k1_ptr[site_q]);
    Eigen::Map<const Eigen::Vector3d> x_q(&x_k1_ptr[dim * site_q]);
    Eigen::Map<const Eigen::Vector3d> x_q_old(&x_k_ptr[dim * site_q]);
    const Eigen::Vector3d dx = x_q - x_q_old;

    const PetscInt size_Bq = particle_topology[site_q].size;
    const PetscInt *list_Bq = particle_topology[site_q].list;

    Eigen::Vector3d grad_interface = Eigen::Vector3d::Zero();
    Eigen::Vector3d grad_well = Eigen::Vector3d::Zero();
    for (PetscInt idx = 0; idx < size_Bq; idx++) {
      const PetscInt site_p = list_Bq[idx];
      Eigen::Map<const Eigen::Vector3d> x_p(&x_k1_ptr[dim * site_p]);
      const Eigen::Vector3d u = x_q - x_p;
      const double m_p = mass_ptr[site_p];
      grad_interface += m_p * grad_K(u, beta);
      grad_well +=
          m_p * (psi_q + psi_prime(rho_k1_ptr[site_p])) * grad_phi(u, beta);
    }

    Eigen::Vector3d barrier_force = Eigen::Vector3d::Zero();
    boundary_conditions.add_barrier_forces(barrier_force, x_q);

    const Eigen::Vector3d residual =
        (dx / Delta_t) * m_q + (epsilon * m_q) * grad_interface +
        (m_q / epsilon) * grad_well + barrier_force * m_q;

    for (unsigned int alpha = 0; alpha < dim; alpha++) {
      D_JKO_Dq_ptr[site_q * dim + alpha] = residual(alpha);
    }
  }

  PetscCall(VecRestoreArray(D_JKO_Dq_loc, &D_JKO_Dq_ptr));
  PetscCall(VecRestoreArrayRead(rho_k1_loc, &rho_k1_ptr));
  PetscCall(VecRestoreArrayRead(x_k1_loc, &x_k1_ptr));
  PetscCall(VecRestoreArrayRead(x_k_loc, &x_k_ptr));
  PetscCall(VecRestoreArrayRead(beta_k1_loc, &beta_k1_ptr));
  PetscCall(VecRestoreArrayRead(mass_loc, &mass_ptr));

  PetscCall(VecGhostRestoreLocalForm(D_JKO_Dq, &D_JKO_Dq_loc));
  PetscCall(VecGhostRestoreLocalForm(rho_k1, &rho_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(x_k1, &x_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(x_k, &x_k_loc));
  PetscCall(VecGhostRestoreLocalForm(beta_k1, &beta_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(mass, &mass_loc));

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/
