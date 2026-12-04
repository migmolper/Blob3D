/**
 * @file Potentials/Cell-Sorting.cpp
 * @author Miguel Molinos ([migmolper](https://github.com/migmolper))
 * @brief Two-species nonlocal Cahn-Hilliard blob method (cell sorting).
 * @version 0.1
 * @date 2026-12-03
 *
 * Implementation of the revised working notes, Sec. 6:
 *  - particle energy, eq. (14), plus the optional double well of Sec. 6.4,
 *  - product (fixed-label) Wasserstein JKO step, eq. (15),
 *  - exact gradient (Sec. 6.3), whose dt -> 0 limit is eq. (17).
 *
 * Exact gradient used below (i = sp(u), j = sp(b)):
 *   dE/dz_u = m_u SUM_b m_b [ Q_ij (grad_phi_{delta_b} + grad_phi_{delta_u})/2
 *                             - A_ij/sigma^2 grad_omega_sigma ](z_u - z_b)
 *           + (e_i/eps_i) m_u SUM_{b in i} m_b [ psi'(s_u) grad_phi_{delta_b}
 *                                              + psi'(s_b) grad_phi_{delta_u} ]
 * For a uniform blob width the first line is m_u SUM_b m_b grad U_ij.
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "Potentials/Cahn-Hilliard.hpp"

#include "petscsys.h"
#include "petscvec.h"
#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef USE_OPENMP
#include <omp.h>
#endif
#include "Macros.hpp"
#include "Potentials/Blob-Kernels.hpp"
#include "Simulation.hpp"
#include <cmath>

using namespace blob_kernels;

/************************************************************************/

CahnHilliardEquations::CahnHilliardEquations(const CellSortingParameters &p)
    : params(p)
{

  A_ << p.kappa, p.alpha, //
      p.alpha, 1.0;

  Gamma_ << p.gamma - p.nu, p.beta_c - p.nu, //
      p.beta_c - p.nu, 1.0 - p.nu;

  const PetscScalar s2 = p.sigma * p.sigma;
  Q_ = A_ / s2 - Gamma_;

  dw_coeff_[0] = (p.varepsilon_A > 0.0) ? 1.0 / p.varepsilon_A : 0.0;
  dw_coeff_[1] = (p.varepsilon_B > 0.0) ? 1.0 / p.varepsilon_B : 0.0;
}

/************************************************************************/

PetscErrorCode CahnHilliardEquations::set_species(const PetscInt *type_ptr,
                                                  PetscInt n_sites_ghosted)
{
  PetscFunctionBeginUser;

  if (type_ptr == nullptr)
  {
    species_.clear();
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  species_.resize(n_sites_ghosted);
  for (PetscInt i = 0; i < n_sites_ghosted; i++)
  {
    if (type_ptr[i] == params.type_A)
    {
      species_[i] = 0;
    }
    else if (type_ptr[i] == params.type_B)
    {
      species_[i] = 1;
    }
    else
    {
      species_.clear();
      SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE,
              "Cell sorting: particle %" PetscInt_FMT " has type %" PetscInt_FMT
              ", which is neither type_A = %" PetscInt_FMT
              " nor type_B = %" PetscInt_FMT,
              i, type_ptr[i], params.type_A, params.type_B);
    }
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/

PetscErrorCode CahnHilliardEquations::begin_JKO(Simulation &simulation)
{
  PetscFunctionBeginUser;

  DM swarm = simulation.dm();
  const PetscInt n_sites_local = simulation.n_sites_local();

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Bind the species of owned and ghost particles
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  PetscInt n_sites_ghosted;
  PetscCall(DMSwarmGetLocalSize(swarm, &n_sites_ghosted));
  PetscCall(DMSwarmGetField(swarm, "type", NULL, NULL,
                            (void **)&type_field_ptr_));
  PetscCall(set_species(type_field_ptr_, n_sites_ghosted));

  if (parameters_checked_)
  {
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  parameters_checked_ = true;

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    One-time parameter checks (notes Lemmas 3, 4 and Sec. 6.4)
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  if (!(params.sigma > 0.0))
  {
    SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
            "Cell sorting: sigma must be > 0 (got %g)", (double)params.sigma);
  }
  if (params.type_A == params.type_B)
  {
    SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
            "Cell sorting: type_A and type_B must differ");
  }

  PetscScalar *beta_ptr;
  PetscCall(DMSwarmGetField(swarm, "beta", NULL, NULL, (void **)&beta_ptr));
  PetscReal minmax_loc[2] = {PETSC_MAX_REAL, PETSC_MAX_REAL};
  PetscInt count_loc[2] = {0, 0};
  for (PetscInt i = 0; i < n_sites_local; i++)
  {
    minmax_loc[0] = PetscMin(minmax_loc[0], beta_ptr[i]);
    minmax_loc[1] = PetscMin(minmax_loc[1], -beta_ptr[i]);
    count_loc[species_[i]]++;
  }
  PetscCall(DMSwarmRestoreField(swarm, "beta", NULL, NULL, (void **)&beta_ptr));
  PetscReal minmax[2];
  PetscInt count[2];
  PetscCall(MPIU_Allreduce(minmax_loc, minmax, 2, MPIU_REAL, MPI_MIN,
                           PETSC_COMM_WORLD));
  PetscCall(MPIU_Allreduce(count_loc, count, 2, MPIU_INT, MPI_SUM,
                           PETSC_COMM_WORLD));
  const PetscReal beta_min = minmax[0];
  const PetscReal beta_max = -minmax[1];

  if (!(beta_min > 0.0))
  {
    SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
            "Cell sorting: the blob parameter beta must be > 0");
  }

  const PetscReal sigma = params.sigma;
  const PetscReal delta_max = delta_from_beta(beta_min);
  const PetscReal r_cutoff = (simulation.neighbor_cutoff() > 0.0)
                                 ? simulation.neighbor_cutoff()
                                 : 1.0 / PetscSqrtReal(beta_max);

  PetscCall(PetscPrintf(
      PETSC_COMM_WORLD,
      "Cell sorting (two-species blob): N_A = %" PetscInt_FMT
      ", N_B = %" PetscInt_FMT ", sigma = %g, delta in [%g, %g]\n"
      "  A = [%g %g; %g %g], Gamma = [%g %g; %g %g], Q = [%g %g; %g %g]\n",
      count[0], count[1], (double)sigma, (double)delta_from_beta(beta_max),
      (double)delta_max, (double)A_(0, 0), (double)A_(0, 1), (double)A_(1, 0),
      (double)A_(1, 1), (double)Gamma_(0, 0), (double)Gamma_(0, 1),
      (double)Gamma_(1, 0), (double)Gamma_(1, 1), (double)Q_(0, 0),
      (double)Q_(0, 1), (double)Q_(1, 0), (double)Q_(1, 1)));

  if (beta_max > beta_min * (1.0 + 1.0e-12))
  {
    PetscCall(PetscPrintf(
        PETSC_COMM_WORLD,
        "WARNING Cell sorting: non-uniform blob width. The method assumes the "
        "same fixed delta for both species (Sec. 6.4) and symmetric neighbour "
        "lists.\n"));
  }

  //! Lemma 3: strong cross-diffusion is excluded
  if (params.kappa <= params.alpha * params.alpha)
  {
    PetscCall(PetscPrintf(
        PETSC_COMM_WORLD,
        "WARNING Cell sorting: kappa = %g <= alpha^2 = %g (strong "
        "cross-diffusion, excluded in [1, Remark 1.2]).\n",
        (double)params.kappa, (double)(params.alpha * params.alpha)));
  }

  //! Lemma 3 (+ Sec. 6.4 double well): Q - diag(e_i/(4 eps_i)) > 0
  Eigen::Matrix2d Q_dw = Q_;
  Q_dw(0, 0) -= 0.25 * dw_coeff_[0];
  Q_dw(1, 1) -= 0.25 * dw_coeff_[1];
  if (!(Q_dw(0, 0) > 0.0 && Q_dw.determinant() > 0.0))
  {
    PetscCall(PetscPrintf(
        PETSC_COMM_WORLD,
        "WARNING Cell sorting: Q_sigma - diag(e/(4 eps)) is not positive "
        "definite (Lemma 3). The local part is not convex and the short-range "
        "blob interaction is not repulsive; decrease sigma.\n"));
  }

  //! Lemma 2/4: phi_delta - omega_sigma positive and phi_delta ~ delta_0
  if (delta_max > PetscSqrtReal(2.0) * sigma)
  {
    PetscCall(PetscPrintf(
        PETSC_COMM_WORLD,
        "WARNING Cell sorting: delta = %g > sqrt(2) sigma = %g (scales should "
        "satisfy h << delta <~ sqrt(2) sigma).\n",
        (double)delta_max, (double)(PetscSqrtReal(2.0) * sigma)));
  }

  //! Kernel truncation by the neighbour list (cutoff = 1/sqrt(beta))
  const PetscReal kernel_range =
      3.0 * PetscMax(delta_max, PetscSqrtReal(2.0) * sigma);
  if (r_cutoff < kernel_range)
  {
    PetscCall(PetscPrintf(
        PETSC_COMM_WORLD,
        "WARNING Cell sorting: the neighbour cutoff %g is shorter than "
        "3 max(delta, sqrt(2) sigma) = %g. The kernels are truncated and the "
        "discrete energy is discontinuous at the cutoff (see "
        "Simulation::set_neighbor_cutoff).\n",
        (double)r_cutoff, (double)kernel_range));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/

PetscErrorCode CahnHilliardEquations::end_JKO(Simulation &simulation)
{
  PetscFunctionBeginUser;

  DM swarm = simulation.dm();

  species_.clear();
  if (type_field_ptr_ != nullptr)
  {
    PetscCall(DMSwarmRestoreField(swarm, "type", NULL, NULL,
                                  (void **)&type_field_ptr_));
    type_field_ptr_ = nullptr;
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/

PetscErrorCode CahnHilliardEquations::evaluate_meassure_JKO(
    Vec rho_k1, const Vec x_k1, const Vec beta_k1, const Vec mass,
    const ParticleTopology *particle_topology)
{

  PetscFunctionBeginUser;

  unsigned int dim = NumberDimensions;

  PetscInt n_dof;
  PetscCall(VecGetLocalSize(x_k1, &n_dof));
  PetscInt n_sites = n_dof / dim;

  PetscCheck(!species_.empty() || n_sites == 0, PETSC_COMM_SELF,
             PETSC_ERR_ORDER,
             "Cell sorting: species not bound (call begin_JKO/set_species)");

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

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   Same-species mollified density s_a = SUM_{b in sp(a)} m_b phi_delta(z_a-z_b)
    - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
#pragma omp parallel for schedule(runtime)
  for (int site_a = 0; site_a < n_sites; site_a++)
  {

    const int i = species(site_a);
    PetscScalar s_a = 0.0;
    Eigen::Map<const Eigen::Vector3d> z_a(&x_k1_ptr[dim * site_a]);

    const PetscInt size_Ba = particle_topology[site_a].size;
    const PetscInt *list_Ba = particle_topology[site_a].list;

    for (PetscInt idx_b = 0; idx_b < size_Ba; idx_b++)
    {
      const PetscInt site_b = list_Ba[idx_b];
      if (species(site_b) != i)
      {
        continue;
      }
      Eigen::Map<const Eigen::Vector3d> z_b(&x_k1_ptr[dim * site_b]);
      s_a += mass_ptr[site_b] * phi(z_a - z_b, beta_k1_ptr[site_b]);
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
    const Vec mass, const ParticleTopology *particle_topology)
{

  PetscFunctionBeginUser;
  (void)beta_k; //! Fixed blob width

  unsigned int dim = NumberDimensions;

  PetscInt n_dof;
  PetscCall(VecGetLocalSize(x_k1, &n_dof));
  PetscInt n_sites = n_dof / dim;

  PetscCheck(!species_.empty() || n_sites == 0, PETSC_COMM_SELF,
             PETSC_ERR_ORDER,
             "Cell sorting: species not bound (call begin_JKO/set_species)");

  Vec rho_k1_loc, x_k1_loc, x_k_loc, beta_k1_loc, mass_loc;
  PetscCall(VecGhostGetLocalForm(rho_k1, &rho_k1_loc));
  PetscCall(VecGhostGetLocalForm(x_k1, &x_k1_loc));
  PetscCall(VecGhostGetLocalForm(x_k, &x_k_loc));
  PetscCall(VecGhostGetLocalForm(beta_k1, &beta_k1_loc));
  PetscCall(VecGhostGetLocalForm(mass, &mass_loc));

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
   JKO functional (notes eq. 15):
     1/(2 dt) SUM_a m_a |z_a - z_a^k|^2
     + 1/2 SUM_a SUM_b m_a m_b [Q_ij phi_{delta_b} - A_ij/sigma^2 omega](z_a-z_b)
     + SUM_a (e_i/eps_i) m_a psi(s_a)
    - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  const PetscScalar inv_s2 = 1.0 / (params.sigma * params.sigma);
  const PetscScalar sigma = params.sigma;
  const Eigen::Matrix2d Q = Q_;
  const Eigen::Matrix2d A = A_;
  const PetscScalar dw0 = dw_coeff_[0], dw1 = dw_coeff_[1];
  double JKO_local = 0.0;

#pragma omp parallel for reduction(+ : JKO_local) schedule(runtime)
  for (int site_a = 0; site_a < n_sites; site_a++)
  {

    const int i = species(site_a);
    const PetscScalar m_a = mass_ptr[site_a];
    Eigen::Map<const Eigen::Vector3d> z_a(&x_k1_ptr[dim * site_a]);
    Eigen::Map<const Eigen::Vector3d> z_a_k(&x_k_ptr[dim * site_a]);

    //! Proximal term
    const PetscScalar W2_a = (z_a - z_a_k).squaredNorm();

    //! Pair interactions SUM_b m_b U_ij(z_a - z_b)
    PetscScalar U_a = 0.0;
    const PetscInt size_Ba = particle_topology[site_a].size;
    const PetscInt *list_Ba = particle_topology[site_a].list;
    for (PetscInt idx_b = 0; idx_b < size_Ba; idx_b++)
    {
      const PetscInt site_b = list_Ba[idx_b];
      const int j = species(site_b);
      Eigen::Map<const Eigen::Vector3d> z_b(&x_k1_ptr[dim * site_b]);
      const Eigen::Vector3d u = z_a - z_b;
      U_a += mass_ptr[site_b] * (Q(i, j) * phi(u, beta_k1_ptr[site_b]) -
                                 A(i, j) * inv_s2 * omega(u, sigma));
    }

    //! Optional double well of species i
    const PetscScalar dw_i = (i == 0) ? dw0 : dw1;
    const PetscScalar E_dw_a = dw_i * psi(rho_k1_ptr[site_a]);

    JKO_local += m_a * ((0.5 / Delta_t) * W2_a + 0.5 * U_a + E_dw_a);
  }

  PetscCall(MPIU_Allreduce(&JKO_local, JKO_system, 1, MPI_DOUBLE, MPI_SUM,
                           MPI_COMM_WORLD));

  PetscCall(VecRestoreArrayRead(rho_k1_loc, &rho_k1_ptr));
  PetscCall(VecRestoreArrayRead(x_k1_loc, &x_k1_ptr));
  PetscCall(VecRestoreArrayRead(x_k_loc, &x_k_ptr));
  PetscCall(VecRestoreArrayRead(beta_k1_loc, &beta_k1_ptr));
  PetscCall(VecRestoreArrayRead(mass_loc, &mass_ptr));

  PetscCall(VecGhostRestoreLocalForm(rho_k1, &rho_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(x_k1, &x_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(x_k, &x_k_loc));
  PetscCall(VecGhostRestoreLocalForm(beta_k1, &beta_k1_loc));
  PetscCall(VecGhostRestoreLocalForm(mass, &mass_loc));

  if (PetscIsNanReal(*JKO_system) == PETSC_TRUE)
  {
    SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_FP,
            "Cell sorting: the JKO functional takes a NaN value");
  }
  if (PetscIsInfReal(*JKO_system) == PETSC_TRUE)
  {
    SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_FP,
            "Cell sorting: the JKO functional takes an infinite value");
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

/************************************************************************/

PetscErrorCode CahnHilliardEquations::evaluate_D_JKO_Dq(
    Vec D_JKO_Dq, PetscScalar Delta_t, const Vec rho_k1, const Vec x_k1,
    const Vec x_k, const Vec beta_k1, const Vec mass,
    const ParticleTopology *particle_topology)
{
  PetscFunctionBeginUser;

  unsigned int dim = NumberDimensions;

  PetscInt n_dof;
  PetscCall(VecGetLocalSize(x_k1, &n_dof));
  PetscInt n_sites = n_dof / dim;

  PetscCheck(!species_.empty() || n_sites == 0, PETSC_COMM_SELF,
             PETSC_ERR_ORDER,
             "Cell sorting: species not bound (call begin_JKO/set_species)");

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

  const PetscScalar inv_s2 = 1.0 / (params.sigma * params.sigma);
  const PetscScalar sigma = params.sigma;
  const Eigen::Matrix2d Q = Q_;
  const Eigen::Matrix2d A = A_;
  const PetscScalar dw0 = dw_coeff_[0], dw1 = dw_coeff_[1];

#pragma omp parallel for schedule(runtime)
  for (int site_u = 0; site_u < n_sites; site_u++)
  {

    const int i = species(site_u);
    const PetscScalar m_u = mass_ptr[site_u];
    const PetscScalar beta_u = beta_k1_ptr[site_u];
    const PetscScalar dw_i = (i == 0) ? dw0 : dw1;
    const PetscScalar psi_prime_u = psi_prime(rho_k1_ptr[site_u]);

    Eigen::Map<const Eigen::Vector3d> z_u(&x_k1_ptr[dim * site_u]);
    Eigen::Map<const Eigen::Vector3d> z_u_k(&x_k_ptr[dim * site_u]);

    Eigen::Vector3d D_E_Dz_u = Eigen::Vector3d::Zero();

    const PetscInt size_Bu = particle_topology[site_u].size;
    const PetscInt *list_Bu = particle_topology[site_u].list;

    for (PetscInt idx_b = 0; idx_b < size_Bu; idx_b++)
    {

      const PetscInt site_b = list_Bu[idx_b];
      if (site_b == site_u)
      {
        continue;
      }

      const int j = species(site_b);
      const PetscScalar m_b = mass_ptr[site_b];
      const PetscScalar beta_b = beta_k1_ptr[site_b];
      Eigen::Map<const Eigen::Vector3d> z_b(&x_k1_ptr[dim * site_b]);
      const Eigen::Vector3d u = z_u - z_b;

      const Eigen::Vector3d gphi_b = grad_phi(u, beta_b);
      const Eigen::Vector3d gphi_u = grad_phi(u, beta_u);

      //! Pair interaction: Q_ij (phi part, symmetrised) - A_ij/sigma^2 omega
      D_E_Dz_u += m_b * (0.5 * Q(i, j) * (gphi_b + gphi_u) -
                         A(i, j) * inv_s2 * grad_omega(u, sigma));

      //! Optional double well (same species only)
      if (dw_i != 0.0 && j == i)
      {
        D_E_Dz_u += (dw_i * m_b) * (psi_prime_u * gphi_b +
                                    psi_prime(rho_k1_ptr[site_b]) * gphi_u);
      }
    }

    const Eigen::Vector3d D_JKO_Dz_u =
        m_u * ((z_u - z_u_k) / Delta_t + D_E_Dz_u);

    for (PetscInt alpha = 0; alpha < dim; alpha++)
    {
      D_JKO_Dq_ptr[site_u * dim + alpha] = D_JKO_Dz_u(alpha);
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
