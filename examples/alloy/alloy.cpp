/**
 * @file alloy.cpp
 * @author Miguel Molinos (migmolper)
 * @brief Two-species nonlocal Cahn-Hilliard blob example.
 * @version 0.1
 * @date 2026-12-03
 *
 * Random mixed initial configuration of species A (type 1) and B (type 2) in
 * a periodic box, evolved with the JKO scheme of the revised working notes,
 * Sec. 6. With gamma, 1 > beta_c (self-adhesion stronger than
 * cross-adhesion) the populations sort.
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "Blobs/Blobs.hpp"
#include "Blobs/IO/dump-inputs.hpp"
#include "Blobs/IO/vtk-outputs.hpp"
#include "Blobs/Neighbors.hpp"
#include "Macros.hpp"
#include "Potentials/Cahn-Hilliard.hpp"
#include "Solvers/Mass-Transport-JKO-TAO.hpp"
#include "Variables.hpp"
#include "alloy.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <iostream>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

extern int size_MPI;
extern int rank_MPI;

extern PetscInt ndiv_mesh_X;
extern PetscInt ndiv_mesh_Y;
extern PetscInt ndiv_mesh_Z;

extern PetscInt size_MPI_X;
extern PetscInt size_MPI_Y;
extern PetscInt size_MPI_Z;

//! Set help message
const char help[] = "BLOB3D two-species alloy example";

/********************************************************************************/

int main(int argc, char **argv) {

  const char OutputFolder[MAXC] = "outputs";
  char SimulationFile[MAXC] = "inputs/alloy.dump";
  char OutputFile[MAXC];

/* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
  HPC libs
  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
#if USE_MPI
  MPI_Init(&argc, &argv);
  MPI_Comm_size(MPI_COMM_WORLD, &size_MPI);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank_MPI);
#endif

  PetscFunctionBeginUser;
#ifdef USE_SLEPC
  SlepcInitialize(&argc, &argv, (char *)0, help);
#else
  PetscInitialize(&argc, &argv, 0, help);
#endif

  if (argc < 16) {
    PetscCall(PetscPrintf(
        PETSC_COMM_WORLD,
        "Usage: exe NX NY NZ steps kappa alpha gamma beta_c nu sigma delta "
        "cutoff Delta_t m_p ndiv [TAO options]\n"));
    PetscFinalize();
    return 1;
  }

  size_MPI_X = atoi(argv[1]);
  size_MPI_Y = atoi(argv[2]);
  size_MPI_Z = atoi(argv[3]);
  PetscInt NumberSteps = atoi(argv[4]);

  CellSortingParameters params;
  params.kappa = atof(argv[5]);
  params.alpha = atof(argv[6]);
  params.gamma = atof(argv[7]);
  params.beta_c = atof(argv[8]);
  params.nu = atof(argv[9]);
  params.sigma = atof(argv[10]);
  params.type_A = 1;
  params.type_B = 2;

  //! Blob width delta (std. dev. of phi_delta), beta = 1/(2 delta^2)
  PetscScalar delta = atof(argv[11]);
  PetscScalar beta_value = 1.0 / (2.0 * delta * delta);

  //! Neighbour cutoff = ghost buffer width (~3 max(delta, sqrt(2) sigma))
  PetscScalar cutoff = atof(argv[12]);

  PetscScalar Delta_t = atof(argv[13]);
  PetscScalar m_p = atof(argv[14]);

  ndiv_mesh_X = atoi(argv[15]);
  ndiv_mesh_Y = ndiv_mesh_X;
  ndiv_mesh_Z = ndiv_mesh_X;

  PetscCall(PetscPrintf(
      PETSC_COMM_WORLD,
      "MPI divisions: %i %i %i | steps: %i\n"
      "kappa = %g, alpha = %g, gamma = %g, beta_c = %g, nu = %g, sigma = %g\n"
      "delta = %g (beta = %g), cutoff = %g, Delta_t = %g, m_p = %g\n",
      size_MPI_X, size_MPI_Y, size_MPI_Z, NumberSteps, params.kappa,
      params.alpha, params.gamma, params.beta_c, params.nu, params.sigma,
      delta, beta_value, cutoff, Delta_t, m_p));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
      Read information from dump file
    - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  dump_file Simulation_dump_data = DMSwarmBlobsReadDump(SimulationFile);

  Simulation simulation;
  PetscCall(simulation.initialize(Simulation_dump_data,
                                  BackgroundMeshType::DMDA_mesh, cutoff));

  DMSwarmBlobsFreeDump(&Simulation_dump_data);

  PetscCall(DMView(simulation.dm(), PETSC_VIEWER_STDOUT_WORLD));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
    Set beta (fixed blob width), mass and momentum
    - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  Vec beta;
  PetscCall(DMSwarmCreateGlobalVectorFromField(simulation.dm(), "beta", &beta));
  PetscCall(VecSet(beta, beta_value));
  PetscCall(
      DMSwarmDestroyGlobalVectorFromField(simulation.dm(), "beta", &beta));

  Vec mass;
  PetscCall(DMSwarmCreateGlobalVectorFromField(simulation.dm(), "mass", &mass));
  PetscCall(VecSet(mass, m_p));
  PetscCall(
      DMSwarmDestroyGlobalVectorFromField(simulation.dm(), "mass", &mass));

  Vec P;
  PetscCall(DMSwarmCreateGlobalVectorFromField(simulation.dm(), "mean-p", &P));
  PetscCall(VecSet(P, 0.0));
  PetscCall(DMSwarmDestroyGlobalVectorFromField(simulation.dm(), "mean-p", &P));

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
   Ghost blobs and neighbours: the nonlocal kernel omega_sigma needs a
   neighbour radius longer than the default 1/sqrt(beta)
    - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - */
  simulation.set_neighbor_cutoff(cutoff);
  PetscCall(simulation.generate_topology(cutoff));

  CahnHilliardEquations system_equations(params);
  BC_None boundary_conditions;

  snprintf(OutputFile, MAXC, "%s/alloy-%i.vtp", OutputFolder, 0);
  PetscCall(DMSwarmBlobsViewVtk(simulation, OutputFile));

  for (PetscInt i = 1; i < NumberSteps; i++) {

    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Step %" PetscInt_FMT "\n", i));

    PetscCall(Mass_Trasport_Advection_Diffusion(
        Delta_t, simulation, system_equations, boundary_conditions, cutoff));

    PetscCall(simulation.regenerate_topology(cutoff));

    snprintf(OutputFile, MAXC, "%s/alloy-%i.vtp", OutputFolder, i);
    PetscCall(DMSwarmBlobsViewVtk(simulation, OutputFile));
  }

  PetscCall(simulation.destroy_topology());

#ifdef USE_SLEPC
  SlepcFinalize();
#else
  PetscFinalize();
#endif

#ifdef USE_MPI
  MPI_Finalize();
#endif
}

/********************************************************************************/
