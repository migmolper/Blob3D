#!/bin/bash
#
# Mass injection into a sphere (Pandolfi, Stainier & Ortiz 2023, Sec. 5).
#
# Short injection so the schedule is visible. The executable itself defaults
# to Table 1 (R=1, M=200, kappa=1, T=120, T0=25, v=1, n=1000).
#
#   ./run.sh
#   ./run.sh -sphere_n 4000 -sphere_final_time 120
#
# Extra arguments are forwarded to the executable.

PETSC_VERSION="Release-3.22.1"
#PETSC_VERSION="Debug-3.22.1"

if [[ "$PETSC_VERSION" == "Release-3.22.1" ]]; then
  MPI_RUN=~/petsc/arch-darwin-c-release/bin/mpirun
else
  MPI_RUN=~/petsc/arch-darwin-c-debug/bin/mpirun
fi

export OMP_NUM_THREADS=10

MPI_P=8
MPI_GRID="2,2,2"
MESH_DIV="80,80,80"

mkdir -p outputs
if [ ! -x ./exe ]; then
  echo "./exe not found: build it first with ./configure.sh" >&2
  exit 1
fi

${MPI_RUN} -np ${MPI_P} ./exe \
  -sphere_n 40000 \
  -sphere_radius 2 \
  -sphere_steps 100000 \
  -sphere_mass 5000 \
  -sphere_kappa 1 \
  -sphere_cfl 0.01 \
  -sphere_output_every 100 \
  -sphere_penalty_factor 1 \
  -sphere_mpi_grid ${MPI_GRID} \
  -sphere_mesh_div ${MESH_DIV} \
  -minJKO_dx_tao_gatol 1.e-2 \
  -minJKO_dx_tao_gttol 1.e-6 \
  -minJKO_dx_tao_max_it 100 \
  -minJKO_dx_tao_type cg \
  -minJKO_dx_tao_cg_type prp \
  -minJKO_dx_tao_cg_eta 0.01 \
  -minJKO_dx_tao_max_funcs 1000 \
  -minJKO_dx_tao_monitor_globalization \
  -minJKO_dx_tao_converged_reason \
  "$@" 2>&1 | tee outputs/run-sphere.log

echo "------------------------------------"
echo "    THE SIMULATION HAS FINISHED     "
echo "------------------------------------"
