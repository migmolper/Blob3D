#!/bin/bash
#
# Equilibrium interface of the Cahn-Hilliard blob method
#
# Usage:
#   ./run.sh                 # 3D drop, epsilon = 0.7
#   ./run.sh scaling         # 3D drop for several epsilon, interface width vs epsilon
#   ./run.sh cylinder        # 2D drop, epsilon = 0.7
#   ./run.sh slab            # 1D profile, epsilon = 0.7
#
# Extra PETSc options can be appended, e.g. ./run.sh sphere -drop_epsilon 1.0

PETSC_VERSION="Release-3.22.1"
##PETSC_VERSION="Debug-3.22.1"

if [[ "$PETSC_VERSION" == "Release-3.22.1" ]]; then
MPI_RUN=~/petsc/arch-darwin-c-release/bin/mpirun
else
MPI_RUN=~/petsc/arch-darwin-c-debug/bin/mpirun
fi

export OMP_NUM_THREADS=1

# Periodic directions (y, z for the slab, z for the cylinder) need 2 ranks
MPI_P=8
MPI_GRID="2,2,2"
MESH_DIV="40,40,40"

# Blob width a = beta^{-1/2}. It stays fixed when epsilon changes: scaling
# a and dx with epsilon would only rescale the same discrete problem.
BLOB_WIDTH="1.0"
# Larger epsilon: the drop of radius 8 dissolves in the container (wall at 12)
EPSILONS="0.85 0.9"

EPSILON_DEFAULT="0.99"

# The jitter breaks the cubic symmetry of the initial lattice
SPHERE_OPTS="-drop_geometry sphere -drop_size 8 -drop_jitter 0.1"

MODE=${1:-sphere}
shift || true

mkdir -p outputs
if [ ! -x ./exe ]; then
  echo "./exe not found: build it first with ./configure.sh" >&2
  exit 1
fi

run() { # run <name> <options>
local NAME=$1
shift
${MPI_RUN} -np ${MPI_P} ./exe \
-drop_name ${NAME} \
-drop_blob_width ${BLOB_WIDTH} \
-drop_mpi_grid ${MPI_GRID} \
-drop_mesh_div ${MESH_DIV} \
-drop_dt 1 \
-drop_steps 800 \
-drop_output_every 10 \
-minJKO_dx_tao_type lmvm \
-minJKO_dx_tao_gatol 1.e-5 \
-minJKO_dx_tao_grtol 0 \
-minJKO_dx_tao_gttol 0 \
-minJKO_dx_tao_max_it 200 \
-minJKO_dx_tao_max_funcs 1000 \
-minJKO_dx_tao_monitor_globalization \
"$@" 2>&1 | tee outputs/run-${NAME}.log
}

case "$MODE" in
  sphere)
    run sphere ${SPHERE_OPTS} -drop_epsilon ${EPSILON_DEFAULT} "$@" ;;
  slab)
    run slab -drop_geometry slab -drop_epsilon ${EPSILON_DEFAULT} -drop_size 6 "$@" ;;
  cylinder)
    run cylinder -drop_geometry cylinder -drop_epsilon ${EPSILON_DEFAULT} -drop_size 6 "$@" ;;
  scaling)
    for EPS in ${EPSILONS}; do
      run sphere-eps-${EPS} ${SPHERE_OPTS} -drop_epsilon ${EPS} "$@"
    done ;;
  *)
    echo "Unknown mode '$MODE' (sphere | scaling | cylinder | slab)" >&2
    exit 1 ;;
esac

echo "------------------------------------"
echo "    THE SIMULATION HAS FINISHED     "
echo "------------------------------------"
