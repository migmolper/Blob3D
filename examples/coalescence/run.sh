#!/bin/bash
#
# Coalescence of two Cahn-Hilliard drops (blob method, JKO scheme)
#
# Usage:
#   ./run.sh                 # two equal drops, R = 6, gap 1, epsilon = 0.8
#   ./run.sh unequal         # R = 6 and R = 4: the small drop is absorbed
#   ./run.sh test            # small and short: R = 3, 20 steps (checks the setup)
#
# Extra PETSc options are appended, e.g. ./run.sh pair -pair_epsilon 1.0
#
# Ranks: MPI_P must equal the product of MPI_GRID. Each subdomain must be wider
# than twice the neighbor radius (5 a): the box grows to fit, so more ranks
# give more empty space. On a Mac Studio (M2/M3 Ultra) 8 ranks fit the default
# pair; with 12 performance cores or more, MPI_P=12 MPI_GRID=3,2,2 also works:
#   MPI_P=12 MPI_GRID=3,2,2 ./run.sh

PETSC_VERSION="Release-3.22.1"
##PETSC_VERSION="Debug-3.22.1"

if [[ "$PETSC_VERSION" == "Release-3.22.1" ]]; then
MPI_RUN=~/petsc/arch-darwin-c-release/bin/mpirun
else
MPI_RUN=~/petsc/arch-darwin-c-debug/bin/mpirun
fi

export OMP_NUM_THREADS=1

MPI_P=${MPI_P:-8}
MPI_GRID=${MPI_GRID:-"2,2,2"}
MESH_DIV="40,40,40"

BLOB_WIDTH="1.0"
EPSILON="0.99"

MODE=${1:-pair}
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
-pair_name ${NAME} \
-pair_epsilon ${EPSILON} \
-pair_blob_width ${BLOB_WIDTH} \
-pair_mpi_grid ${MPI_GRID} \
-pair_mesh_div ${MESH_DIV} \
-pair_output_every 100 \
-pair_dt 0.1 \
-pair_steps 30000 \
-pair_gap 2.0 \
-pair_blob_width 0.5 \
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
  pair)
    run pair -pair_radius1 6 -pair_gap 1 "$@" ;;
  unequal)
    run unequal -pair_radius1 6 -pair_radius2 4 -pair_gap 1 "$@" ;;
  test)
    run test -pair_radius1 3 -pair_gap 1 -pair_steps 20 -pair_output_every 5 "$@" ;;
  *)
    echo "Unknown mode '$MODE' (pair | unequal | test)" >&2
    exit 1 ;;
esac

echo "------------------------------------"
echo "    THE SIMULATION HAS FINISHED     "
echo "------------------------------------"
