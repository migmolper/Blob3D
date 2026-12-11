#!/bin/bash
#
# Ostwald ripening of Cahn-Hilliard drops (blob method, JKO scheme)
#
# Usage:
#   ./run.sh                 # two drops on a line, R = 5 and R = 3
#   ./run.sh line3           # three drops on a line, R = 5, 4 and 3
#   ./run.sh cluster         # 8 drops at random in a periodic cube, R in [2.5, 4.5]
#                            (no wall; needs >= 2 ranks in each direction of MPI_GRID)
#   ./run.sh test            # small and short: R = 3 and 2, 20 steps (checks the setup)
#
# Extra PETSc options are appended, e.g. ./run.sh pair -ripen_gap 10
#
# The gap between surfaces must be several interface widths l = 2 sqrt(2) eps
# (the code warns below 2 l + 2 a), or the drops coalesce instead of ripening.
# Ripening goes through the vapour and is much slower than coalescence.
#
# Ranks: MPI_P must equal the product of MPI_GRID. Each subdomain must be wider
# than twice the neighbor radius (5 a): the box grows to fit, so more ranks
# give more empty space:
#   MPI_P=12 MPI_GRID=3,2,2 ./run.sh cluster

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

BLOB_WIDTH="0.5"
EPSILON="0.8"
DT="0.1"
GAP="6.0"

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
-ripen_name ${NAME} \
-ripen_epsilon ${EPSILON} \
-ripen_blob_width ${BLOB_WIDTH} \
-ripen_mpi_grid ${MPI_GRID} \
-ripen_mesh_div ${MESH_DIV} \
-ripen_dt ${DT} \
-ripen_gap ${GAP} \
-ripen_steps 10000 \
-ripen_output_every 1 \
-ripen_energy_tol 1e-7 \
-ripen_energy_steps 5 \
-ripen_output_every 50 \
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
    run pair -ripen_layout line -ripen_radii 5,3 "$@" ;;
  line3)
    run line3 -ripen_layout line -ripen_radii 5,4,3 "$@" ;;
  cluster)
    run cluster -ripen_layout cluster -ripen_n_drops 20 \
      -ripen_radius_min 1.5 -ripen_radius_max 4.5 -ripen_seed 5489 "$@" ;;
  test)
    run test -ripen_layout line -ripen_radii 3,2 -ripen_steps 20 \
      -ripen_output_every 5 "$@" ;;
  *)
    echo "Unknown mode '$MODE' (pair | line3 | cluster | test)" >&2
    exit 1 ;;
esac

echo "------------------------------------"
echo "    THE SIMULATION HAS FINISHED     "
echo "------------------------------------"
