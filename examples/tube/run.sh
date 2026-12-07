#!/bin/bash
#
# Particle injection in a circular tube (Pandolfi, Romero & Ortiz 2025, Sec. 5.3)
#
# Usage:
#   ./run.sh                 # Neumann inlet / Neumann outlet (paper pipe example)
#   ./run.sh dirichlet       # Dirichlet inlet (rho_in = rho0) / Dirichlet outlet (rho_out = 0)
#   ./run.sh mixed           # Dirichlet inlet / Neumann outlet
#
# Extra PETSc options can be appended, e.g. ./run.sh neumann -tube_steps 200

PETSC_VERSION="Release-3.22.1"
##PETSC_VERSION="Debug-3.22.1"

if [[ "$PETSC_VERSION" == "Release-3.22.1" ]]; then
MPI_RUN=~/petsc/arch-darwin-c-release/bin/mpirun
else
MPI_RUN=~/petsc/arch-darwin-c-debug/bin/mpirun
fi

export OMP_NUM_THREADS=1

MPI_P=4
MPI_GRID="1,1,4"     # the tube is aligned with z: split along the axis
MESH_DIV="8,8,40"

# Time step and blob parameter. Leave empty to derive them from the particle
# spacing dx: DT = cfl dx^2 / kappa (Eq. 39), BETA = 1 / dx^2.
DT="0.001"
BETA="200"

EXTRA_OPTS=""
[ -n "$DT" ]   && EXTRA_OPTS="$EXTRA_OPTS -tube_dt $DT"
[ -n "$BETA" ] && EXTRA_OPTS="$EXTRA_OPTS -tube_beta $BETA"

MODE=${1:-neumann}
shift || true

case "$MODE" in
  neumann)
    BC_OPTS="-tube_inlet neumann -tube_outlet neumann -tube_flux_in 5000" ;;
  dirichlet)
    BC_OPTS="-tube_inlet dirichlet -tube_outlet dirichlet -tube_rho_out 0 -tube_fill 0" ;;
  mixed)
    BC_OPTS="-tube_inlet dirichlet -tube_outlet neumann -tube_flux_out 2000" ;;
  *)
    echo "Unknown mode '$MODE' (neumann | dirichlet | mixed)" >&2
    exit 1 ;;
esac

mkdir -p outputs
if [ ! -x ./exe ]; then
  echo "./exe not found: build it first with ./configure.sh" >&2
  exit 1
fi

${MPI_RUN} -np ${MPI_P} ./exe \
-tube_radius 0.5 \
-tube_length 2.0 \
-tube_outlet_radius 0.25 \
-tube_kappa 0.1 \
-tube_mass 1000 \
-tube_n_initial 10000 \
-tube_final_time 6.0 \
-tube_output_every 10 \
-tube_mpi_grid ${MPI_GRID} \
-tube_mesh_div ${MESH_DIV} \
${BC_OPTS} \
${EXTRA_OPTS} \
-minJKO_dx_tao_gatol 1.e-2 \
-minJKO_dx_tao_gttol 1.e-6 \
-minJKO_dx_tao_max_it 100 \
-minJKO_dx_tao_type cg \
-minJKO_dx_tao_cg_type prp \
-minJKO_dx_tao_cg_eta 0.01 \
-minJKO_dx_tao_monitor_globalization \
-minJKO_dx_tao_max_funcs 1000 \
-minJKO_dx_tao_converged_reason \
"$@" 2>&1 | tee outputs/run-${MODE}.log

echo "------------------------------------"
echo "    THE SIMULATION HAS FINISHED     "
echo "------------------------------------"
