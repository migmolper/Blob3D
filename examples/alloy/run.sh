#!/bin/bash

PETSC_VERSION="Release-3.22.1"
##PETSC_VERSION="Debug-3.22.1"

if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    LOCAL_HOST_NAME=$HOSTNAME
elif [[ "$OSTYPE" == "darwin"* ]]; then
    LOCAL_HOST_NAME="$(scutil --get LocalHostName)"
else
    echo "Failure: Unsuported OS" >&2
    exit 1
fi

echo We are in $LOCAL_HOST_NAME

## Configure environments
if [[ "$PETSC_VERSION" == "Release-3.22.1" ]]; then
MPI_RUN=~/petsc/arch-darwin-c-release/bin/mpirun
else
MPI_RUN=~/petsc/arch-darwin-c-debug/bin/mpirun
fi

export OMP_NUM_THREADS=2

# Periodic DMDA needs at least 2 ranks per periodic axis, and each subdomain
# must be wider than 2 * CUTOFF (Create-Mesh.cpp):
#   L / SIZE_MPI - L / NDIV >= 2 * CUTOFF.
MPI_P=8
SIZE_MPI_X=2
SIZE_MPI_Y=2
SIZE_MPI_Z=2

## Geometry: box [0, L]^3, lattice spacing h, mixed species (A = 1, B = 2)
L=16.0
h=0.5
FRACTION_A=0.5
NDIV=32

## Model (notes Sec. 6). Lemma 3 requires kappa > alpha^2 and
## sigma^2 < min(kappa/gamma, 1), a - b sigma^2 + c sigma^4 > 0 with
## a = kappa - alpha^2, b = kappa + gamma - 2 alpha beta_c, c = gamma - beta_c^2.
## gamma, 1 > beta_c: self-adhesion stronger than cross-adhesion -> sorting.
KAPPA=2.0
ALPHA=0.5
GAMMA=1.5
BETA_C=0.5
NU=0.0
SIGMA=0.8

## Scales: h << delta <~ sqrt(2) sigma; cutoff ~ 3 max(delta, sqrt(2) sigma)
DELTA=1.0
CUTOFF=3.4

NUMBER_STEPS=50
Delta_t=1
## m_p = rho_mean * h^3 (rho_mean = 0.5 in total)
m_p=$(python3 -c "print(0.5*${h}**3)")

mkdir -p inputs outputs
## Always regenerate so the input matches L, h and FRACTION_A
python3 generate-input.py ${L} ${h} ${FRACTION_A} 1 > inputs/alloy.dump

${MPI_RUN} -np ${MPI_P} ./exe \
${SIZE_MPI_X} ${SIZE_MPI_Y} ${SIZE_MPI_Z} ${NUMBER_STEPS} \
${KAPPA} ${ALPHA} ${GAMMA} ${BETA_C} ${NU} ${SIGMA} \
${DELTA} ${CUTOFF} ${Delta_t} ${m_p} ${NDIV} \
-minJKO_dx_tao_gatol 1.e-6 \
-minJKO_dx_tao_grtol 1.e-10 \
-minJKO_dx_tao_gttol 1.e-6 \
-minJKO_dx_tao_max_it 100 \
-minJKO_dx_tao_type cg \
-minJKO_dx_tao_cg_type prp \
-minJKO_dx_tao_max_funcs 1000 \
-minJKO_dx_tao_converged_reason

echo "------------------------------------"
echo "    THE SIMULATION HAS FINISHED     "
echo "------------------------------------"
