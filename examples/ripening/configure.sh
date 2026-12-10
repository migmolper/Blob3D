#!/bin/bash
#
# Build the Ostwald ripening example (./exe) against an installed Blob3D library.
# Install the library first, from the repository root: ./configure.sh

PETSC_VERSION="Release-3.22.1"
#PETSC_VERSION="Debug-3.22.1"

export PETSC_DIR=$HOME/petsc
if [[ "$PETSC_VERSION" == "Release-3.22.1" ]]; then
  export PETSC_ARCH=arch-darwin-c-release
else
  export PETSC_ARCH=arch-darwin-c-debug
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BRANCH="$(git -C "${ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
BRANCH_SAFE="${BRANCH//\//-}"
if [[ -z "${BLOB3D_DIR}" ]]; then
  export BLOB3D_DIR="${ROOT}/build/blob3D-arch-${BRANCH_SAFE}"
fi

export PKG_CONFIG_PATH=$PETSC_DIR/$PETSC_ARCH/lib/pkgconfig:${BLOB3D_DIR}/lib/pkgconfig
export EIGEN_DIR=$HOME/eigen
export VTK_DIR=/usr/local/lib/cmake/vtk-9.6/
export OpenMP_ROOT=$(brew --prefix)/opt/libomp
export CMAKE_PREFIX_PATH="${BLOB3D_DIR}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
CXX_COMPILER=$PETSC_DIR/$PETSC_ARCH/bin/mpicxx

if ! command -v ${CXX_COMPILER} &> /dev/null; then
  echo "MPI compiler not found: ${CXX_COMPILER}" >&2
  exit 1
fi
if ! command -v cmake &> /dev/null; then
  echo "cmake could not be found" >&2
  exit 1
fi

if [[ ! -f "${BLOB3D_DIR}/lib/cmake/BLOB3D/BLOB3DConfig.cmake" ]]; then
  echo "Installed Blob3D not found at ${BLOB3D_DIR}" >&2
  echo "Build and install the library from the repository root first: ./configure.sh" >&2
  exit 1
fi

cd "$(dirname "$0")"

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=${CXX_COMPILER} \
  -DCMAKE_PREFIX_PATH="${BLOB3D_DIR}" \
  -DEIGEN_DIR=${EIGEN_DIR} \
  -DVTK_DIR=${VTK_DIR} \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=1 || exit 1

cmake --build build -j8 || exit 1

echo "Built $(pwd)/exe"
