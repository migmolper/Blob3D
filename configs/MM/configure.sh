
#!/bin/bash

clear

#COMP_VERSION="Lib"
COMP_VERSION="Lib&Install"

BLOB3D_VERSION="Release"
#BLOB3D_VERSION="Debug"

#PETSC_VERSION="Release-3.20"
#PETSC_VERSION="Debug-3.20"

PETSC_VERSION="Release-3.22.1"
#PETSC_VERSION="Debug-3.22.1"

# Uncomment your preferred IDE
PLATFORM="Unix Makefiles" # Generates standard UNIX makefiles.
#PLATFORM="Ninja" # Generates build.ninja files.
#PLATFORM="Ninja Multi-Config" # Generates build-<Config>.ninja files.
#PLATFORM="Watcom WMake" #  Generates Watcom WMake makefiles.
#PLATFORM="CodeBlocks - Ninja" # Generates CodeBlocks project files.
#PLATFORM="CodeBlocks - Unix Makefiles" # Generates CodeBlocks project files.
#PLATFORM="CodeLite - Ninja" # Generates CodeLite project files.
#PLATFORM="CodeLite - Unix Makefiles" # Generates CodeLite project files.
#PLATFORM="Eclipse CDT4 - Ninja" # Generates Eclipse CDT 4.0 project fi les.
#PLATFORM="Eclipse CDT4 - Unix Makefiles" # Generates Eclipse CDT 4.0 project files.
#PLATFORM="Kate - Ninja" # Generates Kate project files.
#PLATFORM="Kate - Unix Makefiles" # Generates Kate project files.
#PLATFORM="Sublime Text 2 - Ninja" # Generates Sublime Text 2 project files.
#PLATFORM="Sublime Text 2 - Unix Makefiles" # Generates Sublime Text 2 project files.

if [[ "$OSTYPE" == "linux-gnu"* ]]; then
LOCAL_HOST_NAME=$HOSTNAME
elif [[ "$OSTYPE" == "darwin"* ]]; then
LOCAL_HOST_NAME="$(scutil --get LocalHostName)"
else
echo "Failure: Unsuported OS" >&2
exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BLOB3D_GIT_BRANCH="$(git -C "${ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "unknown")"
BLOB3D_GIT_BRANCH_SAFE="${BLOB3D_GIT_BRANCH//\//-}"
BLOB3D_INSTALL_PREFIX="${ROOT}/build/blob3D-arch-${BLOB3D_GIT_BRANCH_SAFE}"

export LDFLAGS="-L/opt/homebrew/opt/libomp/lib"
export CPPFLAGS="-I/opt/homebrew/opt/libomp/include"
export OpenMP_ROOT=$(brew --prefix)/opt/libomp
export C_INCLUDE_PATH=/usr/local/include
export CPLUS_INCLUDE_PATH=/usr/local/include
export BLOB3D_DIR="${ROOT}"
export EIGEN_DIR=$HOME/eigen
export CGAL_DIR=$HOME/cgal
export PETSC_DIR=$HOME/petsc 
export SLEPC_DIR=$HOME/slepc 
if [[ "$PETSC_VERSION" == "Release-3.22.1" ]]
then
export PETSC_ARCH=arch-darwin-c-release
else
export PETSC_ARCH=arch-darwin-c-debug
fi
export PKG_CONFIG_PATH=$PETSC_DIR/$PETSC_ARCH/lib/pkgconfig:$SLEPC_DIR/$PETSC_ARCH/lib/pkgconfig
export VTK_DIR=/usr/local/lib/cmake/vtk-9.6/
C_COMPILER=$PETSC_DIR/$PETSC_ARCH/bin/mpicc
CXX_COMPILER=$PETSC_DIR/$PETSC_ARCH/bin/mpicxx
MAKE=make

## Lines to update submodules
##git submodule init
##git submodule update --remote

## Check mpi compiers
if ! command -v ${C_COMPILER} &> /dev/null
then
    echo -e ""${C_COMPILER}": "${RED}" False "${RESET}""
    echo "please, ask your administrator to install "${C_COMPILER}""
    exit   
else
    echo -e ""${C_COMPILER}": "${GREEN}" True "${RESET}""
fi

if ! command -v ${CXX_COMPILER} &> /dev/null
then
    echo -e ""${CXX_COMPILER}": "${RED}" False "${RESET}""
    echo "please, ask your administrator to install "${CXX_COMPILER}""
    exit   
else
    echo -e ""${CXX_COMPILER}": "${GREEN}" True "${RESET}""
fi

## Check if cmake is installed
if ! command -v cmake &> /dev/null
then
    echo "cmake could not be found"
    echo "please, ask your administrator to run sudo apt-get install make"
    exit   
fi

## Compile BLOB3D
if [[ "$COMP_VERSION" == "Lib" ]]; then
    # Lib
    echo "Lib version"
    cmake -S . -B build \
    -DBLOB3D_BUILD_TESTING=OFF \
    -DEIGEN_DIR=${EIGEN_DIR} \
    -DVTK_DIR=${VTK_DIR} \
    -DCMAKE_BUILD_TYPE=${BLOB3D_VERSION} \
    -DCMAKE_CXX_COMPILER=${CXX_COMPILER} 

    cmake --build build -j

elif [[ "$COMP_VERSION" == "Lib&Install" ]]; then
    ## Lib + install
    echo "Lib + Install version"
    echo "BLOB3D install prefix: ${BLOB3D_INSTALL_PREFIX}"
    cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=${BLOB3D_VERSION} \
    -DCMAKE_INSTALL_PREFIX="${BLOB3D_INSTALL_PREFIX}" \
    -DBLOB3D_BUILD_TESTING=OFF \
    -DEIGEN_DIR=${EIGEN_DIR} \
    -DVTK_DIR=${VTK_DIR} \
    -DCMAKE_CXX_COMPILER=${CXX_COMPILER} 

    cmake --build build -j
    cmake --install build
fi
