# Blob3D static library.
#
#   cmake -S . -B build \
#     -DCMAKE_BUILD_TYPE=Release \
#     -DCMAKE_INSTALL_PREFIX="$PWD/build/blob3D-install" \
#     -DEIGEN_DIR="$HOME/eigen" \
#     -DVTK_DIR=/usr/local/lib/cmake/vtk-9.6 \
#     -DCMAKE_CXX_COMPILER="$PETSC_DIR/$PETSC_ARCH/bin/mpicxx"
#   cmake --build build -j
#   cmake --install build
#
# Geometry and boundary conditions stay in examples/. This target is only the
# sources under src/.

cmake_minimum_required(VERSION 3.19)
project(BLOB3D VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(USE_MPI "Use MPI" ON)
option(USE_OPENMP "Use OpenMP" ON)
option(USE_SLEPc "Link SLEPc" OFF)
option(BLOB3D_BUILD_TESTING "Build tests" OFF)

if(NOT EIGEN_DIR)
  set(EIGEN_DIR "$ENV{EIGEN_DIR}")
endif()
if(NOT EIGEN_DIR OR NOT EXISTS "${EIGEN_DIR}/Eigen/Dense")
  message(FATAL_ERROR
    "Set -DEIGEN_DIR to the directory that contains the Eigen/ folder "
    "(currently '${EIGEN_DIR}').")
endif()

find_package(PkgConfig REQUIRED)
pkg_search_module(PETSC REQUIRED IMPORTED_TARGET PETSc)
message(STATUS "PETSc version linked: ${PETSC_VERSION}")

find_package(VTK REQUIRED)
message(STATUS "VTK version linked: ${VTK_VERSION}")

if(USE_MPI)
  find_package(MPI REQUIRED)
endif()

if(USE_OPENMP)
  find_package(OpenMP REQUIRED)
endif()

if(USE_SLEPc)
  pkg_search_module(SLEPC REQUIRED IMPORTED_TARGET SLEPc)
endif()

set(BLOB3D_SOURCES
  src/Blobs/Blob-Function.cpp
  src/Blobs/Blobs.cpp
  src/Blobs/Ghosts.cpp
  src/Blobs/IO/dump-inputs.cpp
  src/Blobs/IO/vtk-outputs.cpp
  src/Blobs/Neighbors.cpp
  src/Boundaries/Dirichlet.cpp
  src/Boundaries/Neumann.cpp
  src/Boundaries/Projection.cpp
  src/Mesh/Boundary-Conditions.cpp
  src/Mesh/Coordinates.cpp
  src/Mesh/Create-Mesh.cpp
  src/Mesh/InOut-Mesh.cpp
  src/Potentials/Cahn-Hilliard.cpp
  src/Potentials/Fokker-Planck.cpp
  src/Simulation.cpp
  src/Solvers/Mass-Transport-JKO-TAO.cpp
  src/Variables.cpp
)

add_library(blob3D STATIC ${BLOB3D_SOURCES})
add_library(BLOB3D::blob3D ALIAS blob3D)

set_target_properties(blob3D PROPERTIES
  OUTPUT_NAME blob3D
  EXPORT_NAME blob3D
  POSITION_INDEPENDENT_CODE ON
)

target_include_directories(blob3D
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<BUILD_INTERFACE:${EIGEN_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/BLOB3D>
    $<INSTALL_INTERFACE:${EIGEN_DIR}>
)

target_link_libraries(blob3D PUBLIC PkgConfig::PETSC ${VTK_LIBRARIES})

if(USE_MPI)
  target_compile_definitions(blob3D PUBLIC USE_MPI)
  target_link_libraries(blob3D PUBLIC MPI::MPI_CXX)
endif()

if(USE_OPENMP)
  target_compile_definitions(blob3D PUBLIC USE_OPENMP)
  target_link_libraries(blob3D PUBLIC OpenMP::OpenMP_CXX)
endif()

if(USE_SLEPc)
  target_compile_definitions(blob3D PUBLIC USE_SLEPc)
  target_link_libraries(blob3D PUBLIC PkgConfig::SLEPC)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_compile_options(blob3D PRIVATE -Wno-undefined-var-template)
endif()

# VTK object factories used by the XML writer in Blobs/IO/vtk-outputs.cpp
vtk_module_autoinit(TARGETS blob3D MODULES ${VTK_LIBRARIES})

set(BLOB3D_CMAKE_INSTALL_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/BLOB3D)

install(TARGETS blob3D
  EXPORT BLOB3DTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/BLOB3D
)

install(DIRECTORY src/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/BLOB3D
  FILES_MATCHING PATTERN "*.hpp"
)

install(EXPORT BLOB3DTargets
  FILE BLOB3DTargets.cmake
  NAMESPACE BLOB3D::
  DESTINATION ${BLOB3D_CMAKE_INSTALL_DIR}
)

configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/BLOB3DConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/BLOB3DConfig.cmake
  INSTALL_DESTINATION ${BLOB3D_CMAKE_INSTALL_DIR}
)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/BLOB3DConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/BLOB3DConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/BLOB3DConfigVersion.cmake
  DESTINATION ${BLOB3D_CMAKE_INSTALL_DIR}
)

set(BLOB3D_PC_REQUIRES "PETSc")
set(BLOB3D_PC_CFLAGS "-I${EIGEN_DIR}")
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/blob3D.pc.in
  ${CMAKE_CURRENT_BINARY_DIR}/blob3D.pc
  @ONLY
)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/blob3D.pc
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
)
