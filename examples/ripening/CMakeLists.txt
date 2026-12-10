# Ostwald ripening example: small Cahn-Hilliard drops dissolve into large ones
#
# Links an installed Blob3D library. This directory only compiles main.cpp.
#
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/blob3D-install

cmake_minimum_required(VERSION 3.19)
project("Blob3D ripening" VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(EXECUTABLE_OUTPUT_PATH "${CMAKE_CURRENT_SOURCE_DIR}")

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release")
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-undefined-var-template")
endif()

if(DEFINED ENV{BLOB3D_DIR} AND NOT CMAKE_PREFIX_PATH MATCHES "$ENV{BLOB3D_DIR}")
  list(APPEND CMAKE_PREFIX_PATH "$ENV{BLOB3D_DIR}")
endif()

find_package(BLOB3D CONFIG REQUIRED)

add_executable(exe main.cpp)
# droplet.hpp (wall, tanh fit) is shared with the droplet example
target_include_directories(exe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../droplet ${EIGEN_DIR})

# The headers are installed in include/BLOB3D and include each other by paths
# relative to that folder.
find_path(BLOB3D_HEADERS Blobs/Blobs.hpp PATH_SUFFIXES include/BLOB3D REQUIRED)
target_include_directories(exe PRIVATE ${BLOB3D_HEADERS})
target_link_libraries(exe PRIVATE BLOB3D::blob3D)

# Factories for the VTK XML writer. The static library is built with them too;
# repeating the init on the executable keeps the writer available after linking.
if(NOT VTK_LIBRARIES)
  find_package(VTK REQUIRED)
endif()
vtk_module_autoinit(TARGETS exe MODULES ${VTK_LIBRARIES})
