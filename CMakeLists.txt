# The C++ part: the custom Gauss-Newton kernel (Python-free, cpp/) and its nanobind module _gn. The acados solvers are not
# built here: their code depends on the robot (m), so they are generated and compiled at first use into an atomic cache
# (inference/native/acados.py).
cmake_minimum_required(VERSION 3.26)
project(legged_estimation LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
option(LEGGED_BUILD_PYTHON "Build the nanobind module _gn" ON)
add_subdirectory(cpp)
