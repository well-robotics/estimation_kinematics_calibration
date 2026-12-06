# The native compile flags, in one place: the C++ kernel includes this file, and inference/native/acados.py reads it for
# the solvers acados generates. -O3 -march=native by default (GCC contracts multiply-adds into FMA: results are equal to
# rounding, not bit for bit, against NumPy); LEGGED_NATIVE_ARCH OFF leaves -march out, for a cross build or a binary
# that runs on another machine (the robot's ARM computer, say).
option(LEGGED_NATIVE_ARCH "Compile for the CPU of the machine that builds (-march=native)" ON)
set(LEGGED_NATIVE_FLAGS "-O3;-march=native" CACHE STRING "Compile flags of every native target")
if(NOT LEGGED_NATIVE_ARCH)
  set(LEGGED_NATIVE_FLAGS "-O3" CACHE STRING "Compile flags of every native target" FORCE)
endif()
