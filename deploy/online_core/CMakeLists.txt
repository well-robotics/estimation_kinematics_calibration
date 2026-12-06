cmake_minimum_required(VERSION 3.22)
project(legged_online_core VERSION 2.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BUILD_TESTING "Build tests" ON)
option(LEGGED_ONLINE_BUILD_TESTS "Build legged_online_core tests" ${BUILD_TESTING})
option(LEGGED_NATIVE_ARCH "Compile with -march=native for the host CPU" OFF)
set(LEGGED_MAX_CONTACTS 4 CACHE STRING "Maximum number of contacts supported by the static-capacity solvers")

get_filename_component(LEGGED_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(LEGGED_CPP_DIR "${LEGGED_REPO_ROOT}/cpp")
if(NOT EXISTS "${LEGGED_CPP_DIR}/include/legged/config.hpp")
  message(FATAL_ERROR "Expected core C++ kernel at ${LEGGED_CPP_DIR}")
endif()

include("${LEGGED_CPP_DIR}/flags.cmake")

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(pinocchio REQUIRED)
find_package(yaml-cpp REQUIRED)

# Build the Python-free, Eigen-only Gauss-Newton kernel (cpp/) with PIC so it can link into shared ROS 2 plugins.
if(NOT TARGET legged_gn_core)
  add_library(legged_gn_core STATIC
    "${LEGGED_CPP_DIR}/src/chain_qr.cpp"
    "${LEGGED_CPP_DIR}/src/process_noise.cpp"
    "${LEGGED_CPP_DIR}/src/hartley.cpp"
    "${LEGGED_CPP_DIR}/src/bloesch.cpp"
  )
  target_include_directories(legged_gn_core PUBLIC
    $<BUILD_INTERFACE:${LEGGED_CPP_DIR}/include>
    $<INSTALL_INTERFACE:include>
  )
  target_compile_options(legged_gn_core PRIVATE
    ${LEGGED_NATIVE_FLAGS}
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra>
  )
  target_compile_definitions(legged_gn_core PUBLIC LEGGED_MAX_CONTACTS=${LEGGED_MAX_CONTACTS})
  target_compile_definitions(legged_gn_core PRIVATE $<$<NOT:$<CONFIG:Debug>>:NDEBUG>)
  target_link_libraries(legged_gn_core PUBLIC Eigen3::Eigen)
  add_library(legged::legged_gn_core ALIAS legged_gn_core)
endif()

# Online estimation library: config, Pinocchio kinematics & torque frontend, still initializer, filters & MHE wrapper.
add_library(legged_online_core STATIC
  src/config.cpp
  src/contact_kinematics.cpp
  src/torque_frontend.cpp
  src/still_initializer.cpp
  src/hartley_inekf.cpp
  src/bloesch_ekf.cpp
  src/online_estimator.cpp
)
add_library(legged::legged_online_core ALIAS legged_online_core)

target_include_directories(legged_online_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_options(legged_online_core PRIVATE
  ${LEGGED_NATIVE_FLAGS}
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wno-unused-parameter>
)
target_compile_definitions(legged_online_core PRIVATE $<$<NOT:$<CONFIG:Debug>>:NDEBUG>)

if(TARGET yaml-cpp::yaml-cpp)
  set(_YAML_CPP_TARGET yaml-cpp::yaml-cpp)
else()
  set(_YAML_CPP_TARGET yaml-cpp)
endif()

target_link_libraries(legged_online_core PUBLIC
  legged_gn_core
  pinocchio::pinocchio
  ${_YAML_CPP_TARGET}
)

# Preloadable heap-allocation counter from cpp/tools/malloc_count.c for 0-alloc RT verification.
if(NOT TARGET legged_malloc_count)
  add_library(legged_malloc_count SHARED "${LEGGED_CPP_DIR}/tools/malloc_count.c")
  target_compile_options(legged_malloc_count PRIVATE ${LEGGED_NATIVE_FLAGS})
  target_link_libraries(legged_malloc_count PRIVATE ${CMAKE_DL_LIBS})
endif()

if(LEGGED_ONLINE_BUILD_TESTS AND (NOT DEFINED LEGGED_DEPLOY_BUILD_TESTS OR LEGGED_DEPLOY_BUILD_TESTS))
  enable_testing()
  add_executable(test_online_core tests/test_online_core.cpp)
  target_compile_options(test_online_core PRIVATE
    ${LEGGED_NATIVE_FLAGS}
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra>
  )
  target_link_libraries(test_online_core PRIVATE legged_online_core ${CMAKE_DL_LIBS})
  add_test(NAME online_core_unit COMMAND test_online_core --repo-root "${LEGGED_REPO_ROOT}")
endif()

include(CMakePackageConfigHelpers)
configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/legged_online_coreConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/legged_online_coreConfig.cmake"
  INSTALL_DESTINATION lib/cmake/legged_online_core
)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/legged_online_coreConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(TARGETS legged_gn_core legged_online_core
  EXPORT legged_online_coreTargets
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(TARGETS legged_malloc_count LIBRARY DESTINATION lib)
install(DIRECTORY "${LEGGED_CPP_DIR}/include/legged" DESTINATION include)
install(DIRECTORY include/legged DESTINATION include)
install(EXPORT legged_online_coreTargets
  FILE legged_online_coreTargets.cmake
  NAMESPACE legged::
  DESTINATION lib/cmake/legged_online_core
)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/legged_online_coreConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/legged_online_coreConfigVersion.cmake"
  DESTINATION lib/cmake/legged_online_core
)
install(FILES package.xml DESTINATION share/${PROJECT_NAME})
