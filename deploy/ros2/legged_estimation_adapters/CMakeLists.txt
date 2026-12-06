cmake_minimum_required(VERSION 3.22)
project(legged_estimation_adapters VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(pinocchio REQUIRED)
find_package(legged_model REQUIRED)
find_package(legged_online_core REQUIRED)

add_library(${PROJECT_NAME} SHARED
  src/FrameBridge.cpp
  src/LkfAdapter.cpp
  src/LeggedEstimatorAdapter.cpp
)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_options(${PROJECT_NAME} PRIVATE
  -O3
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wno-unused-parameter>
)
target_link_libraries(${PROJECT_NAME} PUBLIC
  legged::legged_online_core
  pinocchio::pinocchio
  Eigen3::Eigen
)
ament_target_dependencies(${PROJECT_NAME} PUBLIC legged_model)

if(BUILD_TESTING)
  add_executable(test_adapters tests/test_adapters.cpp)
  target_compile_options(test_adapters PRIVATE -O3 $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra>)
  target_link_libraries(test_adapters PRIVATE ${PROJECT_NAME})
  get_filename_component(LEGGED_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
  add_test(NAME legged_estimation_adapters_unit COMMAND test_adapters --repo-root "${LEGGED_REPO_ROOT}")
endif()

install(TARGETS ${PROJECT_NAME}
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include)

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(Eigen3 pinocchio legged_model legged_online_core)
ament_package()
