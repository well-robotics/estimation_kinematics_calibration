cmake_minimum_required(VERSION 3.22)
project(legged_estimation_controllers VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(controller_interface REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(legged_controllers REQUIRED)
find_package(legged_estimation_adapters REQUIRED)
find_package(legged_model REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(realtime_tools REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2_msgs REQUIRED)

add_library(${PROJECT_NAME} SHARED
  src/StateEstimatorController.cpp
)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
# CRITICAL: Explicitly pass -fno-fast-math. legged_control2 passes a 64-bit LeggedModel::SharedPtr*
# encoded inside hardware_interface::StateInterface's double slot (subnormal IEEE-754 exponent);
# enabling -ffast-math (FTZ/DAZ) flushes the pointer to 0.0 and causes downstream segfaults.
target_compile_options(${PROJECT_NAME} PRIVATE
  -O3
  -fno-fast-math
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wno-unused-parameter>
)
ament_target_dependencies(${PROJECT_NAME} PUBLIC
  controller_interface
  diagnostic_msgs
  geometry_msgs
  hardware_interface
  legged_controllers
  legged_estimation_adapters
  legged_model
  nav_msgs
  pluginlib
  rclcpp
  rclcpp_lifecycle
  realtime_tools
  sensor_msgs
  std_srvs
  tf2_msgs
)

pluginlib_export_plugin_description_file(controller_interface legged_estimation_controllers.xml)

if(BUILD_TESTING)
  find_package(class_loader REQUIRED)
  find_package(lifecycle_msgs REQUIRED)

  add_executable(test_plugin_harness tests/test_plugin_harness.cpp)
  target_compile_options(test_plugin_harness PRIVATE
    -O3
    -fno-fast-math
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra>
  )
  target_link_libraries(test_plugin_harness PUBLIC Eigen3::Eigen)
  ament_target_dependencies(test_plugin_harness PUBLIC
    class_loader
    controller_interface
    hardware_interface
    legged_model
    lifecycle_msgs
    pluginlib
    rclcpp
  )
  get_filename_component(LEGGED_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
  add_test(NAME legged_estimation_plugin_harness
    COMMAND test_plugin_harness
      --plugin "$<TARGET_FILE:${PROJECT_NAME}>"
      --repo-root "${LEGGED_REPO_ROOT}"
  )
endif()

install(TARGETS ${PROJECT_NAME}
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config/ DESTINATION share/${PROJECT_NAME}/config)
install(FILES legged_estimation_controllers.xml DESTINATION share/${PROJECT_NAME})

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(
  controller_interface
  diagnostic_msgs
  geometry_msgs
  hardware_interface
  legged_controllers
  legged_estimation_adapters
  legged_model
  nav_msgs
  pluginlib
  rclcpp
  rclcpp_lifecycle
  realtime_tools
  sensor_msgs
  std_srvs
  tf2_msgs
)
ament_package()
