#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <controller_interface/chainable_controller_interface.hpp>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <legged_controllers/JointSensors.h>
#include <legged_model/LeggedModel.h>
#include <nav_msgs/msg/odometry.hpp>
#include <realtime_tools/realtime_publisher.hpp>
#include <realtime_tools/realtime_thread_safe_box.hpp>
#include <semantic_components/imu_sensor.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

#include "legged_estimation_adapters/StateEstimatorBase.hpp"

namespace legged_estimation_controllers {

// Drop-in ROS 2 Jazzy ChainableControllerInterface plugin compatible with legged_control2
// and BeyondMimic motion_tracking_controller.
//
// Exports "<node_name>/legged_model" (node name must be "state_estimator" in controllers.yaml)
// carrying a LeggedModel::SharedPtr* encoded into StateInterface's double slot, matching
// legged_controllers/StateEstimator ABI without replacing official binaries.
class StateEstimatorController : public controller_interface::ChainableControllerInterface {
 public:
  using Odom = nav_msgs::msg::Odometry;

  [[nodiscard]] controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  [[nodiscard]] controller_interface::InterfaceConfiguration state_interface_configuration() const override;

  controller_interface::CallbackReturn on_init() override;
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State& previous_state) override;

  std::vector<hardware_interface::StateInterface> on_export_state_interfaces() override;

  controller_interface::return_type update_reference_from_subscribers(const rclcpp::Time& /*time*/,
                                                                      const rclcpp::Duration& /*period*/) override {
    return controller_interface::return_type::OK;
  }

  controller_interface::return_type update_and_write_commands(const rclcpp::Time& time,
                                                              const rclcpp::Duration& period) override;

 protected:
  void publishOutputs(const rclcpp::Time& time, const legged_estimation_adapters::DebugState& dbg);
  void handleExternalOdometry(const rclcpp::Duration& period);
  static Eigen::Quaterniond yawOnlyQuaternion(const Eigen::Quaterniond& q);

  // Shared LeggedModel exported via StateInterface pointer slot.
  legged::LeggedModel::SharedPtr leggedModel_;
  legged::LeggedModel::SharedPtr* leggedModelPtr_ = &leggedModel_;

  // Semantic hardware sensor readers
  std::shared_ptr<semantic_components::JointSensors> joints_;
  std::shared_ptr<semantic_components::IMUSensor> imu_;

  // Estimator backend (LkfAdapter or LeggedEstimatorAdapter)
  std::unique_ptr<legged_estimation_adapters::StateEstimatorBase> estimator_;
  legged_estimation_adapters::SensorInput sensor_input_;

  // Configuration cache
  std::string estimator_type_ = "hartley_inmhe";
  std::string base_name_ = "pelvis";
  std::string imu_sensor_name_ = "base_imu";
  std::string odom_frame_id_ = "odom";
  std::vector<std::string> three_dof_contacts_;
  std::vector<std::string> six_dof_contacts_;
  bool publish_tf_ = true;
  bool publish_joint_states_ = true;
  bool publish_odom_ = true;
  bool publish_wrenches_ = true;
  bool publish_diagnostics_ = true;
  std::string external_odom_topic_;
  int diagnostics_decimation_ = 25;  // 20 Hz at 500 Hz loop

  // Atomic reset flag triggered by ~/reset_estimator service
  std::atomic<bool> reset_requested_{false};
  std::int64_t cycle_counter_ = 0;
  std::uint64_t tick_counter_ = 0;

  // Optional external position subscriber (e.g. /glim/odom for LKF)
  rclcpp::Subscription<Odom>::SharedPtr pose_subscriber_;
  realtime_tools::RealtimeThreadSafeBox<Odom> pose_box_;
  Odom pose_last_;
  bool has_pose_last_ = false;
  Eigen::Quaterniond world_to_map_ = Eigen::Quaterniond::Identity();

  // Reset service
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_service_;

  // Realtime publishers
  rclcpp::Publisher<tf2_msgs::msg::TFMessage>::SharedPtr tf_pub_;
  std::shared_ptr<realtime_tools::RealtimePublisher<tf2_msgs::msg::TFMessage>> tf_rt_pub_;

  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_pub_;
  std::shared_ptr<realtime_tools::RealtimePublisher<sensor_msgs::msg::JointState>> joint_rt_pub_;

  rclcpp::Publisher<Odom>::SharedPtr odom_pub_;
  std::shared_ptr<realtime_tools::RealtimePublisher<Odom>> odom_rt_pub_;

  std::vector<rclcpp::Publisher<geometry_msgs::msg::WrenchStamped>::SharedPtr> wrench_pubs_;
  std::vector<std::shared_ptr<realtime_tools::RealtimePublisher<geometry_msgs::msg::WrenchStamped>>> wrench_rt_pubs_;

  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_pub_;
  std::shared_ptr<realtime_tools::RealtimePublisher<diagnostic_msgs::msg::DiagnosticArray>> diag_rt_pub_;
};

}  // namespace legged_estimation_controllers
