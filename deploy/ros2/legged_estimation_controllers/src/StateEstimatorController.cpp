#ifdef __FAST_MATH__
#error "-ffast-math MUST NOT be enabled for legged_estimation_controllers: it flushes subnormal 64-bit pointers encoded in StateInterface doubles to 0.0."
#endif

#include "legged_estimation_controllers/StateEstimatorController.hpp"

#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include <pluginlib/class_list_macros.hpp>

#include "legged/online/config.hpp"
#include "legged_estimation_adapters/LeggedEstimatorAdapter.hpp"
#include "legged_estimation_adapters/LkfAdapter.hpp"

namespace legged_estimation_controllers {

using controller_interface::CallbackReturn;
using controller_interface::InterfaceConfiguration;
using controller_interface::interface_configuration_type;
using controller_interface::return_type;

namespace {

std::string sanitize_topic_segment(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (char c : raw) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  return out.empty() ? "contact" : out;
}

std::string fmt_double(double v, int prec = 4) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(prec) << v;
  return os.str();
}

}  // namespace

Eigen::Quaterniond StateEstimatorController::yawOnlyQuaternion(const Eigen::Quaterniond& q) {
  const double yaw =
      std::atan2(2.0 * (q.w() * q.z() + q.x() * q.y()), 1.0 - 2.0 * (q.y() * q.y() + q.z() * q.z()));
  const double half = 0.5 * yaw;
  return Eigen::Quaterniond(std::cos(half), 0.0, 0.0, std::sin(half)).normalized();
}

CallbackReturn StateEstimatorController::on_init() {
  try {
    auto_declare<std::string>("model.base_name", "pelvis");
    auto_declare<std::vector<std::string>>("model.three_dof_contact_names", std::vector<std::string>{});
    auto_declare<std::vector<std::string>>("model.six_dof_contact_names", std::vector<std::string>{});

    auto_declare<std::string>("imu_sensor_name", "base_imu");
    auto_declare<std::string>("odom_frame_id", "odom");
    auto_declare<bool>("publish_tf", true);
    auto_declare<bool>("publish_joint_states", true);
    auto_declare<bool>("publish_odom", true);
    auto_declare<bool>("publish_wrenches", true);
    auto_declare<bool>("publish_diagnostics", true);
    auto_declare<int>("diagnostics_decimation", 25);

    auto_declare<std::string>("estimator.type", "hartley_inmhe");
    auto_declare<std::string>("estimator.robot_config", "");
    auto_declare<std::string>("estimator.estimation_config", "");
    auto_declare<std::string>("estimator.policies_config", "");
    auto_declare<std::string>("estimator.policy_name", "");
    auto_declare<std::string>("estimator.noise_source", "calibrated");
    auto_declare<int>("estimator.horizon", 10);
    auto_declare<double>("estimator.recentre_radius_m", 30.0);
    auto_declare<double>("estimator.startup_still_s_override", -1.0);
    auto_declare<std::vector<double>>("estimator.imu_mounting_rpy_override", std::vector<double>{});

    // Baseline LKF parameters (matching official legged_controllers defaults)
    auto_declare<double>("gm_observer.cut_off_frequency", 10.0);
    auto_declare<double>("estimation.imu.acceleration_noise_density", 1.0e-2);
    auto_declare<double>("estimation.imu.acceleration_bias_noise_density", 5.0e-3);
    auto_declare<double>("estimation.contact.process_noise_position", 0.002);
    auto_declare<double>("estimation.contact.sensor_noise_position", 0.002);
    auto_declare<double>("estimation.contact.height_sensor_noise", 0.002);
    auto_declare<double>("estimation.contact.radius", 0.0);
    auto_declare<double>("estimation.contact.force_threshold", 150.0);
    auto_declare<double>("estimation.contact.force_scale", 15.0);
    auto_declare<double>("estimation.contact.zmp_length_x", 0.08);
    auto_declare<double>("estimation.contact.zmp_length_y", 0.025);
    auto_declare<double>("estimation.position.noise", 1.0e-2);
    auto_declare<std::string>("estimation.position.topic", "");
  } catch (const std::exception& e) {
    RCLCPP_ERROR(get_node()->get_logger(), "on_init exception: %s", e.what());
    return CallbackReturn::ERROR;
  }
  return CallbackReturn::SUCCESS;
}

CallbackReturn StateEstimatorController::on_configure(const rclcpp_lifecycle::State& /*previous_state*/) {
  try {
    auto node = get_node();
    const std::string& urdf_xml = get_robot_description();
    if (urdf_xml.empty()) {
      RCLCPP_ERROR(node->get_logger(), "robot_description is empty; cannot construct LeggedModel");
      return CallbackReturn::ERROR;
    }

    base_name_ = node->get_parameter("model.base_name").as_string();
    three_dof_contacts_ = node->get_parameter("model.three_dof_contact_names").as_string_array();
    six_dof_contacts_ = node->get_parameter("model.six_dof_contact_names").as_string_array();

    imu_sensor_name_ = node->get_parameter("imu_sensor_name").as_string();
    odom_frame_id_ = node->get_parameter("odom_frame_id").as_string();
    publish_tf_ = node->get_parameter("publish_tf").as_bool();
    publish_joint_states_ = node->get_parameter("publish_joint_states").as_bool();
    publish_odom_ = node->get_parameter("publish_odom").as_bool();
    publish_wrenches_ = node->get_parameter("publish_wrenches").as_bool();
    publish_diagnostics_ = node->get_parameter("publish_diagnostics").as_bool();
    diagnostics_decimation_ = std::max(1, static_cast<int>(node->get_parameter("diagnostics_decimation").as_int()));

    // Construct the shared LeggedModel using the official ros-jazzy-legged-model library.
    leggedModel_ = std::make_shared<legged::LeggedModel>(urdf_xml);
    leggedModel_->setBaseNames(base_name_);
    leggedModel_->setEndEffectorNames(three_dof_contacts_, six_dof_contacts_);
    leggedModelPtr_ = &leggedModel_;

    joints_ = std::make_shared<semantic_components::JointSensors>(leggedModel_->getPinModel());
    imu_ = std::make_shared<semantic_components::IMUSensor>(imu_sensor_name_);

    const auto nj = static_cast<Eigen::Index>(leggedModel_->getNumJoints());
    sensor_input_.joint_positions.setZero(nj);
    sensor_input_.joint_velocities.setZero(nj);
    sensor_input_.joint_efforts.setZero(nj);

    estimator_type_ = node->get_parameter("estimator.type").as_string();
    if (estimator_type_ == "lkf") {
      legged_estimation_adapters::LkfConfig lkf_cfg;
      lkf_cfg.gmo_cutoff_frequency_hz = node->get_parameter("gm_observer.cut_off_frequency").as_double();
      lkf_cfg.imu_acceleration_noise_density =
          node->get_parameter("estimation.imu.acceleration_noise_density").as_double();
      lkf_cfg.imu_acceleration_bias_noise_density =
          node->get_parameter("estimation.imu.acceleration_bias_noise_density").as_double();
      lkf_cfg.contact_process_noise_position =
          node->get_parameter("estimation.contact.process_noise_position").as_double();
      lkf_cfg.contact_sensor_noise_position =
          node->get_parameter("estimation.contact.sensor_noise_position").as_double();
      lkf_cfg.contact_height_sensor_noise = node->get_parameter("estimation.contact.height_sensor_noise").as_double();
      lkf_cfg.contact_radius = node->get_parameter("estimation.contact.radius").as_double();
      lkf_cfg.contact_force_threshold = node->get_parameter("estimation.contact.force_threshold").as_double();
      lkf_cfg.contact_force_scale = node->get_parameter("estimation.contact.force_scale").as_double();
      lkf_cfg.contact_zmp_length_x = node->get_parameter("estimation.contact.zmp_length_x").as_double();
      lkf_cfg.contact_zmp_length_y = node->get_parameter("estimation.contact.zmp_length_y").as_double();
      lkf_cfg.position_noise_density = node->get_parameter("estimation.position.noise").as_double();
      estimator_ = std::make_unique<legged_estimation_adapters::LkfAdapter>(leggedModel_, lkf_cfg);
    } else {
      const std::string robot_yaml = node->get_parameter("estimator.robot_config").as_string();
      const std::string est_yaml = node->get_parameter("estimator.estimation_config").as_string();
      if (robot_yaml.empty() || est_yaml.empty()) {
        RCLCPP_ERROR(node->get_logger(),
                     "estimator.robot_config and estimator.estimation_config must be set for type '%s'",
                     estimator_type_.c_str());
        return CallbackReturn::ERROR;
      }
      const legged::online::EstimatorKind kind = legged::online::parse_estimator_kind(estimator_type_);
      legged::online::RobotConfig rcfg = legged::online::load_robot_config(robot_yaml);

      const double still_override = node->get_parameter("estimator.startup_still_s_override").as_double();
      if (still_override > 0.0) {
        rcfg.startup_still_s = still_override;
      }
      const std::vector<double> rpy_override =
          node->get_parameter("estimator.imu_mounting_rpy_override").as_double_array();
      if (!rpy_override.empty()) {
        if (rpy_override.size() != 3) {
          RCLCPP_ERROR(node->get_logger(), "estimator.imu_mounting_rpy_override must have length 0 or 3");
          return CallbackReturn::ERROR;
        }
        rcfg.imu.mounting_rpy_rad = legged::Vec3(rpy_override[0], rpy_override[1], rpy_override[2]);
      }

      const std::string noise_source = node->get_parameter("estimator.noise_source").as_string();
      const legged::online::EstimationConfig ecfg =
          legged::online::load_estimation_config(est_yaml, legged::online::family_of(kind), noise_source);

      legged::online::EstimatorOptions opts;
      opts.kind = kind;
      opts.horizon = static_cast<int>(node->get_parameter("estimator.horizon").as_int());
      opts.recentre_radius_m = node->get_parameter("estimator.recentre_radius_m").as_double();
      opts.noise_source = noise_source;

      const std::string policies_yaml = node->get_parameter("estimator.policies_config").as_string();
      const std::string policy_name = node->get_parameter("estimator.policy_name").as_string();
      if (!policies_yaml.empty() && !policy_name.empty()) {
        opts.policy = legged::online::load_policy(policies_yaml, policy_name);
        opts.has_custom_policy = true;
      }

      estimator_ =
          std::make_unique<legged_estimation_adapters::LeggedEstimatorAdapter>(leggedModel_, rcfg, ecfg, opts);
    }

    // Optional external odometry subscriber
    external_odom_topic_ = node->get_parameter("estimation.position.topic").as_string();
    if (!external_odom_topic_.empty()) {
      pose_subscriber_ = node->create_subscription<Odom>(
          external_odom_topic_, rclcpp::SensorDataQoS(),
          [this](const Odom::SharedPtr msg) { pose_box_.set(*msg); });
    }

    // Atomic reset service (~/reset_estimator)
    reset_service_ = node->create_service<std_srvs::srv::Trigger>(
        "~/reset_estimator", [this](const std::shared_ptr<std_srvs::srv::Trigger::Request> /*req*/,
                                    std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
          reset_requested_.store(true, std::memory_order_release);
          res->success = true;
          res->message = "Estimator reset scheduled for next RT cycle";
        });

    // Realtime publishers
    if (publish_tf_) {
      tf_pub_ = node->create_publisher<tf2_msgs::msg::TFMessage>("/tf", rclcpp::SystemDefaultsQoS());
      tf_rt_pub_ = std::make_shared<realtime_tools::RealtimePublisher<tf2_msgs::msg::TFMessage>>(tf_pub_);
      tf_rt_pub_->msg_.transforms.resize(1);
    }
    if (publish_joint_states_) {
      joint_pub_ = node->create_publisher<sensor_msgs::msg::JointState>("/joint_states", rclcpp::SystemDefaultsQoS());
      joint_rt_pub_ = std::make_shared<realtime_tools::RealtimePublisher<sensor_msgs::msg::JointState>>(joint_pub_);
      const auto joint_names = leggedModel_->getJointNames();
      joint_rt_pub_->msg_.name = joint_names;
      joint_rt_pub_->msg_.position.assign(joint_names.size(), 0.0);
      joint_rt_pub_->msg_.velocity.assign(joint_names.size(), 0.0);
      joint_rt_pub_->msg_.effort.assign(joint_names.size(), 0.0);
    }
    if (publish_odom_) {
      odom_pub_ = node->create_publisher<Odom>("~/odom", rclcpp::SystemDefaultsQoS());
      odom_rt_pub_ = std::make_shared<realtime_tools::RealtimePublisher<Odom>>(odom_pub_);
    }
    if (publish_wrenches_) {
      wrench_pubs_.clear();
      wrench_rt_pubs_.clear();
      for (const auto& cname : estimator_->debugState().contact_names) {
        const std::string topic = "~/contact_wrenches/" + sanitize_topic_segment(cname);
        auto pub = node->create_publisher<geometry_msgs::msg::WrenchStamped>(topic, rclcpp::SystemDefaultsQoS());
        auto rt = std::make_shared<realtime_tools::RealtimePublisher<geometry_msgs::msg::WrenchStamped>>(pub);
        wrench_pubs_.push_back(pub);
        wrench_rt_pubs_.push_back(rt);
      }
    }
    if (publish_diagnostics_) {
      diag_pub_ = node->create_publisher<diagnostic_msgs::msg::DiagnosticArray>("~/diagnostics",
                                                                                rclcpp::SystemDefaultsQoS());
      diag_rt_pub_ = std::make_shared<realtime_tools::RealtimePublisher<diagnostic_msgs::msg::DiagnosticArray>>(
          diag_pub_);
    }

    RCLCPP_INFO(node->get_logger(), "Configured legged_estimation_controllers/StateEstimator (type=%s, base=%s)",
                estimator_type_.c_str(), base_name_.c_str());
    return CallbackReturn::SUCCESS;
  } catch (const std::exception& e) {
    RCLCPP_ERROR(get_node()->get_logger(), "on_configure failed: %s", e.what());
    return CallbackReturn::ERROR;
  }
}

InterfaceConfiguration StateEstimatorController::command_interface_configuration() const {
  return {interface_configuration_type::NONE, {}};
}

InterfaceConfiguration StateEstimatorController::state_interface_configuration() const {
  InterfaceConfiguration cfg;
  cfg.type = interface_configuration_type::INDIVIDUAL;
  const auto joint_names = joints_->get_state_interface_names();
  const auto imu_names = imu_->get_state_interface_names();
  cfg.names.reserve(joint_names.size() + imu_names.size());
  cfg.names.insert(cfg.names.end(), joint_names.begin(), joint_names.end());
  cfg.names.insert(cfg.names.end(), imu_names.begin(), imu_names.end());
  return cfg;
}

std::vector<hardware_interface::StateInterface> StateEstimatorController::on_export_state_interfaces() {
  std::vector<hardware_interface::StateInterface> interfaces;
  interfaces.emplace_back(get_node()->get_name(), "legged_model", reinterpret_cast<double*>(&leggedModelPtr_));
  return interfaces;
}

CallbackReturn StateEstimatorController::on_activate(const rclcpp_lifecycle::State& /*previous_state*/) {
  joints_->assign_loaned_state_interfaces(state_interfaces_);
  imu_->assign_loaned_state_interfaces(state_interfaces_);
  reset_requested_.store(false, std::memory_order_relaxed);
  cycle_counter_ = 0;
  tick_counter_ = 0;
  has_pose_last_ = false;
  world_to_map_.setIdentity();
  if (estimator_) {
    estimator_->reset();
  }
  return CallbackReturn::SUCCESS;
}

CallbackReturn StateEstimatorController::on_deactivate(const rclcpp_lifecycle::State& /*previous_state*/) {
  joints_->release_interfaces();
  imu_->release_interfaces();
  return CallbackReturn::SUCCESS;
}

void StateEstimatorController::handleExternalOdometry(const rclcpp::Duration& period) {
  if (!pose_subscriber_) return;
  const auto msg_opt = pose_box_.try_get();
  if (!msg_opt.has_value()) return;
  const Odom& msg = *msg_opt;
  if (msg.header.stamp.sec == 0 && msg.header.stamp.nanosec == 0) return;
  if (has_pose_last_ && msg.header.stamp == pose_last_.header.stamp) return;

  const Eigen::Quaterniond q_odom(msg.pose.pose.orientation.w, msg.pose.pose.orientation.x,
                                  msg.pose.pose.orientation.y, msg.pose.pose.orientation.z);
  const Eigen::Vector3d p_odom(msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z);
  if (!has_pose_last_) {
    const Eigen::Quaterniond q_base = leggedModel_->getBaseRotation();
    world_to_map_ = yawOnlyQuaternion(q_base) * yawOnlyQuaternion(q_odom).inverse();
    has_pose_last_ = true;
  }
  pose_last_ = msg;
  estimator_->updatePositionMeasurement(period.seconds(), world_to_map_ * p_odom);
}

return_type StateEstimatorController::update_and_write_commands(const rclcpp::Time& time,
                                                                const rclcpp::Duration& period) {
  const double dt = period.seconds();
  if (!(std::isfinite(dt) && dt > 0.0)) {
    return return_type::OK;
  }

  if (reset_requested_.exchange(false, std::memory_order_acq_rel)) {
    estimator_->reset();
    cycle_counter_ = 0;
    has_pose_last_ = false;
    world_to_map_.setIdentity();
  }

  joints_->update();
  const auto quat = imu_->get_orientation();          // [x, y, z, w]
  const auto gyro = imu_->get_angular_velocity();     // [wx, wy, wz]
  const auto acc = imu_->get_linear_acceleration();   // [ax, ay, az]

  sensor_input_.joint_positions = joints_->getPositions();
  sensor_input_.joint_velocities = joints_->getVelocities();
  sensor_input_.joint_efforts = joints_->getTorques();
  sensor_input_.imu_quaternion = Eigen::Quaterniond(quat[3], quat[0], quat[1], quat[2]);
  sensor_input_.imu_angular_velocity = Eigen::Vector3d(gyro[0], gyro[1], gyro[2]);
  sensor_input_.imu_linear_acceleration = Eigen::Vector3d(acc[0], acc[1], acc[2]);
  sensor_input_.timestamp_s = time.seconds();
  sensor_input_.has_cycle = true;
  sensor_input_.cycle = cycle_counter_++;

  if (!estimator_->update(dt, sensor_input_)) {
    RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 1000,
                         "StateEstimator update failed: %s", estimator_->debugState().status_message.c_str());
    return return_type::OK;
  }

  handleExternalOdometry(period);
  publishOutputs(time, estimator_->debugState());
  ++tick_counter_;
  return return_type::OK;
}

void StateEstimatorController::publishOutputs(const rclcpp::Time& time,
                                              const legged_estimation_adapters::DebugState& dbg) {
  if (tf_rt_pub_ && tf_rt_pub_->trylock()) {
    auto& tf = tf_rt_pub_->msg_.transforms[0];
    tf.header.stamp = time;
    tf.header.frame_id = odom_frame_id_;
    tf.child_frame_id = base_name_;
    tf.transform.translation.x = dbg.base_position.x();
    tf.transform.translation.y = dbg.base_position.y();
    tf.transform.translation.z = dbg.base_position.z();
    tf.transform.rotation.x = dbg.base_orientation.x();
    tf.transform.rotation.y = dbg.base_orientation.y();
    tf.transform.rotation.z = dbg.base_orientation.z();
    tf.transform.rotation.w = dbg.base_orientation.w();
    tf_rt_pub_->unlockAndPublish();
  }

  if (joint_rt_pub_ && joint_rt_pub_->trylock()) {
    auto& js = joint_rt_pub_->msg_;
    js.header.stamp = time;
    const auto& q = joints_->getPositions();
    const auto& v = joints_->getVelocities();
    const auto& tau = joints_->getTorques();
    for (std::size_t i = 0; i < js.name.size(); ++i) {
      js.position[i] = q[static_cast<Eigen::Index>(i)];
      js.velocity[i] = v[static_cast<Eigen::Index>(i)];
      js.effort[i] = tau[static_cast<Eigen::Index>(i)];
    }
    joint_rt_pub_->unlockAndPublish();
  }

  if (odom_rt_pub_ && odom_rt_pub_->trylock()) {
    auto& od = odom_rt_pub_->msg_;
    od.header.stamp = time;
    od.header.frame_id = odom_frame_id_;
    od.child_frame_id = base_name_;
    od.pose.pose.position.x = dbg.base_position.x();
    od.pose.pose.position.y = dbg.base_position.y();
    od.pose.pose.position.z = dbg.base_position.z();
    od.pose.pose.orientation.x = dbg.base_orientation.x();
    od.pose.pose.orientation.y = dbg.base_orientation.y();
    od.pose.pose.orientation.z = dbg.base_orientation.z();
    od.pose.pose.orientation.w = dbg.base_orientation.w();
    od.twist.twist.linear.x = dbg.base_velocity_local.x();
    od.twist.twist.linear.y = dbg.base_velocity_local.y();
    od.twist.twist.linear.z = dbg.base_velocity_local.z();
    const auto& v = leggedModel_->getGeneralizedVelocity();
    od.twist.twist.angular.x = v(3);
    od.twist.twist.angular.y = v(4);
    od.twist.twist.angular.z = v(5);
    odom_rt_pub_->unlockAndPublish();
  }

  if (publish_wrenches_) {
    const std::size_t n = std::min(wrench_rt_pubs_.size(), dbg.contact_wrenches.size());
    for (std::size_t i = 0; i < n; ++i) {
      auto& pub = wrench_rt_pubs_[i];
      if (pub && pub->trylock()) {
        auto& msg = pub->msg_;
        msg.header.stamp = time;
        msg.header.frame_id = odom_frame_id_;
        msg.wrench.force.x = dbg.contact_wrenches[i](0);
        msg.wrench.force.y = dbg.contact_wrenches[i](1);
        msg.wrench.force.z = dbg.contact_wrenches[i](2);
        msg.wrench.torque.x = dbg.contact_wrenches[i](3);
        msg.wrench.torque.y = dbg.contact_wrenches[i](4);
        msg.wrench.torque.z = dbg.contact_wrenches[i](5);
        pub->unlockAndPublish();
      }
    }
  }

  if (diag_rt_pub_ && (tick_counter_ % static_cast<std::uint64_t>(diagnostics_decimation_) == 0) &&
      diag_rt_pub_->trylock()) {
    auto& arr = diag_rt_pub_->msg_;
    arr.header.stamp = time;
    arr.status.resize(1);
    auto& st = arr.status[0];
    st.name = "state_estimator";
    st.hardware_id = base_name_;
    st.level = dbg.ready ? diagnostic_msgs::msg::DiagnosticStatus::OK
                         : diagnostic_msgs::msg::DiagnosticStatus::WARN;
    st.message = dbg.status_message;
    st.values.clear();
    auto add_kv = [&](const std::string& k, const std::string& val) {
      diagnostic_msgs::msg::KeyValue kv;
      kv.key = k;
      kv.value = val;
      st.values.push_back(std::move(kv));
    };
    add_kv("estimator_type", estimator_type_);
    add_kv("ready", dbg.ready ? "true" : "false");
    add_kv("solver_iterations", std::to_string(dbg.solver_iterations));
    add_kv("step_ms", fmt_double(dbg.step_seconds * 1e3, 3));
    add_kv("gyro_bias_x", fmt_double(dbg.gyro_bias.x(), 6));
    add_kv("gyro_bias_y", fmt_double(dbg.gyro_bias.y(), 6));
    add_kv("gyro_bias_z", fmt_double(dbg.gyro_bias.z(), 6));
    add_kv("accel_bias_x", fmt_double(dbg.accel_bias.x(), 5));
    add_kv("accel_bias_y", fmt_double(dbg.accel_bias.y(), 5));
    add_kv("accel_bias_z", fmt_double(dbg.accel_bias.z(), 5));
    for (std::size_t i = 0; i < dbg.contact_names.size() && i < dbg.contact_probabilities.size(); ++i) {
      add_kv("contact_" + dbg.contact_names[i] + "_prob", fmt_double(dbg.contact_probabilities[i], 3));
    }
    diag_rt_pub_->unlockAndPublish();
  }
}

}  // namespace legged_estimation_controllers

PLUGINLIB_EXPORT_CLASS(legged_estimation_controllers::StateEstimatorController,
                       controller_interface::ChainableControllerInterface)
