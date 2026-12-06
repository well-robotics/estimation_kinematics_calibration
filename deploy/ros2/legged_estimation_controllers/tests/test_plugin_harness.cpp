#ifdef __FAST_MATH__
#error "-ffast-math must not be enabled in test_plugin_harness"
#endif

// In-process class_loader + pluginlib lifecycle harness mirroring controller_manager's exact sequence:
//   init -> configure -> export_state_interfaces -> assign_interfaces -> activate -> update -> deactivate
// Verifies:
//   1. Plugin loads cleanly via class_loader (and optionally pluginlib ament index) as ChainableControllerInterface.
//   2. Exported interface is named "state_estimator/legged_model".
//   3. Decoding the 64-bit LeggedModel::SharedPtr* from StateInterface's double slot succeeds
//      and yields the exact live LeggedModel written by the plugin (verifying -fno-fast-math).
//   4. All 5 estimator types ("lkf", "hartley_inmhe", "bloesch_mhe", "hartley_inekf", "bloesch_ekf")
//      run cleanly and update LeggedModel's generalized state (q, v).
//   5. Optional --trace <LEGTRC01.bin> replays a real recorded G1 take end-to-end through the plugin,
//      verifying still-window completion and live dynamic tracking on the exported LeggedModel.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <class_loader/class_loader.hpp>
#include <controller_interface/chainable_controller_interface.hpp>
#include <controller_interface/controller_interface.hpp>
#include <hardware_interface/handle.hpp>
#include <hardware_interface/loaned_command_interface.hpp>
#include <hardware_interface/loaned_state_interface.hpp>
#include <legged_model/LeggedModel.h>
#include <lifecycle_msgs/msg/state.hpp>
#include <pluginlib/class_loader.hpp>
#include <rclcpp/rclcpp.hpp>

namespace {

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("Cannot open file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

template <typename T>
void read_pod(std::ifstream& f, T& out) {
  f.read(reinterpret_cast<char*>(&out), sizeof(T));
  if (!f) throw std::runtime_error("Unexpected EOF in trace");
}

std::string read_str(std::ifstream& f) {
  std::uint32_t len = 0;
  read_pod(f, len);
  std::string s(len, '\0');
  f.read(s.data(), static_cast<std::streamsize>(len));
  if (!f) throw std::runtime_error("Unexpected EOF in trace string");
  return s;
}

template <typename T>
std::vector<T> read_vec(std::ifstream& f, std::size_t n) {
  std::vector<T> v(n);
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
  if (!f) throw std::runtime_error("Unexpected EOF in trace array");
  return v;
}

void write_temp_params(const std::string& path, const std::string& estimator_type, const std::string& robot_yaml,
                       const std::string& est_yaml, double still_override, const double* rpy_override = nullptr) {
  std::ofstream out(path);
  out << "state_estimator:\n"
      << "  ros__parameters:\n"
      << "    model:\n"
      << "      base_name: \"pelvis\"\n"
      << "      six_dof_contact_names: [\"LL_FOOT\", \"LR_FOOT\"]\n"
      << "    imu_sensor_name: \"base_imu\"\n"
      << "    publish_tf: false\n"
      << "    publish_joint_states: false\n"
      << "    publish_odom: false\n"
      << "    publish_wrenches: false\n"
      << "    publish_diagnostics: false\n"
      << "    estimator:\n"
      << "      type: \"" << estimator_type << "\"\n"
      << "      robot_config: \"" << robot_yaml << "\"\n"
      << "      estimation_config: \"" << est_yaml << "\"\n"
      << "      horizon: 10\n";
  if (still_override > 0.0) {
    out << std::fixed << std::setprecision(4) << "      startup_still_s_override: " << still_override << "\n";
  }
  if (rpy_override != nullptr) {
    out << std::setprecision(15) << "      imu_mounting_rpy_override: [" << rpy_override[0] << ", " << rpy_override[1]
        << ", " << rpy_override[2] << "]\n";
  }
}

legged::LeggedModel::SharedPtr decode_exported_model(
    const std::vector<hardware_interface::StateInterface::ConstSharedPtr>& exported) {
  if (exported.size() != 1 || exported[0]->get_name() != "state_estimator/legged_model") {
    throw std::runtime_error("Expected exported state interface 'state_estimator/legged_model', got count=" +
                             std::to_string(exported.size()));
  }
  const auto raw_opt = exported[0]->get_optional();
  if (!raw_opt.has_value()) {
    throw std::runtime_error("Exported legged_model StateInterface returned empty optional");
  }
  const double raw_val = *raw_opt;
  legged::LeggedModel::SharedPtr* model_ptr_slot = nullptr;
  static_assert(sizeof(model_ptr_slot) == sizeof(double), "64-bit pointer required");
  std::memcpy(&model_ptr_slot, &raw_val, sizeof(double));
  if (model_ptr_slot == nullptr || *model_ptr_slot == nullptr) {
    throw std::runtime_error("Decoded LeggedModel::SharedPtr* is null (subnormal double flushed?)");
  }
  return *model_ptr_slot;
}

void run_lifecycle_test(class_loader::ClassLoader& loader, const std::string& urdf_xml,
                        const std::string& estimator_type, const std::string& robot_yaml,
                        const std::string& est_yaml) {
  const std::string params_file = "/tmp/test_se_params_" + estimator_type + ".yaml";
  write_temp_params(params_file, estimator_type, robot_yaml, est_yaml, 0.04);

  auto controller = loader.createInstance<controller_interface::ChainableControllerInterface>(
      "legged_estimation_controllers::StateEstimatorController");

  auto options = controller->define_custom_node_options();
  options.arguments({"--ros-args", "--params-file", params_file});

  if (controller->init("state_estimator", urdf_xml, 500, "", options) != controller_interface::return_type::OK) {
    throw std::runtime_error("init() failed for " + estimator_type);
  }
  if (controller->configure().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE) {
    throw std::runtime_error("configure() failed for " + estimator_type);
  }

  auto exported = controller->export_state_interfaces();
  const auto model = decode_exported_model(exported);
  if (model->getBaseName() != "pelvis" || model->getNumJoints() != 29) {
    throw std::runtime_error("Decoded LeggedModel metadata mismatch");
  }

  const auto cfg = controller->state_interface_configuration();
  std::vector<double> values(cfg.names.size(), 0.0);
  std::vector<std::shared_ptr<hardware_interface::StateInterface>> owned;
  std::vector<hardware_interface::LoanedStateInterface> loans;
  owned.reserve(cfg.names.size());
  for (std::size_t i = 0; i < cfg.names.size(); ++i) {
    const auto& full = cfg.names[i];
    const auto slash = full.rfind('/');
    const std::string iface = full.substr(slash + 1);
    if (iface == "orientation.w") values[i] = 1.0;
    if (iface == "linear_acceleration.z") values[i] = 9.81;
    owned.push_back(std::make_shared<hardware_interface::StateInterface>(full.substr(0, slash), iface, &values[i]));
  }
  for (auto& s : owned) loans.emplace_back(s);
  controller->assign_interfaces({}, std::move(loans));

  if (controller->get_node()->activate().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
    throw std::runtime_error("activate() failed for " + estimator_type);
  }

  const rclcpp::Duration period = rclcpp::Duration::from_nanoseconds(2000000);
  for (int k = 0; k < 40; ++k) {
    const rclcpp::Time t(static_cast<std::int64_t>(k) * 2000000LL, RCL_ROS_TIME);
    if (controller->update(t, period) != controller_interface::return_type::OK) {
      throw std::runtime_error("update() failed at tick " + std::to_string(k) + " for " + estimator_type);
    }
  }

  const auto& q = model->getGeneralizedPosition();
  const auto& v = model->getGeneralizedVelocity();
  if (!q.allFinite() || !v.allFinite() || !(q(2) > 0.1 && q(2) < 2.0)) {
    throw std::runtime_error("Invalid LeggedModel state after update for " + estimator_type +
                             " (z=" + std::to_string(q(2)) + ")");
  }

  if (controller->get_node()->deactivate().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE) {
    throw std::runtime_error("deactivate() failed for " + estimator_type);
  }
  std::cout << "[plugin_harness] estimator=" << estimator_type << " PASSED (exported legged_model OK, z=" << q(2)
            << " m)\n";
}

void run_real_trace_through_plugin(const std::string& plugin_path, const std::string& repo_root,
                                   const std::string& trace_path, bool check_pluginlib) {
  std::ifstream f(trace_path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open trace: " + trace_path);
  char magic[8];
  f.read(magic, 8);
  if (std::memcmp(magic, "LEGTRC01", 8) != 0) throw std::runtime_error("Bad trace magic");
  const std::string dataset = read_str(f);
  const std::string robot_name = read_str(f);
  std::int32_t total_steps = 0, still_steps = 0, n = 0, m = 0;
  read_pod(f, total_steps);
  read_pod(f, still_steps);
  read_pod(f, n);
  read_pod(f, m);
  double dt = 0.0, still_s = 0.0, ref_scale = 0.0, ref_load = 0.0;
  read_pod(f, dt);
  read_pod(f, still_s);
  read_pod(f, ref_scale);
  read_pod(f, ref_load);
  double rpy[3];
  read_pod(f, rpy[0]);
  read_pod(f, rpy[1]);
  read_pod(f, rpy[2]);

  const std::size_t T = static_cast<std::size_t>(total_steps);
  const auto t_arr = read_vec<double>(f, T);
  const auto q_arr = read_vec<double>(f, T * n);
  const auto qd_arr = read_vec<double>(f, T * n);
  const auto tau_arr = read_vec<double>(f, T * n);
  const auto acc_arr = read_vec<double>(f, T * 3);
  const auto gyro_arr = read_vec<double>(f, T * 3);

  const std::string robot_yaml = repo_root + "/robots/" + robot_name + "/robot.yaml";
  const std::string est_yaml = repo_root + "/robots/" + robot_name + "/estimation.yaml";
  const std::string urdf_xml = slurp(repo_root + "/robots/" + robot_name + "/urdf/g1/main.urdf");

  std::unique_ptr<pluginlib::ClassLoader<controller_interface::ChainableControllerInterface>> pl_loader;
  std::unique_ptr<class_loader::ClassLoader> cl_loader;
  if (check_pluginlib) {
    pl_loader = std::make_unique<pluginlib::ClassLoader<controller_interface::ChainableControllerInterface>>(
        "controller_interface", "controller_interface::ChainableControllerInterface");
  } else {
    cl_loader = std::make_unique<class_loader::ClassLoader>(plugin_path, false);
  }

  for (const char* est_cstr : {"hartley_inmhe", "hartley_inekf", "bloesch_mhe"}) {
    const std::string est_type(est_cstr);
    const std::string params_file = "/tmp/test_se_trace_" + est_type + ".yaml";
    write_temp_params(params_file, est_type, robot_yaml, est_yaml, -1.0, rpy);

    std::shared_ptr<controller_interface::ChainableControllerInterface> controller =
        check_pluginlib
            ? pl_loader->createSharedInstance("legged_estimation_controllers/StateEstimator")
            : cl_loader->createInstance<controller_interface::ChainableControllerInterface>(
                  "legged_estimation_controllers::StateEstimatorController");

    auto options = controller->define_custom_node_options();
    options.arguments({"--ros-args", "--params-file", params_file});
    if (controller->init("state_estimator", urdf_xml, 500, "", options) != controller_interface::return_type::OK) {
      throw std::runtime_error("init failed in trace replay for " + est_type);
    }
    if (controller->configure().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE) {
      throw std::runtime_error("configure failed in trace replay for " + est_type);
    }
    auto exported = controller->export_state_interfaces();
    const auto model = decode_exported_model(exported);

    const auto cfg = controller->state_interface_configuration();
    std::vector<double> values(cfg.names.size(), 0.0);
    std::vector<std::shared_ptr<hardware_interface::StateInterface>> owned;
    std::vector<hardware_interface::LoanedStateInterface> loans;
    owned.reserve(cfg.names.size());

    // Map each state interface name to (channel, index)
    const auto model_joints = model->getJointNames();
    std::vector<int> slot_kind(cfg.names.size(), -1);  // 0:q, 1:qd, 2:tau, 3:acc, 4:gyro, 5:quat
    std::vector<int> slot_idx(cfg.names.size(), 0);
    for (std::size_t i = 0; i < cfg.names.size(); ++i) {
      const auto& full = cfg.names[i];
      const auto slash = full.rfind('/');
      const std::string prefix = full.substr(0, slash);
      const std::string iface = full.substr(slash + 1);
      auto it = std::find(model_joints.begin(), model_joints.end(), prefix);
      if (it != model_joints.end()) {
        const int j = static_cast<int>(it - model_joints.begin());
        slot_kind[i] = (iface == "position") ? 0 : (iface == "velocity") ? 1 : 2;
        slot_idx[i] = j;
      } else if (iface.rfind("linear_acceleration.", 0) == 0) {
        slot_kind[i] = 3;
        slot_idx[i] = (iface.back() == 'x') ? 0 : (iface.back() == 'y') ? 1 : 2;
      } else if (iface.rfind("angular_velocity.", 0) == 0) {
        slot_kind[i] = 4;
        slot_idx[i] = (iface.back() == 'x') ? 0 : (iface.back() == 'y') ? 1 : 2;
      } else if (iface.rfind("orientation.", 0) == 0) {
        slot_kind[i] = 5;
        slot_idx[i] = (iface.back() == 'w') ? 3 : 0;
        if (iface.back() == 'w') values[i] = 1.0;
      }
      owned.push_back(std::make_shared<hardware_interface::StateInterface>(prefix, iface, &values[i]));
    }
    for (auto& s : owned) loans.emplace_back(s);
    controller->assign_interfaces({}, std::move(loans));
    if (controller->get_node()->activate().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
      throw std::runtime_error("activate failed in trace replay for " + est_type);
    }

    const rclcpp::Duration period = rclcpp::Duration::from_nanoseconds(static_cast<std::int64_t>(std::llround(dt * 1e9)));
    for (std::size_t k = 0; k < T; ++k) {
      for (std::size_t i = 0; i < cfg.names.size(); ++i) {
        switch (slot_kind[i]) {
          case 0: values[i] = q_arr[k * n + slot_idx[i]]; break;
          case 1: values[i] = qd_arr[k * n + slot_idx[i]]; break;
          case 2: values[i] = tau_arr[k * n + slot_idx[i]]; break;
          case 3: values[i] = acc_arr[k * 3 + slot_idx[i]]; break;
          case 4: values[i] = gyro_arr[k * 3 + slot_idx[i]]; break;
          default: break;
        }
      }
      const rclcpp::Time t(static_cast<std::int64_t>(std::llround(t_arr[k] * 1e9)), RCL_ROS_TIME);
      if (controller->update(t, period) != controller_interface::return_type::OK) {
        throw std::runtime_error("update failed in trace replay at k=" + std::to_string(k));
      }
    }

    const auto& q = model->getGeneralizedPosition();
    const auto& v = model->getGeneralizedVelocity();
    const double xy_disp = std::hypot(q(0), q(1));
    if (!q.allFinite() || !v.allFinite() || !(xy_disp > 1.0) || !(q(2) > 0.4 && q(2) < 1.3)) {
      throw std::runtime_error("Real G1 trace replay produced unexpected root pose for " + est_type);
    }
    controller->get_node()->deactivate();
    std::cout << "[plugin_trace_replay] " << (check_pluginlib ? "pluginlib" : "class_loader")
              << " estimator=" << est_type << " dataset=" << dataset << " (" << T << " ticks) PASSED -> "
              << "pelvis p=[" << q(0) << ", " << q(1) << ", " << q(2) << "] m\n";
  }
}

// Verifies drop-in binary ABI interoperability with the official legged_controllers/StandbyController
// plugin: chains our StateEstimator's exported "state_estimator/legged_model" directly into
// StandbyController and steps both controllers together at 500 Hz.
void run_official_standby_interop(const std::string& urdf_xml, const std::string& robot_yaml,
                                  const std::string& est_yaml) {
  pluginlib::ClassLoader<controller_interface::ChainableControllerInterface> chain_loader(
      "controller_interface", "controller_interface::ChainableControllerInterface");
  pluginlib::ClassLoader<controller_interface::ControllerInterface> ctrl_loader(
      "controller_interface", "controller_interface::ControllerInterface");

  if (!ctrl_loader.isClassAvailable("legged_controllers/StandbyController")) {
    std::cout << "[standby_interop] skipped (legged_controllers/StandbyController not installed)\n";
    return;
  }

  const std::string params_file = "/tmp/test_se_standby_interop.yaml";
  {
    std::ofstream pf(params_file);
    pf << "state_estimator:\n"
       << "  ros__parameters:\n"
       << "    model:\n"
       << "      base_name: \"pelvis\"\n"
       << "      six_dof_contact_names: [\"LL_FOOT\", \"LR_FOOT\"]\n"
       << "    publish_tf: false\n"
       << "    publish_joint_states: false\n"
       << "    publish_odom: false\n"
       << "    publish_wrenches: false\n"
       << "    publish_diagnostics: false\n"
       << "    estimator:\n"
       << "      type: \"hartley_inmhe\"\n"
       << "      robot_config: \"" << robot_yaml << "\"\n"
       << "      estimation_config: \"" << est_yaml << "\"\n"
       << "      horizon: 10\n"
       << "standby_controller:\n"
       << "  ros__parameters:\n"
       << "    joint_names: [left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint, left_knee_joint, "
       << "left_ankle_pitch_joint, left_ankle_roll_joint, right_hip_pitch_joint, right_hip_roll_joint, "
       << "right_hip_yaw_joint, right_knee_joint, right_ankle_pitch_joint, right_ankle_roll_joint, "
       << "waist_yaw_joint, waist_roll_joint, waist_pitch_joint, left_shoulder_pitch_joint, "
       << "left_shoulder_roll_joint, left_shoulder_yaw_joint, left_elbow_joint, left_wrist_roll_joint, "
       << "left_wrist_pitch_joint, left_wrist_yaw_joint, right_shoulder_pitch_joint, right_shoulder_roll_joint, "
       << "right_shoulder_yaw_joint, right_elbow_joint, right_wrist_roll_joint, right_wrist_pitch_joint, "
       << "right_wrist_yaw_joint]\n"
       << "    default_position: [-0.312,0.0,0.0,0.669,-0.363,0.0,-0.312,0.0,0.0,0.669,-0.363,0.0,0.0,0.0,0.0,"
       << "0.2,0.2,0.0,0.6,0.0,0.0,0.0,0.2,-0.2,0.0,0.6,0.0,0.0,0.0]\n"
       << "    kp: [350.0,200.0,200.0,300.0,300.0,150.0,350.0,200.0,200.0,300.0,300.0,150.0,200.0,200.0,200.0,"
       << "40.0,40.0,40.0,40.0,40.0,40.0,40.0,40.0,40.0,40.0,40.0,40.0,40.0,40.0]\n"
       << "    kd: [5.0,5.0,5.0,10.0,5.0,5.0,5.0,5.0,5.0,10.0,5.0,5.0,5.0,5.0,5.0,"
       << "3.0,3.0,3.0,3.0,3.0,3.0,3.0,3.0,3.0,3.0,3.0,3.0,3.0,3.0]\n";
  }

  auto se = chain_loader.createSharedInstance("legged_estimation_controllers/StateEstimator");
  auto sb = ctrl_loader.createSharedInstance("legged_controllers/StandbyController");

  auto se_opts = se->define_custom_node_options();
  se_opts.arguments({"--ros-args", "--params-file", params_file});
  if (se->init("state_estimator", urdf_xml, 500, "", se_opts) != controller_interface::return_type::OK) {
    throw std::runtime_error("standby_interop: state_estimator init failed");
  }
  if (se->configure().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE) {
    throw std::runtime_error("standby_interop: state_estimator configure failed");
  }
  auto se_exported = se->export_state_interfaces();
  const auto se_cfg = se->state_interface_configuration();
  std::vector<double> se_vals(se_cfg.names.size(), 0.0);
  std::vector<std::shared_ptr<hardware_interface::StateInterface>> se_owned;
  std::vector<hardware_interface::LoanedStateInterface> se_loans;
  for (std::size_t i = 0; i < se_cfg.names.size(); ++i) {
    const auto slash = se_cfg.names[i].rfind('/');
    const std::string iface = se_cfg.names[i].substr(slash + 1);
    if (iface == "orientation.w") se_vals[i] = 1.0;
    if (iface == "linear_acceleration.z") se_vals[i] = 9.81;
    se_owned.push_back(std::make_shared<hardware_interface::StateInterface>(
        se_cfg.names[i].substr(0, slash), iface, &se_vals[i]));
  }
  for (auto& s : se_owned) se_loans.emplace_back(s);
  se->assign_interfaces({}, std::move(se_loans));
  if (se->get_node()->activate().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
    throw std::runtime_error("standby_interop: state_estimator activate failed");
  }

  auto sb_opts = sb->define_custom_node_options();
  sb_opts.arguments({"--ros-args", "--params-file", params_file});
  if (sb->init("standby_controller", urdf_xml, 500, "", sb_opts) != controller_interface::return_type::OK) {
    throw std::runtime_error("standby_interop: standby_controller init failed");
  }
  if (sb->configure().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE) {
    throw std::runtime_error("standby_interop: standby_controller configure failed");
  }
  const auto sb_cmd_cfg = sb->command_interface_configuration();
  std::vector<double> cmd_vals(sb_cmd_cfg.names.size(), 0.0);
  std::vector<std::shared_ptr<hardware_interface::CommandInterface>> cmd_owned;
  std::vector<hardware_interface::LoanedCommandInterface> cmd_loans;
  for (std::size_t i = 0; i < sb_cmd_cfg.names.size(); ++i) {
    const auto slash = sb_cmd_cfg.names[i].rfind('/');
    cmd_owned.push_back(std::make_shared<hardware_interface::CommandInterface>(
        sb_cmd_cfg.names[i].substr(0, slash), sb_cmd_cfg.names[i].substr(slash + 1), &cmd_vals[i]));
  }
  for (auto& c : cmd_owned) cmd_loans.emplace_back(c, []() {});

  std::vector<hardware_interface::LoanedStateInterface> sb_state_loans;
  sb_state_loans.emplace_back(std::const_pointer_cast<hardware_interface::StateInterface>(se_exported[0]));
  sb->assign_interfaces(std::move(cmd_loans), std::move(sb_state_loans));
  if (sb->get_node()->activate().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
    throw std::runtime_error("standby_interop: standby_controller activate failed");
  }

  const rclcpp::Duration period = rclcpp::Duration::from_nanoseconds(2000000);
  for (int k = 0; k < 15; ++k) {
    const rclcpp::Time t(static_cast<std::int64_t>(k) * 2000000LL, RCL_ROS_TIME);
    if (se->update(t, period) != controller_interface::return_type::OK) {
      throw std::runtime_error("standby_interop: se->update failed");
    }
    if (sb->update(t, period) != controller_interface::return_type::OK) {
      throw std::runtime_error("standby_interop: sb->update failed");
    }
  }
  sb->get_node()->deactivate();
  se->get_node()->deactivate();
  std::cout << "[standby_interop] OFFICIAL legged_controllers/StandbyController ABI interop PASSED "
            << "(chained state_estimator/legged_model OK, cmd_interfaces=" << cmd_vals.size() << ")\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string plugin_path;
  std::string repo_root;
  std::string trace_path;
  bool check_pluginlib = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--plugin" && i + 1 < argc) {
      plugin_path = argv[++i];
    } else if (arg == "--repo-root" && i + 1 < argc) {
      repo_root = argv[++i];
    } else if (arg == "--trace" && i + 1 < argc) {
      trace_path = argv[++i];
    } else if (arg == "--check-pluginlib") {
      check_pluginlib = true;
    }
  }
  if ((plugin_path.empty() && !check_pluginlib) || repo_root.empty()) {
    std::cerr << "Usage: test_plugin_harness --plugin <lib.so> --repo-root <dir> [--trace <file>] [--check-pluginlib]\n";
    return 2;
  }

  try {
    rclcpp::init(1, argv);
    const std::string robot_yaml = repo_root + "/robots/g1_29dof/robot.yaml";
    const std::string est_yaml = repo_root + "/robots/g1_29dof/estimation.yaml";
    const std::string urdf_xml = slurp(repo_root + "/robots/g1_29dof/urdf/g1/main.urdf");

    if (!plugin_path.empty()) {
      class_loader::ClassLoader loader(plugin_path, false);
      for (const char* kind_cstr : {"lkf", "hartley_inmhe", "bloesch_mhe", "hartley_inekf", "bloesch_ekf"}) {
        run_lifecycle_test(loader, urdf_xml, std::string(kind_cstr), robot_yaml, est_yaml);
      }
    }
    if (check_pluginlib) {
      run_official_standby_interop(urdf_xml, robot_yaml, est_yaml);
    }
    if (!trace_path.empty()) {
      run_real_trace_through_plugin(plugin_path, repo_root, trace_path, check_pluginlib);
    }
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    rclcpp::shutdown();
    return 1;
  }
}
