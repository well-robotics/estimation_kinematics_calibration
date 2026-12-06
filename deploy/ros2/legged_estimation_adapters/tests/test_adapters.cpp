#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include <legged_model/LeggedModel.h>
#include <pinocchio/math/rpy.hpp>

#include "legged_estimation_adapters/FrameBridge.hpp"
#include "legged_estimation_adapters/LeggedEstimatorAdapter.hpp"
#include "legged_estimation_adapters/LkfAdapter.hpp"

namespace {

using namespace legged_estimation_adapters;

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("Cannot open file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// Test 1: Exact rigid-body lever-arm circle test for FrameBridge (< 1e-14).
void test_frame_bridge_lever_arm() {
  const Eigen::Matrix3d R_PB = pinocchio::rpy::rpyToMatrix(-0.023, 0.027, -0.001);
  const Eigen::Vector3d p_PB(0.04525, 0.0, -0.08339);  // G1 pelvis -> imu_in_pelvis
  FrameBridge bridge(R_PB, p_PB);

  // Rigid body undergoing translation + arbitrary 3D rotation
  const Eigen::Vector3d p_WP_true(1.23, -0.45, 0.78);
  const Eigen::Matrix3d R_WP_true = pinocchio::rpy::rpyToMatrix(0.25, -0.18, 1.05);
  const Eigen::Vector3d v_P_true(0.8, -0.3, 0.15);
  const Eigen::Vector3d w_P_true(0.4, -0.7, 1.2);

  // Forward kinematics of IMU frame B from ground-truth root P:
  const Eigen::Matrix3d R_WB = R_WP_true * R_PB;
  const Eigen::Vector3d p_WB = p_WP_true + R_WP_true * p_PB;
  const Eigen::Vector3d v_WB = R_WP_true * (v_P_true + w_P_true.cross(p_PB));
  const Eigen::Vector3d w_B = R_PB.transpose() * w_P_true;

  const FrameBridge::RootState rec = bridge.imuToRoot(p_WB, v_WB, R_WB, w_B);
  const double err_p = (rec.p_WP - p_WP_true).lpNorm<Eigen::Infinity>();
  const double err_R = (rec.R_WP - R_WP_true).lpNorm<Eigen::Infinity>();
  const double err_v = (rec.v_P - v_P_true).lpNorm<Eigen::Infinity>();
  const double err_w = (rec.w_P - w_P_true).lpNorm<Eigen::Infinity>();

  std::cout << "[FrameBridge] max errors: dp=" << err_p << " dR=" << err_R << " dv=" << err_v
            << " dw=" << err_w << "\n";
  if (!(err_p < 1e-14 && err_R < 1e-14 && err_v < 1e-14 && err_w < 1e-14)) {
    throw std::runtime_error("FrameBridge lever-arm test failed!");
  }
}

// Test 2: Shared LeggedModel non-pollution + standby pose + active transition for G1 & B1.
void test_adapters_on_robot(const std::string& repo_root, const std::string& robot_name,
                            const std::string& base_name, const std::vector<std::string>& ee3,
                            const std::vector<std::string>& ee6) {
  const std::string robot_yaml = repo_root + "/robots/" + robot_name + "/robot.yaml";
  const std::string est_yaml = repo_root + "/robots/" + robot_name + "/estimation.yaml";
  legged::online::RobotConfig rcfg = legged::online::load_robot_config(robot_yaml);
  const std::string urdf_xml = slurp(rcfg.urdf_path);

  auto model = std::make_shared<legged::LeggedModel>(urdf_xml);
  model->setBaseNames(base_name);
  model->setEndEffectorNames(ee3, ee6);

  // Snapshot original Pinocchio model properties to verify zero mutation.
  const Eigen::VectorXd orig_armature = model->getPinModel().armature;
  const Eigen::Vector3d orig_gravity = model->getPinModel().gravity.linear();
  const auto orig_nframes = model->getPinModel().nframes;
  const auto orig_inertia1_mass = model->getPinModel().inertias[1].mass();

  // Short still window & synthetic stance thresholds for unit test.
  rcfg.startup_still_s = 0.04;
  rcfg.frontend.load_shares.reset();
  rcfg.frontend.enter_n = -1000.0;
  rcfg.frontend.leave_n = -1000.0;
  rcfg.frontend.probability_center_n = -500.0;
  rcfg.frontend.probability_scale_n = 15.0;

  const auto est_cfg =
      legged::online::load_estimation_config(est_yaml, legged::online::ModelFamily::kHartley, "calibrated");
  legged::online::EstimatorOptions opts;
  opts.kind = legged::online::EstimatorKind::kHartleyInMhe;
  opts.horizon = 10;

  LeggedEstimatorAdapter adapter(model, rcfg, est_cfg, opts);
  adapter.reset();

  const int still_n = legged::online::whole_steps(rcfg.startup_still_s, rcfg.dt_s, "unit");
  SensorInput in;
  const auto nj = static_cast<Eigen::Index>(model->getNumJoints());
  in.joint_positions = Eigen::VectorXd::Zero(nj);
  in.joint_velocities = Eigen::VectorXd::Zero(nj);
  in.joint_efforts = Eigen::VectorXd::Zero(nj);
  in.imu_quaternion = Eigen::Quaterniond::Identity();
  in.imu_angular_velocity = Eigen::Vector3d::Zero();
  in.imu_linear_acceleration = Eigen::Vector3d(0.0, 0.0, 9.81);

  for (int k = 0; k < still_n + 25; ++k) {
    in.joint_positions(0) = 1e-4 * std::sin(0.01 * k);
    in.timestamp_s = k * rcfg.dt_s;
    in.has_cycle = true;
    in.cycle = k;
    if (!adapter.update(rcfg.dt_s, in)) {
      throw std::runtime_error("LeggedEstimatorAdapter::update failed on " + robot_name);
    }
    if (k < still_n) {
      if (adapter.isReady()) throw std::runtime_error("Should not be ready during still window");
      // Standby height must be finite and positive.
      if (!(std::isfinite(model->getGeneralizedPosition()(2)) && model->getGeneralizedPosition()(2) > 0.1)) {
        throw std::runtime_error("Standby pose height invalid on " + robot_name);
      }
    } else {
      if (!adapter.isReady()) throw std::runtime_error("Should be ready after still window");
      if (!model->getGeneralizedPosition().allFinite() || !model->getGeneralizedVelocity().allFinite()) {
        throw std::runtime_error("Non-finite LeggedModel state on " + robot_name);
      }
    }
  }

  // Verify shared LeggedModel Pinocchio model was NEVER mutated!
  if (!model->getPinModel().armature.isApprox(orig_armature, 0.0) ||
      !model->getPinModel().gravity.linear().isApprox(orig_gravity, 0.0) ||
      model->getPinModel().nframes != orig_nframes ||
      model->getPinModel().inertias[1].mass() != orig_inertia1_mass) {
    throw std::runtime_error("Shared LeggedModel Pinocchio model was mutated!");
  }

  // Also test LkfAdapter on the same shared LeggedModel.
  LkfAdapter lkf(model);
  lkf.reset();
  for (int k = 0; k < 20; ++k) {
    if (!lkf.update(rcfg.dt_s, in)) {
      throw std::runtime_error("LkfAdapter::update failed on " + robot_name);
    }
  }
  lkf.updatePositionMeasurement(rcfg.dt_s, Eigen::Vector3d(0.0, 0.0, model->getGeneralizedPosition()(2)));
  if (!lkf.isReady() || !model->getGeneralizedPosition().allFinite()) {
    throw std::runtime_error("LkfAdapter produced invalid state on " + robot_name);
  }
  std::cout << "[" << robot_name << "] LeggedEstimatorAdapter (z=" << model->getGeneralizedPosition()(2)
            << " m) & LkfAdapter & non-pollution checks PASSED\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string repo_root;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--repo-root" && i + 1 < argc) {
      repo_root = argv[++i];
    }
  }
  if (repo_root.empty()) {
    std::cerr << "Usage: test_adapters --repo-root <path>\n";
    return 2;
  }
  try {
    test_frame_bridge_lever_arm();
    test_adapters_on_robot(repo_root, "g1_29dof", "pelvis", {}, {"LL_FOOT", "LR_FOOT"});
    test_adapters_on_robot(repo_root, "b1", "trunk", {"FR_foot", "FL_foot", "RR_foot", "RL_foot"}, {});
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
