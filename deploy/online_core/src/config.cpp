#include "legged/online/config.hpp"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace legged::online {

namespace {

namespace fs = std::filesystem;

constexpr double kHoldAmbiguity = 0.05;

double read_finite(const YAML::Node& node, const std::string& where, bool positive = false) {
  if (!node || !node.IsScalar()) {
    throw std::runtime_error(where + ": expected scalar float");
  }
  const double v = node.as<double>();
  if (!std::isfinite(v) || (positive && !(v > 0.0))) {
    throw std::runtime_error(where + ": invalid float value");
  }
  return v;
}

Vec3 read_vec3(const YAML::Node& node, const std::string& where, bool positive = false) {
  if (!node || !node.IsSequence() || node.size() != 3) {
    throw std::runtime_error(where + ": expected 3-element sequence");
  }
  Vec3 out;
  for (int i = 0; i < 3; ++i) {
    out[i] = read_finite(node[i], where + "[" + std::to_string(i) + "]", positive);
  }
  return out;
}

std::string read_str(const YAML::Node& node, const std::string& where) {
  if (!node || !node.IsScalar()) {
    throw std::runtime_error(where + ": expected scalar string");
  }
  return node.as<std::string>();
}

void parse_noise_block(const YAML::Node& node, const std::string& where, ImuNoise& imu, SlipNoise& slip,
                       KinematicNoise& kin) {
  const YAML::Node n_imu = node["imu"];
  if (!n_imu) throw std::runtime_error(where + ": missing imu");
  imu.sigma2_a = read_vec3(n_imu["sigma2_a"], where + ".imu.sigma2_a", true);
  imu.sigma2_w = read_finite(n_imu["sigma2_w"], where + ".imu.sigma2_w", true);
  imu.sigma2_ba = read_finite(n_imu["sigma2_ba"], where + ".imu.sigma2_ba", true);
  imu.sigma2_bw = read_finite(n_imu["sigma2_bw"], where + ".imu.sigma2_bw", true);

  const YAML::Node n_slip = node["slip"];
  if (!n_slip) throw std::runtime_error(where + ": missing slip");
  slip.stance = read_vec3(n_slip["stance"], where + ".slip.stance", true);
  slip.swing = read_vec3(n_slip["swing"], where + ".slip.swing", true);

  const YAML::Node n_kin = node["kinematics"];
  if (!n_kin) throw std::runtime_error(where + ": missing kinematics");
  kin.sigma2_q = read_finite(n_kin["sigma2_q"], where + ".kinematics.sigma2_q", true);
  kin.sigma2_kin = read_vec3(n_kin["sigma2_kin"], where + ".kinematics.sigma2_kin", true);
}

}  // namespace

hartley::Noise EstimationConfig::to_hartley_noise() const {
  if (!(slip.stance[0] == slip.stance[1] && slip.stance[1] == slip.stance[2])) {
    throw std::runtime_error("Hartley's model requires an isotropic stance slip density");
  }
  hartley::Noise n{};
  for (int i = 0; i < 3; ++i) n.s2a[i] = imu.sigma2_a[i];
  n.s2w = imu.sigma2_w;
  n.s2bw = imu.sigma2_bw;
  n.s2ba = imu.sigma2_ba;
  n.s2c = slip.stance[0];
  return n;
}

bloesch::Noise EstimationConfig::to_bloesch_noise() const {
  bloesch::Noise n{};
  for (int i = 0; i < 3; ++i) {
    n.s2a[i] = imu.sigma2_a[i];
    n.stance[i] = slip.stance[i];
    n.swing[i] = slip.swing[i];
  }
  n.s2w = imu.sigma2_w;
  n.s2ba = imu.sigma2_ba;
  n.s2bw = imu.sigma2_bw;
  return n;
}

ModelFamily family_of(EstimatorKind kind) {
  switch (kind) {
    case EstimatorKind::kHartleyInMhe:
    case EstimatorKind::kHartleyInEkf:
      return ModelFamily::kHartley;
    case EstimatorKind::kBloeschMhe:
    case EstimatorKind::kBloeschEkf:
      return ModelFamily::kBloesch;
  }
  throw std::runtime_error("Unknown EstimatorKind");
}

EstimatorKind parse_estimator_kind(const std::string& name) {
  if (name == "hartley_inmhe") return EstimatorKind::kHartleyInMhe;
  if (name == "bloesch_mhe") return EstimatorKind::kBloeschMhe;
  if (name == "hartley_inekf") return EstimatorKind::kHartleyInEkf;
  if (name == "bloesch_ekf") return EstimatorKind::kBloeschEkf;
  throw std::runtime_error("Unknown estimator kind: " + name);
}

const char* estimator_kind_name(EstimatorKind kind) {
  switch (kind) {
    case EstimatorKind::kHartleyInMhe:
      return "hartley_inmhe";
    case EstimatorKind::kBloeschMhe:
      return "bloesch_mhe";
    case EstimatorKind::kHartleyInEkf:
      return "hartley_inekf";
    case EstimatorKind::kBloeschEkf:
      return "bloesch_ekf";
  }
  return "unknown";
}

int whole_steps(double t_s, double dt, const std::string& what) {
  const double x = t_s / dt;
  const double k = std::round(x);
  if (std::abs(x - k) > 1e-9) {
    std::ostringstream os;
    os << what << ": " << t_s << " s is not a whole number of " << dt << " s samples (" << x << ")";
    throw std::runtime_error(os.str());
  }
  return static_cast<int>(k);
}

int hold_offset(const ImuSpec& imu, double dt) {
  if (imu.hold == ImuHoldRule::kIntervalStart) {
    if (imu.lag_s != 0.0) {
      throw std::runtime_error("hold=interval_start requires lag_s == 0.0");
    }
    return 0;
  }
  const double x = imu.lag_s / dt + 0.5;
  if (std::abs((x - std::floor(x)) - 0.5) < kHoldAmbiguity) {
    throw std::runtime_error("IMU lag is ambiguous with respect to sample midpoint");
  }
  const int offset = static_cast<int>(std::llround(x));
  if (offset != 0 && offset != 1) {
    throw std::runtime_error("IMU hold offset must be 0 or 1");
  }
  return offset;
}

int enter_samples(const FrontendSpec& frontend, double dt, const std::string& where) {
  return whole_steps(frontend.enter_after_s, dt, where + " frontend.enter_after_s") + 1;
}

FrontendSpec frontend_at_load(const FrontendSpec& frontend, double load_n) {
  if (!frontend.load_shares.has_value()) {
    return frontend;
  }
  if (!(std::isfinite(load_n) && load_n > 0.0)) {
    throw std::runtime_error("Still-window load per contact must be positive and finite");
  }
  FrontendSpec out = frontend;
  const LoadShares& s = *frontend.load_shares;
  out.enter_n = s.enter * load_n;
  out.leave_n = s.leave * load_n;
  out.probability_center_n = s.probability_center * load_n;
  out.probability_scale_n = s.probability_scale * load_n;
  out.load_shares.reset();
  return out;
}

RobotConfig load_robot_config(const std::string& robot_yaml_path) {
  const fs::path yaml_path = fs::weakly_canonical(fs::path(robot_yaml_path));
  const fs::path dir = yaml_path.parent_path();
  const YAML::Node root = YAML::LoadFile(yaml_path.string());

  RobotConfig cfg;
  cfg.directory = dir.string();
  cfg.name = read_str(root["name"], "robot.yaml:name");
  const std::string urdf_rel = read_str(root["urdf"], "robot.yaml:urdf");
  cfg.urdf_path = (dir / urdf_rel).string();
  if (root["urdf_sha256"]) {
    cfg.urdf_sha256 = read_str(root["urdf_sha256"], "robot.yaml:urdf_sha256");
  }
  cfg.imu_frame = read_str(root["imu_frame"], "robot.yaml:imu_frame");

  const YAML::Node joints = root["joint_names"];
  if (!joints || !joints.IsSequence() || joints.size() == 0) {
    throw std::runtime_error("robot.yaml: joint_names must be a non-empty sequence");
  }
  std::unordered_set<std::string> seen_joints;
  for (std::size_t i = 0; i < joints.size(); ++i) {
    const std::string j = read_str(joints[i], "robot.yaml:joint_names");
    if (!seen_joints.insert(j).second) {
      throw std::runtime_error("robot.yaml: duplicate joint name: " + j);
    }
    cfg.joint_names.push_back(j);
  }

  const YAML::Node contacts = root["contacts"];
  if (!contacts || !contacts.IsSequence() || contacts.size() == 0) {
    throw std::runtime_error("robot.yaml: contacts must be a non-empty sequence");
  }
  if (static_cast<int>(contacts.size()) > kMaxContacts) {
    throw std::runtime_error("robot.yaml: contact count exceeds LEGGED_MAX_CONTACTS");
  }
  std::unordered_set<std::string> seen_contacts;
  for (std::size_t i = 0; i < contacts.size(); ++i) {
    const YAML::Node c = contacts[i];
    ContactSpec spec;
    spec.name = read_str(c["name"], "robot.yaml:contacts.name");
    if (!seen_contacts.insert(spec.name).second) {
      throw std::runtime_error("robot.yaml: duplicate contact name: " + spec.name);
    }
    spec.kind = read_str(c["kind"], "robot.yaml:contacts.kind");
    if (spec.kind != "point") {
      throw std::runtime_error("robot.yaml: only point contacts are supported, got " + spec.kind);
    }
    spec.frame = read_str(c["frame"], "robot.yaml:contacts.frame");
    spec.offset_frame = read_str(c["offset_frame"], "robot.yaml:contacts.offset_frame");
    spec.offset_m = read_vec3(c["offset_m"], "robot.yaml:contacts.offset_m");
    cfg.contacts.push_back(spec);
  }

  // imu section
  const YAML::Node imu = root["imu"];
  if (!imu) throw std::runtime_error("robot.yaml: missing imu section");
  cfg.imu.lag_s = read_finite(imu["lag_s"], "robot.yaml:imu.lag_s");
  const std::string hold_str = read_str(imu["hold"], "robot.yaml:imu.hold");
  if (hold_str == "nearest_to_midpoint") {
    cfg.imu.hold = ImuHoldRule::kNearestToMidpoint;
  } else if (hold_str == "interval_start") {
    cfg.imu.hold = ImuHoldRule::kIntervalStart;
  } else {
    throw std::runtime_error("robot.yaml: unknown imu.hold: " + hold_str);
  }
  const std::string scale_str = read_str(imu["accel_scale"], "robot.yaml:imu.accel_scale");
  if (scale_str == "still_window") {
    cfg.imu.accel_scale = AccelScaleRule::kStillWindow;
  } else if (scale_str == "none") {
    cfg.imu.accel_scale = AccelScaleRule::kNone;
  } else {
    throw std::runtime_error("robot.yaml: unknown imu.accel_scale: " + scale_str);
  }
  cfg.imu.mounting_rpy_rad = read_vec3(imu["mounting_rpy_rad"], "robot.yaml:imu.mounting_rpy_rad");

  // frontend section
  const YAML::Node fe = root["frontend"];
  if (!fe) throw std::runtime_error("robot.yaml: missing frontend section");
  cfg.frontend.gain_per_s = read_finite(fe["gain_per_s"], "robot.yaml:frontend.gain_per_s", true);
  const YAML::Node arm = fe["armature_kgm2"];
  if (!arm || !arm.IsMap()) {
    throw std::runtime_error("robot.yaml: frontend.armature_kgm2 must be a map");
  }
  for (const auto& kv : arm) {
    const std::string jname = kv.first.as<std::string>();
    const double val = read_finite(kv.second, "robot.yaml:frontend.armature_kgm2." + jname);
    if (val < 0.0) {
      throw std::runtime_error("robot.yaml: armature must be >= 0 for " + jname);
    }
    cfg.frontend.armature_kgm2[jname] = val;
  }
  const std::string norm_str = read_str(fe["normal"], "robot.yaml:frontend.normal");
  if (norm_str == "specific_force") {
    cfg.frontend.normal = FrontendNormalMode::kSpecificForce;
  } else if (norm_str == "specific_force_low_passed") {
    cfg.frontend.normal = FrontendNormalMode::kSpecificForceLowPassed;
  } else if (norm_str == "body_z") {
    cfg.frontend.normal = FrontendNormalMode::kBodyZ;
  } else {
    throw std::runtime_error("robot.yaml: unknown frontend.normal: " + norm_str);
  }
  cfg.frontend.enter_after_s = read_finite(fe["enter_after_s"], "robot.yaml:frontend.enter_after_s");
  if (cfg.frontend.enter_after_s < 0.0) {
    throw std::runtime_error("robot.yaml: frontend.enter_after_s must be >= 0");
  }
  cfg.frontend.probability_floor = read_finite(fe["probability_floor"], "robot.yaml:frontend.probability_floor", true);
  if (fe["load_shares"]) {
    const YAML::Node ls = fe["load_shares"];
    LoadShares shares;
    shares.enter = read_finite(ls["enter"], "robot.yaml:frontend.load_shares.enter", true);
    shares.leave = read_finite(ls["leave"], "robot.yaml:frontend.load_shares.leave", true);
    shares.probability_center =
        read_finite(ls["probability_center"], "robot.yaml:frontend.load_shares.probability_center", true);
    shares.probability_scale =
        read_finite(ls["probability_scale"], "robot.yaml:frontend.load_shares.probability_scale", true);
    if (shares.enter < shares.leave) {
      throw std::runtime_error("robot.yaml: load_shares.enter must be >= load_shares.leave");
    }
    cfg.frontend.load_shares = shares;
  } else {
    cfg.frontend.enter_n = read_finite(fe["enter_n"], "robot.yaml:frontend.enter_n");
    cfg.frontend.leave_n = read_finite(fe["leave_n"], "robot.yaml:frontend.leave_n");
    cfg.frontend.probability_center_n =
        read_finite(fe["probability_center_n"], "robot.yaml:frontend.probability_center_n");
    cfg.frontend.probability_scale_n =
        read_finite(fe["probability_scale_n"], "robot.yaml:frontend.probability_scale_n", true);
    if (cfg.frontend.enter_n < cfg.frontend.leave_n) {
      throw std::runtime_error("robot.yaml: frontend.enter_n must be >= leave_n");
    }
  }

  // clock, startup, online
  const YAML::Node clk = root["clock"];
  if (!clk) throw std::runtime_error("robot.yaml: missing clock section");
  cfg.dt_s = read_finite(clk["dt_s"], "robot.yaml:clock.dt_s", true);

  const YAML::Node st = root["startup"];
  if (!st) throw std::runtime_error("robot.yaml: missing startup section");
  cfg.startup_still_s = read_finite(st["still_s"], "robot.yaml:startup.still_s", true);

  if (root["online"]) {
    cfg.default_estimator = read_str(root["online"]["estimator"], "robot.yaml:online.estimator");
    cfg.default_solver = read_str(root["online"]["solver"], "robot.yaml:online.solver");
  }
  return cfg;
}

EstimationConfig load_estimation_config(const std::string& estimation_yaml_path, ModelFamily family,
                                        const std::string& noise_source) {
  if (noise_source != "calibrated" && noise_source != "hand_tuned") {
    throw std::runtime_error("noise_source must be 'calibrated' or 'hand_tuned', got " + noise_source);
  }
  const fs::path yaml_path = fs::weakly_canonical(fs::path(estimation_yaml_path));
  const YAML::Node root = YAML::LoadFile(yaml_path.string());

  if (root["same_as"]) {
    const std::string other = read_str(root["same_as"], "estimation.yaml:same_as");
    const fs::path other_path = yaml_path.parent_path().parent_path() / other / "estimation.yaml";
    return load_estimation_config(other_path.string(), family, noise_source);
  }

  EstimationConfig cfg;
  if (noise_source == "calibrated") {
    const std::string fam_key = (family == ModelFamily::kHartley) ? "hartley" : "bloesch";
    const YAML::Node noise_root = root["noise"];
    if (!noise_root || !noise_root[fam_key]) {
      throw std::runtime_error("estimation.yaml: missing noise." + fam_key);
    }
    parse_noise_block(noise_root[fam_key], "estimation.yaml:noise." + fam_key, cfg.imu, cfg.slip, cfg.kinematics);
  } else {
    if (!root["hand_tuned"]) {
      throw std::runtime_error("estimation.yaml: missing hand_tuned");
    }
    parse_noise_block(root["hand_tuned"], "estimation.yaml:hand_tuned", cfg.imu, cfg.slip, cfg.kinematics);
  }

  const YAML::Node p = root["prior"];
  if (!p) throw std::runtime_error("estimation.yaml: missing prior");
  cfg.prior.std_position_m = read_finite(p["std_position_m"], "estimation.yaml:prior.std_position_m", true);
  cfg.prior.std_velocity_mps = read_finite(p["std_velocity_mps"], "estimation.yaml:prior.std_velocity_mps", true);
  cfg.prior.std_attitude_rad = read_finite(p["std_attitude_rad"], "estimation.yaml:prior.std_attitude_rad", true);
  cfg.prior.std_bias_acc_mps2 = read_finite(p["std_bias_acc_mps2"], "estimation.yaml:prior.std_bias_acc_mps2", true);
  cfg.prior.std_bias_gyro_radps =
      read_finite(p["std_bias_gyro_radps"], "estimation.yaml:prior.std_bias_gyro_radps", true);
  cfg.prior.foot_variance_m2 = read_finite(p["foot_variance_m2"], "estimation.yaml:prior.foot_variance_m2", true);
  cfg.prior.foot_floor_factor = read_finite(p["foot_floor_factor"], "estimation.yaml:prior.foot_floor_factor", true);
  return cfg;
}

Policy load_policy(const std::string& policies_yaml_path, const std::string& policy_name) {
  const YAML::Node root = YAML::LoadFile(policies_yaml_path);
  const YAML::Node n = root[policy_name];
  if (!n) {
    throw std::runtime_error("policies.yaml: unknown policy '" + policy_name + "'");
  }
  Policy p{};
  const std::string kind = read_str(n["kind"], "policies.yaml:" + policy_name + ".kind");
  if (kind == "converged") {
    p.kind = PolicyKind::kConverged;
    p.tol = read_finite(n["tol"], "policy.tol");
    p.floor = read_finite(n["floor"], "policy.floor");
    p.max_steps = n["max_steps"].as<int>();
    p.first_step_on_failure = n["first_step_on_failure"].as<bool>();
    p.settled = read_finite(n["settled"], "policy.settled");
  } else if (kind == "p3") {
    p.kind = PolicyKind::kP3;
    p.tau = read_finite(n["tau"], "policy.tau");
    p.min_steps = n["min_steps"].as<int>();
    p.max_steps = n["max_steps"].as<int>();
    p.floor = read_finite(n["floor"], "policy.floor");
    p.settled = read_finite(n["settled"], "policy.settled", true);
  } else if (kind == "bloesch") {
    p.kind = PolicyKind::kBloesch;
    p.tol = read_finite(n["tol"], "policy.tol");
    p.floor = read_finite(n["floor"], "policy.floor");
    p.max_steps = n["max_steps"].as<int>();
    p.backtrack_floor = read_finite(n["backtrack_floor"], "policy.backtrack_floor");
    p.shrink = read_finite(n["shrink"], "policy.shrink", true);
    p.armijo = read_finite(n["armijo"], "policy.armijo", true);
    p.max_halvings = n["max_halvings"].as<int>();
  } else if (kind == "fixed") {
    p.kind = PolicyKind::kFixed;
    p.k = n["k"].as<int>();
  } else {
    throw std::runtime_error("policies.yaml: unknown policy kind '" + kind + "'");
  }
  if (const char* err = policy_error(p)) {
    throw std::runtime_error(std::string("Invalid policy '") + policy_name + "': " + err);
  }
  return p;
}

Policy default_policy_for(EstimatorKind kind) {
  Policy p{};
  if (kind == EstimatorKind::kBloeschMhe) {
    p.kind = PolicyKind::kBloesch;
    p.tol = 1.0e-10;
    p.floor = 1.0e-6;
    p.max_steps = 20;
    p.backtrack_floor = 1.0e-3;
    p.shrink = 0.5;
    p.armijo = 1.0e-4;
    p.max_halvings = 30;
  } else {
    p.kind = PolicyKind::kConverged;
    p.tol = 1.0e-10;
    p.floor = 1.0e-6;
    p.max_steps = 20;
    p.first_step_on_failure = true;
    p.settled = 1.0e-3;
  }
  return p;
}

}  // namespace legged::online
