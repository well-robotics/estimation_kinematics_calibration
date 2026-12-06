#pragma once

#include <array>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "legged/config.hpp"
#include "legged/core/policy.hpp"
#include "legged/models/bloesch.hpp"
#include "legged/models/hartley.hpp"

namespace legged::online {

enum class EstimatorKind {
  kHartleyInMhe,
  kBloeschMhe,
  kHartleyInEkf,
  kBloeschEkf,
};

enum class ModelFamily {
  kHartley,
  kBloesch,
};

enum class ImuHoldRule {
  kNearestToMidpoint,
  kIntervalStart,
};

enum class AccelScaleRule {
  kStillWindow,
  kNone,
};

enum class FrontendNormalMode {
  kSpecificForce,
  kSpecificForceLowPassed,
  kBodyZ,
};

struct ContactSpec {
  std::string name;
  std::string kind = "point";
  std::string frame;
  std::string offset_frame;
  Vec3 offset_m = Vec3::Zero();
};

struct ImuSpec {
  double lag_s = 0.0;
  ImuHoldRule hold = ImuHoldRule::kIntervalStart;
  AccelScaleRule accel_scale = AccelScaleRule::kStillWindow;
  Vec3 mounting_rpy_rad = Vec3::Zero();
};

struct LoadShares {
  double enter = 0.0;
  double leave = 0.0;
  double probability_center = 0.0;
  double probability_scale = 0.0;
};

struct FrontendSpec {
  double gain_per_s = 75.0;
  std::unordered_map<std::string, double> armature_kgm2;
  FrontendNormalMode normal = FrontendNormalMode::kSpecificForceLowPassed;
  double enter_n = std::numeric_limits<double>::quiet_NaN();
  double leave_n = std::numeric_limits<double>::quiet_NaN();
  double enter_after_s = 0.0;
  double probability_center_n = std::numeric_limits<double>::quiet_NaN();
  double probability_scale_n = std::numeric_limits<double>::quiet_NaN();
  double probability_floor = 0.001;
  std::optional<LoadShares> load_shares;
};

struct RobotConfig {
  std::string name;
  std::string directory;
  std::string urdf_path;
  std::string urdf_sha256;
  std::string imu_frame;
  std::vector<std::string> joint_names;
  std::vector<ContactSpec> contacts;
  ImuSpec imu;
  FrontendSpec frontend;
  double dt_s = 0.002;
  double startup_still_s = 2.0;
  std::string default_estimator = "hartley_inekf";
  std::string default_solver = "none";

  int num_contacts() const { return static_cast<int>(contacts.size()); }
  int num_joints() const { return static_cast<int>(joint_names.size()); }
};

struct ImuNoise {
  Vec3 sigma2_a = Vec3::Zero();
  double sigma2_w = 0.0;
  double sigma2_ba = 0.0;
  double sigma2_bw = 0.0;
};

struct SlipNoise {
  Vec3 stance = Vec3::Zero();
  Vec3 swing = Vec3::Zero();
};

struct KinematicNoise {
  double sigma2_q = 0.0;
  Vec3 sigma2_kin = Vec3::Zero();
};

struct PriorSpec {
  double std_position_m = 1e-3;
  double std_velocity_mps = 2e-2;
  double std_attitude_rad = 5e-3;
  double std_bias_acc_mps2 = 5e-2;
  double std_bias_gyro_radps = 3e-4;
  double foot_variance_m2 = 1.0;
  double foot_floor_factor = 100.0;
};

struct EstimationConfig {
  ImuNoise imu;
  SlipNoise slip;
  KinematicNoise kinematics;
  PriorSpec prior;

  hartley::Noise to_hartley_noise() const;
  bloesch::Noise to_bloesch_noise() const;
};

struct EstimatorOptions {
  EstimatorKind kind = EstimatorKind::kHartleyInMhe;
  int horizon = 10;
  double recentre_radius_m = 30.0;
  Policy policy{};
  bool has_custom_policy = false;
  std::string noise_source = "calibrated";  // "calibrated" or "hand_tuned"
};

ModelFamily family_of(EstimatorKind kind);
EstimatorKind parse_estimator_kind(const std::string& name);
const char* estimator_kind_name(EstimatorKind kind);

// Converts a time to a whole number of samples, throwing if |t_s / dt - round(t_s / dt)| > 1e-9.
int whole_steps(double t_s, double dt, const std::string& what);

// Computes the IMU sample hold offset (0 or 1), mirroring data/preprocessing.py hold_offset.
int hold_offset(const ImuSpec& imu, double dt);

// Computes enter_samples = whole_steps(enter_after_s, dt) + 1.
int enter_samples(const FrontendSpec& frontend, double dt, const std::string& where);

// Resolves load_shares at the measured still-window load per contact (N).
FrontendSpec frontend_at_load(const FrontendSpec& frontend, double load_n);

// Loads robots/<robot>/robot.yaml (pass full path to robot.yaml).
RobotConfig load_robot_config(const std::string& robot_yaml_path);

// Loads robots/<robot>/estimation.yaml (follows same_as relative to robots/ if present).
EstimationConfig load_estimation_config(const std::string& estimation_yaml_path, ModelFamily family,
                                        const std::string& noise_source = "calibrated");

// Loads a named stopping policy from configs/estimators/policies.yaml, or returns a built-in default if empty.
Policy load_policy(const std::string& policies_yaml_path, const std::string& policy_name);
Policy default_policy_for(EstimatorKind kind);

}  // namespace legged::online
