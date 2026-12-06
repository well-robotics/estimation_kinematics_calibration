#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "legged/online/config.hpp"
#include "legged/online/online_estimator.hpp"

namespace {

using namespace legged;
using namespace legged::online;

struct MallocCounter {
  long (*count)() = nullptr;
  void (*reset)() = nullptr;

  MallocCounter() {
    count = reinterpret_cast<long (*)()>(dlsym(RTLD_DEFAULT, "legged_allocations"));
    reset = reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT, "legged_allocations_reset"));
  }
  bool active() const { return count != nullptr && reset != nullptr; }
};

template <typename T>
void read_pod(std::ifstream& f, T& out) {
  f.read(reinterpret_cast<char*>(&out), sizeof(T));
  if (!f) throw std::runtime_error("Unexpected EOF while reading trace");
}

std::string read_str(std::ifstream& f) {
  std::uint32_t len = 0;
  read_pod(f, len);
  std::string s(len, '\0');
  f.read(s.data(), static_cast<std::streamsize>(len));
  if (!f) throw std::runtime_error("Unexpected EOF while reading string");
  return s;
}

template <typename T>
std::vector<T> read_vec(std::ifstream& f, std::size_t n) {
  std::vector<T> v(n);
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
  if (!f) throw std::runtime_error("Unexpected EOF while reading array");
  return v;
}

double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const std::size_t idx =
      std::min(v.size() - 1, static_cast<std::size_t>(std::floor(p * static_cast<double>(v.size() - 1))));
  return v[idx];
}

int run_differential_trace(const std::string& repo_root, const std::string& trace_path, bool require_zero_alloc) {
  std::ifstream f(trace_path, std::ios::binary);
  if (!f) {
    std::cerr << "Cannot open trace: " << trace_path << "\n";
    return 1;
  }
  char magic[8];
  f.read(magic, 8);
  if (std::memcmp(magic, "LEGTRC01", 8) != 0) {
    std::cerr << "Bad magic in trace file\n";
    return 1;
  }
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
  const std::size_t post = static_cast<std::size_t>(total_steps - still_steps);

  const auto t_arr = read_vec<double>(f, T);
  const auto q_arr = read_vec<double>(f, T * n);
  const auto qd_arr = read_vec<double>(f, T * n);
  const auto tau_arr = read_vec<double>(f, T * n);
  const auto acc_arr = read_vec<double>(f, T * 3);
  const auto gyro_arr = read_vec<double>(f, T * 3);

  const auto ref_y = read_vec<double>(f, post * m * 3);
  const auto ref_J = read_vec<double>(f, post * m * 3 * n);
  const auto ref_Ry = read_vec<double>(f, post * (3 * m) * (3 * m));
  const auto ref_tau_ext = read_vec<double>(f, post * n);
  const auto ref_normal = read_vec<double>(f, post * m);
  const auto ref_contact = read_vec<std::uint8_t>(f, post * m);

  std::uint32_t n_est = 0;
  read_pod(f, n_est);

  const std::string robot_yaml = repo_root + "/robots/" + robot_name + "/robot.yaml";
  const std::string est_yaml = repo_root + "/robots/" + robot_name + "/estimation.yaml";
  const std::string policies_yaml = repo_root + "/configs/estimators/policies.yaml";

  RobotConfig rcfg = load_robot_config(robot_yaml);
  rcfg.imu.mounting_rpy_rad = Vec3(rpy[0], rpy[1], rpy[2]);

  std::cout << "=== Differential trace: " << dataset << " (robot=" << robot_name << ", T=" << T
            << ", still=" << still_steps << ", post=" << post << ") ===\n";

  MallocCounter mc;
  int failures = 0;

  for (std::uint32_t e = 0; e < n_est; ++e) {
    const std::string est_name = read_str(f);
    const auto ref_p = read_vec<double>(f, post * 3);
    const auto ref_v = read_vec<double>(f, post * 3);
    const auto ref_R = read_vec<double>(f, post * 9);
    const auto ref_bw = read_vec<double>(f, post * 3);
    const auto ref_ba = read_vec<double>(f, post * 3);

    const EstimatorKind kind = parse_estimator_kind(est_name);
    const EstimationConfig ecfg = load_estimation_config(est_yaml, family_of(kind), "calibrated");
    EstimatorOptions opts;
    opts.kind = kind;
    opts.horizon = 10;
    opts.recentre_radius_m = 30.0;
    if (kind == EstimatorKind::kHartleyInMhe) {
      opts.policy = load_policy(policies_yaml, "converged");
      opts.has_custom_policy = true;
    } else if (kind == EstimatorKind::kBloeschMhe) {
      opts.policy = load_policy(policies_yaml, "bloesch");
      opts.has_custom_policy = true;
    }

    OnlineEstimator oe(rcfg, ecfg, opts);

    double max_y = 0.0, max_J = 0.0, max_Ry = 0.0;
    double max_tau_ext = 0.0, max_normal = 0.0;
    int contact_mismatches = 0;
    double max_p = 0.0, max_v = 0.0, max_R = 0.0, max_bw = 0.0, max_ba = 0.0;
    std::vector<double> step_ms;
    step_ms.reserve(post);

    long allocs_steady = -1;
    bool counting = false;
    std::size_t idx = 0;

    for (std::size_t k = 0; k < T; ++k) {
      Eigen::Map<const Eigen::VectorXd> q(&q_arr[k * n], n);
      Eigen::Map<const Eigen::VectorXd> qd(&qd_arr[k * n], n);
      Eigen::Map<const Eigen::VectorXd> tau(&tau_arr[k * n], n);
      const Vec3 acc(acc_arr[k * 3 + 0], acc_arr[k * 3 + 1], acc_arr[k * 3 + 2]);
      const Vec3 gyro(gyro_arr[k * 3 + 0], gyro_arr[k * 3 + 1], gyro_arr[k * 3 + 2]);
      Reading rd{t_arr[k], q, qd, tau, acc, gyro, static_cast<std::int64_t>(k)};

      // Start allocation count on the 2nd post-still step (steady-state RT loop; 1st step calls start()).
      if (mc.active() && !counting && idx == 1) {
        mc.reset();
        counting = true;
      }

      const StepStatus st = oe.step(rd);
      if (k < static_cast<std::size_t>(still_steps)) {
        if (st != StepStatus::kBuffering) {
          std::cerr << "  FAIL [" << est_name << "] expected kBuffering at k=" << k << ", got "
                    << static_cast<int>(st) << " (" << oe.last_error() << ")\n";
          ++failures;
          break;
        }
        continue;
      }
      if (st != StepStatus::kReady) {
        std::cerr << "  FAIL [" << est_name << "] expected kReady at k=" << k << ", got " << static_cast<int>(st)
                  << " (" << oe.last_error() << ")\n";
        ++failures;
        break;
      }

      const Estimate& est = oe.latest();
      step_ms.push_back(est.step_seconds * 1e3);

      // Compare kinematics & frontend on the first (Hartley) estimator
      if (e == 0) {
        const double* cy = oe.kinematics().points_data();
        for (int i = 0; i < m * 3; ++i) {
          max_y = std::max(max_y, std::abs(cy[i] - ref_y[idx * m * 3 + i]));
        }
        const Eigen::MatrixXd& cJ = oe.kinematics().jacobians();
        for (int c = 0; c < m; ++c) {
          for (int r = 0; r < 3; ++r) {
            for (int j = 0; j < n; ++j) {
              const double rval = ref_J[idx * (m * 3 * n) + c * (3 * n) + r * n + j];
              max_J = std::max(max_J, std::abs(cJ(3 * c + r, j) - rval));
            }
          }
        }
        const double* cRy = oe.kinematics().covariance_data();
        for (int i = 0; i < (3 * m) * (3 * m); ++i) {
          max_Ry = std::max(max_Ry, std::abs(cRy[i] - ref_Ry[idx * (3 * m) * (3 * m) + i]));
        }
        const auto& fe_out = oe.frontend().last_output();
        for (int j = 0; j < n; ++j) {
          max_tau_ext = std::max(max_tau_ext, std::abs(fe_out.tau_ext[j] - ref_tau_ext[idx * n + j]));
        }
        for (int i = 0; i < m; ++i) {
          max_normal = std::max(max_normal, std::abs(fe_out.normal_n[i] - ref_normal[idx * m + i]));
          if (static_cast<std::uint8_t>(fe_out.contact[i]) != ref_contact[idx * m + i]) {
            ++contact_mismatches;
          }
        }
      }

      for (int i = 0; i < 3; ++i) {
        max_p = std::max(max_p, std::abs(est.p[i] - ref_p[idx * 3 + i]));
        max_v = std::max(max_v, std::abs(est.v[i] - ref_v[idx * 3 + i]));
        max_bw = std::max(max_bw, std::abs(est.b_w[i] - ref_bw[idx * 3 + i]));
        max_ba = std::max(max_ba, std::abs(est.b_a[i] - ref_ba[idx * 3 + i]));
      }
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          max_R = std::max(max_R, std::abs(est.R_WB(r, c) - ref_R[idx * 9 + r * 3 + c]));
        }
      }
      ++idx;
    }

    if (counting) {
      allocs_steady = mc.count();
    }

    if (e == 0) {
      std::cout << std::scientific << std::setprecision(3)
                << "  Kinematics:  max|dy|=" << max_y << "  max|dJ|=" << max_J << "  max|dR_y|=" << max_Ry << "\n"
                << "  Frontend:    max|dtau_ext|=" << max_tau_ext << "  max|dnormal|=" << max_normal
                << "  contact_mismatches=" << contact_mismatches
                << "  |dscale|=" << std::abs(oe.accel_scale() - ref_scale)
                << "  |dload|=" << std::abs(oe.still_load_n() - ref_load) << "\n";
      if (!(max_y < 1e-13 && max_J < 1e-13 && max_Ry < 1e-13)) {
        std::cerr << "  FAIL: Kinematics error exceeds 1e-13!\n";
        ++failures;
      }
      const double max_abs_normal = *std::max_element(
          ref_normal.begin(), ref_normal.end(), [](double a, double b) { return std::abs(a) < std::abs(b); });
      const double normal_tol = std::max(1e-12, 1e-13 * std::abs(max_abs_normal));
      if (!(max_tau_ext < 1e-12 && max_normal < normal_tol && contact_mismatches == 0)) {
        std::cerr << "  FAIL: Frontend error exceeds tolerance (normal_tol=" << normal_tol
                  << ") or contact mismatch!\n";
        ++failures;
      }
    }

    std::cout << std::scientific << std::setprecision(3) << "  [" << std::setw(14) << est_name << "] "
              << "max|dp|=" << max_p << " max|dv|=" << max_v << " max|dR|=" << max_R
              << " max|dbw|=" << max_bw << " max|dba|=" << max_ba << std::fixed << std::setprecision(3)
              << " | med=" << percentile(step_ms, 0.50) << " ms p99=" << percentile(step_ms, 0.99) << " ms";
    if (allocs_steady >= 0) {
      std::cout << " | allocs=" << allocs_steady;
    }
    std::cout << "\n";

    // Filters match to < 1e-11; MHE with GN stopping tol = 1e-10 matches to < 5e-10 over multi-thousand dynamic steps.
    const bool is_mhe = (kind == EstimatorKind::kHartleyInMhe || kind == EstimatorKind::kBloeschMhe);
    const double traj_tol = (is_mhe && post > 1000) ? 5e-10 : 1e-11;
    if (!(max_p < traj_tol && max_v < traj_tol && max_R < traj_tol && max_bw < traj_tol && max_ba < traj_tol)) {
      std::cerr << "  FAIL [" << est_name << "]: Trajectory error exceeds " << traj_tol << "!\n";
      ++failures;
    }
    if (require_zero_alloc && allocs_steady != 0) {
      std::cerr << "  FAIL [" << est_name << "]: Expected 0 steady-state allocations, got " << allocs_steady << "!\n";
      ++failures;
    }
  }
  return failures == 0 ? 0 : 1;
}

int run_synthetic_benchmark(const std::string& repo_root, const std::string& robot_name, int steady_steps,
                            bool require_zero_alloc) {
  const std::string robot_yaml = repo_root + "/robots/" + robot_name + "/robot.yaml";
  const std::string est_yaml = repo_root + "/robots/" + robot_name + "/estimation.yaml";
  RobotConfig rcfg = load_robot_config(robot_yaml);
  // Short still window (0.1 s) for synthetic benchmark, with fixed Newton thresholds so zero-torque synthetic
  // standing poses pass cleanly (or use gravity-compensating static torques).
  // Actually, use raw Newtons with enter_n = -1000, leave_n = -1000 so synthetic zero-torque pose enters stance,
  // exercising the full steady-state path (all contacts in stance, full MHE/EKF updates, Pinocchio FK + CRBA + C)!
  rcfg.startup_still_s = 0.05;
  rcfg.frontend.load_shares.reset();
  rcfg.frontend.enter_n = -1000.0;
  rcfg.frontend.leave_n = -1000.0;
  rcfg.frontend.probability_center_n = -500.0;
  rcfg.frontend.probability_scale_n = 15.0;

  const int still_n = whole_steps(rcfg.startup_still_s, rcfg.dt_s, "bench");
  const int n = rcfg.num_joints();
  Eigen::VectorXd q = Eigen::VectorXd::Zero(n);
  Eigen::VectorXd qd = Eigen::VectorXd::Zero(n);
  Eigen::VectorXd tau = Eigen::VectorXd::Zero(n);
  const Vec3 acc(0.0, 0.0, kGravityNorm);
  const Vec3 gyro(0.0, 0.0, 0.0);

  const EstimatorKind kinds[] = {EstimatorKind::kHartleyInMhe, EstimatorKind::kBloeschMhe,
                                 EstimatorKind::kHartleyInEkf, EstimatorKind::kBloeschEkf};
  MallocCounter mc;
  int failures = 0;

  std::cout << "=== Synthetic 0-alloc & latency benchmark: " << robot_name << " (" << steady_steps << " steps) ===\n";
  for (EstimatorKind kind : kinds) {
    const EstimationConfig ecfg = load_estimation_config(est_yaml, family_of(kind), "calibrated");
    EstimatorOptions opts;
    opts.kind = kind;
    opts.horizon = 10;
    opts.recentre_radius_m = 30.0;
    OnlineEstimator oe(rcfg, ecfg, opts);

    // Fill still window + 20 warm-up steps (so MHE window fills to full horizon N = 10!)
    const int warmup = still_n + 20;
    for (int k = 0; k < warmup; ++k) {
      q[0] = 0.05 * std::sin(0.01 * k);
      Reading r{k * rcfg.dt_s, q, qd, tau, acc, gyro, k};
      const StepStatus st = oe.step(r);
      if (k >= still_n && st != StepStatus::kReady) {
        std::cerr << "  FAIL [" << estimator_kind_name(kind) << "] warmup failed at k=" << k << ": "
                  << oe.last_error() << "\n";
        return 1;
      }
    }

    std::vector<double> step_ms(static_cast<std::size_t>(steady_steps), 0.0);
    if (mc.active()) mc.reset();
    for (int i = 0; i < steady_steps; ++i) {
      const int k = warmup + i;
      q[0] = 0.05 * std::sin(0.01 * k);
      const Vec3 acc_k(0.02 * std::sin(0.02 * k), 0.01 * std::cos(0.03 * k), kGravityNorm);
      const Vec3 gyro_k(0.01 * std::sin(0.02 * k), 0.01 * std::cos(0.02 * k), 0.005);
      Reading r{k * rcfg.dt_s, q, qd, tau, acc_k, gyro_k, k};
      const StepStatus st = oe.step(r);
      if (st != StepStatus::kReady) {
        std::cerr << "  FAIL [" << estimator_kind_name(kind) << "] failed at i=" << i << "\n";
        return 1;
      }
      step_ms[static_cast<std::size_t>(i)] = oe.latest().step_seconds * 1e3;
    }
    const long allocs = mc.active() ? mc.count() : -1;

    std::cout << std::fixed << std::setprecision(3) << "  [" << std::setw(14) << estimator_kind_name(kind)
              << "] median=" << percentile(step_ms, 0.50) << " ms  p99=" << percentile(step_ms, 0.99)
              << " ms  max=" << percentile(step_ms, 1.0);
    if (allocs >= 0) std::cout << "  allocs=" << allocs;
    std::cout << "\n";

    if (require_zero_alloc && allocs != 0) {
      std::cerr << "  FAIL [" << estimator_kind_name(kind) << "]: got " << allocs << " allocations!\n";
      ++failures;
    }
  }
  return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::string repo_root;
  std::vector<std::string> traces;
  int bench_steps = 200;
  bool require_zero_alloc = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--repo-root" && i + 1 < argc) {
      repo_root = argv[++i];
    } else if (arg == "--trace" && i + 1 < argc) {
      traces.push_back(argv[++i]);
    } else if (arg == "--bench-steps" && i + 1 < argc) {
      bench_steps = std::stoi(argv[++i]);
    } else if (arg == "--require-zero-alloc") {
      require_zero_alloc = true;
    } else {
      std::cerr << "Usage: test_online_core --repo-root <dir> [--trace <file> ...] [--bench-steps N] "
                   "[--require-zero-alloc]\n";
      return 2;
    }
  }
  if (repo_root.empty()) {
    std::cerr << "Missing --repo-root\n";
    return 2;
  }

  try {
    int rc = 0;
    if (traces.empty()) {
      rc |= run_synthetic_benchmark(repo_root, "b1", bench_steps, require_zero_alloc);
      rc |= run_synthetic_benchmark(repo_root, "g1_29dof", bench_steps, require_zero_alloc);
    } else {
      for (const auto& t : traces) {
        rc |= run_differential_trace(repo_root, t, require_zero_alloc);
      }
      if (bench_steps > 0) {
        rc |= run_synthetic_benchmark(repo_root, "g1_29dof", bench_steps, require_zero_alloc);
      }
    }
    return rc;
  } catch (const std::exception& e) {
    std::cerr << "Exception: " << e.what() << "\n";
    return 1;
  }
}
