/// The kernel from C++, with no Python: how a robot's loop uses it, and the check that nothing in that loop allocates.
/// Both estimators run on a synthetic trot, a quadruped's (m = 4) and a biped's (m = 2), through what a run meets: the
/// window filling and sliding, contacts placed, corrected and lifted, repeated joint samples, and a jump in one reading
/// that the p3 policy may mark. Every step reads its covariance, as a robot's loop would.
///
///     legged_driver [--steps N] [--allocate-in-loop]
///
/// It prints one line of JSON per run: the family, the contacts, the steps, how each step ended, the newest position,
/// the median and largest step time, and with tools/malloc_count.c preloaded (LD_PRELOAD) the allocations inside the
/// loop, else null. --allocate-in-loop allocates once a step, the count's positive control. A step the kernel refuses
/// exits with 1, an argument it does not know with 2.
///
/// The synthetic robot walks at a constant velocity with its base level: the IMU reads gravity's specific force and no
/// rate, a stance foot stays where it touched down, a swing foot moves with the base. The contact flags C_k, the
/// repeated samples and the events follow models/sensors.py: Bloesch's kernel takes the interval's stance flags
/// C_{k-1} and C_k and the use flags of the stale-sample rule, from C_k alone; Hartley's the events correct, remove and
/// add.
#include <dlfcn.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "legged/models/bloesch.hpp"
#include "legged/models/hartley.hpp"

using namespace legged;

namespace {

using Counter = long (*)();
using Resetter = void (*)();

constexpr double kDt = 0.005;       // s, 200 Hz
constexpr double kHeight = 0.45;    // m
constexpr double kSpeed = 0.3;      // m/s along x
constexpr int kPhase = 50;          // samples per contact phase
constexpr int kStaleEvery = 17;     // every this many samples the joint reading repeats
constexpr int kJumpAt = 400;        // one reading 0.3 m off

void *volatile sink = nullptr;  // where the positive control's allocation goes, so that the compiler keeps it

/// The positive control: one allocation the count must see.
void allocate_once() {
  sink = std::malloc(64);
  std::free(sink);
}

/// One run's synthetic log: per sample the contact points in B, the flags, the freshness.
struct Log {
  int m = 0, steps = 0;
  std::vector<double> y;          // (steps, m, 3)
  std::vector<unsigned> contact;  // C_k by bit
  std::vector<bool> fresh;
};

/// Returns the synthetic trot of m contacts (m = 4: diagonal pairs; m = 2: one foot at a time, both at the switch).
Log make_log(int m, int steps) {
  Log log;
  log.m = m;
  log.steps = steps;
  log.y.assign(static_cast<size_t>(steps) * m * 3, 0.0);
  log.contact.assign(steps, 0u);
  log.fresh.assign(steps, true);
  std::vector<Vec3> hip(m), foothold(m);
  for (int i = 0; i < m; ++i) {
    const double side = (i % 2 == 0) ? 0.15 : -0.15, ahead = (m == 4) ? ((i < 2) ? 0.3 : -0.3) : 0.0;
    hip[i] = Vec3(ahead, side, -kHeight);
  }
  for (int k = 0; k < steps; ++k) {
    const int phase = (k / kPhase) % 2;
    const Vec3 p(kSpeed * kDt * k, 0.0, kHeight);
    unsigned c = 0u;
    for (int i = 0; i < m; ++i) {
      const bool stance = (m == 4) ? ((i == 0 || i == 3) == (phase == 0)) : ((i == 0) == (phase == 0) ||
                                                                             k % kPhase < 5);
      if (stance) c |= 1u << i;
      const bool touchdown = stance && (k == 0 || !(log.contact[k - 1] >> i & 1u));
      if (touchdown) foothold[i] = p + hip[i];
      const Vec3 y = stance ? Vec3(foothold[i] - p) : hip[i];
      for (int r = 0; r < 3; ++r) log.y[(static_cast<size_t>(k) * m + i) * 3 + r] = y[r];
    }
    log.contact[k] = c;
    if (k > 0 && k % kStaleEvery == 0) {
      log.fresh[k] = false;
      std::memcpy(&log.y[static_cast<size_t>(k) * m * 3], &log.y[static_cast<size_t>(k - 1) * m * 3],
                  sizeof(double) * m * 3);
    }
  }
  if (kJumpAt < steps) log.y[static_cast<size_t>(kJumpAt) * m * 3] += 0.3;
  return log;
}

Policy p3() {
  Policy p;
  p.kind = PolicyKind::kP3;
  p.tau = 0.03;
  p.min_steps = 2;
  p.max_steps = 4;
  p.floor = 1e-6;
  p.settled = 1e-3;
  return p;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/// What a run reports.
struct Report {
  int steps = 0, solved = 0, marked = 0;
  std::vector<double> times;
  Vec3 p = Vec3::Zero();
};

void print(const char *family, int m, const Report &r, Counter count, long allocations) {
  std::vector<double> t = r.times;
  std::sort(t.begin(), t.end());
  const double median = t.empty() ? 0.0 : t[t.size() / 2], largest = t.empty() ? 0.0 : t.back();
  std::printf("{\"family\": \"%s\", \"contacts\": %d, \"steps\": %d, \"solved\": %d, \"marked\": %d, "
              "\"newest_p\": [%.6f, %.6f, %.6f], \"median_step_s\": %.3e, \"largest_step_s\": %.3e, "
              "\"allocations\": %s}\n",
              family, m, r.steps, r.solved, r.marked, r.p.x(), r.p.y(), r.p.z(), median, largest,
              count ? std::to_string(allocations).c_str() : "null");
}

/// Runs Hartley's invariant MHE over a log.
bool run_hartley(const Log &log, bool allocate, Counter count, Resetter reset) {
  hartley::Settings s;
  s.horizon = 10;
  s.contacts = log.m;
  s.recentre_radius_m = 30.0;
  s.noise = hartley::Noise{{1e-3, 1e-3, 1e-3}, 1e-5, 1e-9, 1e-6, 1e-3};
  s.policy = p3();
  hartley::Kernel kernel(s);
  hartley::State x0;
  x0.p = Vec3(0.0, 0.0, kHeight);
  x0.v = Vec3(kSpeed, 0.0, 0.0);
  const Mat15 P0 = 1e-2 * Mat15::Identity();
  if (!kernel.start(x0, P0)) return false;
  const int M = log.m;
  std::vector<double> R_y(static_cast<size_t>(9) * M * M, 0.0);
  for (int i = 0; i < 3 * M; ++i) R_y[static_cast<size_t>(i) * 3 * M + i] = 1e-4;
  const double a[3] = {0.0, 0.0, 9.81}, w[3] = {0.0, 0.0, 0.0};
  MatD P;
  Report r;
  r.times.reserve(log.steps);
  unsigned in_state = 0u;
  if (reset) reset();
  for (int k = 0; k < log.steps; ++k) {
    const auto t0 = std::chrono::steady_clock::now();
    const unsigned c = log.contact[k];
    const bool fresh = log.fresh[k];
    hartley::StepInput in;
    in.has_interval = k > 0;
    in.a = a;
    in.w = w;
    in.dt = kDt;
    in.y = &log.y[static_cast<size_t>(k) * M * 3];
    in.R_y = R_y.data();
    in.correct = fresh ? (in_state & c) : 0u;
    in.remove = in_state & ~c;
    in.add = fresh ? (~in_state & c) : 0u;
    const hartley::StepResult result = kernel.step(in);
    if (result != hartley::StepResult::kSolved || !kernel.covariance(P)) {
      std::fprintf(stderr, "hartley m = %d: step %d refused\n", M, k);
      return false;
    }
    in_state = (in_state & c) | in.add;
    r.times.push_back(seconds_since(t0));
    if (allocate) allocate_once();
    ++r.steps;
    r.solved += kernel.outcome().success;
    r.marked += kernel.outcome().status == Status::kInvalid;
  }
  const long allocations = count ? count() : 0;
  r.p = kernel.newest().p + kernel.origin();
  print("hartley", M, r, count, allocations);
  return true;
}

/// Runs Bloesch's MHE over a log.
bool run_bloesch(const Log &log, bool allocate, Counter count, Resetter reset) {
  const int M = log.m;
  bloesch::Settings s;
  s.horizon = 10;
  s.contacts = M;
  s.noise = bloesch::Noise{{1e-3, 1e-3, 1e-3}, 1e-5, 1e-6, 1e-9, {1e-3, 1e-3, 1e-3}, {1.0, 1.0, 1.0}};
  s.policy = p3();
  bloesch::Kernel kernel(s);
  bloesch::State x0;
  x0.p = Vec3(0.0, 0.0, kHeight);
  x0.v = Vec3(kSpeed, 0.0, 0.0);
  for (int i = 0; i < M; ++i)
    x0.c[i] = x0.p + Vec3(log.y[3 * i], log.y[3 * i + 1], log.y[3 * i + 2]);
  const int d = 15 + 3 * M;
  MatD P0 = 1e-2 * MatD::Identity(d, d);
  P0.block(9, 9, 3 * M, 3 * M) *= 10.0;
  if (!kernel.start(x0, P0)) return false;
  std::vector<double> R_y(static_cast<size_t>(9) * M * M, 0.0);
  for (int i = 0; i < 3 * M; ++i) R_y[static_cast<size_t>(i) * 3 * M + i] = 1e-4;
  const double a[3] = {0.0, 0.0, 9.81}, w[3] = {0.0, 0.0, 0.0};
  MatD P;
  Report r;
  r.times.reserve(log.steps);
  if (reset) reset();
  for (int k = 0; k < log.steps; ++k) {
    const auto t0 = std::chrono::steady_clock::now();
    // the AND rule on the interval that ends at sample k, and the stale-sample rule on the legs in contact at k
    const unsigned before = k > 0 ? (log.contact[k - 1] & log.contact[k]) : 0u;
    bloesch::StepInput in;
    in.has_interval = k > 0;
    in.a = a;
    in.w = w;
    in.dt = kDt;
    in.y = &log.y[static_cast<size_t>(k) * M * 3];
    in.R_y = R_y.data();
    in.stance = before;
    in.use = log.fresh[k] ? (1u << M) - 1u : ~log.contact[k] & ((1u << M) - 1u);
    const bloesch::StepResult result = kernel.step(in);
    if (result != bloesch::StepResult::kSolved || !kernel.covariance(P)) {
      std::fprintf(stderr, "bloesch m = %d: step %d refused\n", M, k);
      return false;
    }
    r.times.push_back(seconds_since(t0));
    if (allocate) allocate_once();
    ++r.steps;
    r.solved += kernel.outcome().success;
    r.marked += kernel.outcome().status == Status::kInvalid;
  }
  const long allocations = count ? count() : 0;
  r.p = kernel.newest().p;
  print("bloesch", M, r, count, allocations);
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  int steps = 600;
  bool allocate = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--steps" && i + 1 < argc) {
      const char *raw = argv[++i];
      char *end = nullptr;
      errno = 0;
      const long parsed = std::strtol(raw, &end, 10);
      if (raw[0] == '\0' || *end != '\0' || errno != 0 || parsed < 1 || parsed > INT_MAX) {
        std::fprintf(stderr, "usage: legged_driver [--steps N] [--allocate-in-loop]\n");
        return 2;
      }
      steps = static_cast<int>(parsed);
    } else if (arg == "--allocate-in-loop") {
      allocate = true;
    } else {
      std::fprintf(stderr, "usage: legged_driver [--steps N] [--allocate-in-loop]\n");
      return 2;
    }
  }
  const auto count = reinterpret_cast<Counter>(dlsym(RTLD_DEFAULT, "legged_allocations"));
  const auto reset = reinterpret_cast<Resetter>(dlsym(RTLD_DEFAULT, "legged_allocations_reset"));
  for (int m : {4, 2}) {
    if (m > kMaxContacts) continue;
    const Log log = make_log(m, steps);
    if (!run_hartley(log, allocate, count, reset) || !run_bloesch(log, allocate, count, reset)) return 1;
  }
  return 0;
}
