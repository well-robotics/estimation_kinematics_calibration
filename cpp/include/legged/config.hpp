/// The sizes of the custom Gauss-Newton kernel, fixed at compile time so that nothing in the loop allocates.
///
///     d = 15 + 3 m                   a node's increment, m contacts in its state, m <= kMaxContacts
///     rows of a node's QR <= d + 3 m + d
///         the carried rows or the arrival, the kinematics, the transition
///     columns <= d + d + 1
///         the node, the next node, the residual
#pragma once

#include <Eigen/Dense>

#ifndef LEGGED_MAX_CONTACTS
#define LEGGED_MAX_CONTACTS 4
#endif

namespace legged {

inline constexpr int kMaxContacts = LEGGED_MAX_CONTACTS;  // the most a robot here has (CMake, default B1's 4)
inline constexpr int kBase = 9;                           // attitude, velocity, position
inline constexpr int kBiases = 6;
inline constexpr int kMaxDim = kBase + 3 * kMaxContacts + kBiases;
inline constexpr int kMaxKinematics = 3 * kMaxContacts;
inline constexpr int kMaxRows = kMaxDim + kMaxKinematics + kMaxDim;
inline constexpr int kMaxColumns = 2 * kMaxDim + 1;
inline constexpr int kMaxHorizon = 2147483647 - 3;  // the slots hold N + 3 nodes, in an int
inline constexpr double kGravityNorm = 9.81;  // models/sensors.py GRAVITY_NORM

// Eigen applies a Householder sequence of 48 or more by its blocked path, whose T factor is dynamic: Bloesch's Xi^+
// would allocate in the loop from 11 contacts on
static_assert(kMaxDim < 48, "at this many contacts the kernel's loop allocates");

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using VecD = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxDim, 1>;
using MatD = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxDim, kMaxDim>;
using Mat15 = Eigen::Matrix<double, 15, 15>;
using Vec15 = Eigen::Matrix<double, 15, 1>;

}  // namespace legged
