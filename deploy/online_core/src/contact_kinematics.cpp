#include "legged/online/contact_kinematics.hpp"

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/math/rpy.hpp>
#include <pinocchio/multibody/joint/joint-free-flyer.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "legged/lie/so3.hpp"

namespace legged::online {

pinocchio::Model build_urdf_model(const RobotConfig& robot, bool free_flyer) {
  pinocchio::Model model;
  if (free_flyer) {
    pinocchio::urdf::buildModel(robot.urdf_path, pinocchio::JointModelFreeFlyer(), model);
  } else {
    pinocchio::urdf::buildModel(robot.urdf_path, model);
  }
  if (!model.existFrame(robot.imu_frame)) {
    throw std::runtime_error("imu_frame '" + robot.imu_frame + "' does not exist in URDF " + robot.urdf_path);
  }
  if (!robot.imu.mounting_rpy_rad.isZero(0.0)) {
    const pinocchio::FrameIndex imu_id = model.getFrameId(robot.imu_frame);
    const Mat3 R_mount = pinocchio::rpy::rpyToMatrix(robot.imu.mounting_rpy_rad[0], robot.imu.mounting_rpy_rad[1],
                                                     robot.imu.mounting_rpy_rad[2]);
    model.frames[imu_id].placement = model.frames[imu_id].placement * pinocchio::SE3(R_mount, Vec3::Zero());
  }
  return model;
}

ContactKinematics::ContactKinematics(const RobotConfig& robot)
    : model_(build_urdf_model(robot, false)),
      data_(model_),
      m_(robot.num_contacts()),
      n_(robot.num_joints()) {
  if (m_ <= 0 || m_ > kMaxContacts) {
    throw std::runtime_error("Contact count out of supported range [1, kMaxContacts]");
  }
  // Verify exact joint set match and 1-DoF joints (skip universe at index 0).
  std::vector<std::string> names_pin;
  names_pin.reserve(static_cast<std::size_t>(model_.njoints - 1));
  for (int j = 1; j < model_.njoints; ++j) {
    names_pin.push_back(model_.names[static_cast<std::size_t>(j)]);
  }
  std::vector<std::string> sorted_pin = names_pin;
  std::vector<std::string> sorted_cfg = robot.joint_names;
  std::sort(sorted_pin.begin(), sorted_pin.end());
  std::sort(sorted_cfg.begin(), sorted_cfg.end());
  if (sorted_pin != sorted_cfg) {
    throw std::runtime_error("URDF joints do not match robot.yaml joint_names");
  }
  if (model_.nq != n_ || model_.nv != n_) {
    throw std::runtime_error("Every URDF joint must have nq == nv == 1");
  }
  std::unordered_map<std::string, int> sensor_index;
  for (int i = 0; i < n_; ++i) {
    sensor_index[robot.joint_names[static_cast<std::size_t>(i)]] = i;
  }
  pin_of_sensor_.resize(static_cast<std::size_t>(n_));
  sensor_column_.resize(static_cast<std::size_t>(n_));
  for (int j = 1; j < model_.njoints; ++j) {
    const std::string& name = model_.names[static_cast<std::size_t>(j)];
    const auto& jt = model_.joints[static_cast<std::size_t>(j)];
    if (jt.nq() != 1 || jt.nv() != 1) {
      throw std::runtime_error("Joint '" + name + "' does not have 1 DoF");
    }
    const int sidx = sensor_index.at(name);
    pin_of_sensor_[static_cast<std::size_t>(jt.idx_q())] = sidx;
    sensor_column_[static_cast<std::size_t>(jt.idx_v())] = sidx;
  }

  imu_id_ = model_.getFrameId(robot.imu_frame);
  contact_ids_.reserve(static_cast<std::size_t>(m_));
  for (const ContactSpec& c : robot.contacts) {
    if (c.kind != "point") {
      throw std::runtime_error("Contact '" + c.name + "' is not a point contact");
    }
    if (!model_.existFrame(c.frame) || !model_.existFrame(c.offset_frame)) {
      throw std::runtime_error("Contact '" + c.name + "' references missing URDF frame");
    }
    const pinocchio::FrameIndex frame_id = model_.getFrameId(c.frame);
    const pinocchio::FrameIndex offset_id = model_.getFrameId(c.offset_frame);
    const pinocchio::Frame& frame = model_.frames[frame_id];
    const pinocchio::Frame& axes = model_.frames[offset_id];
    if (frame.parentJoint != axes.parentJoint) {
      throw std::runtime_error("Contact '" + c.name + "': frame and offset_frame must share the same parentJoint");
    }
    const Vec3 offset = axes.placement.rotation() * c.offset_m;
    const pinocchio::SE3 placement(frame.placement.rotation(), frame.placement.translation() + offset);
    const pinocchio::Frame contact_frame(c.name + "_contact", frame.parentJoint, frame_id, placement,
                                         pinocchio::OP_FRAME);
    contact_ids_.push_back(model_.addFrame(contact_frame));
  }

  // Recreate data_ AFTER adding operational frames so data_.oMf has entries for all contacts!
  data_ = pinocchio::Data(model_);

  // Precompute off-path mask per contact: symmetric difference of supports minus universe (0).
  const auto& imu_sup_vec = model_.supports[model_.frames[imu_id_].parentJoint];
  std::unordered_set<pinocchio::JointIndex> imu_sup(imu_sup_vec.begin(), imu_sup_vec.end());
  off_path_.resize(static_cast<std::size_t>(m_));
  for (int i = 0; i < m_; ++i) {
    const auto& c_sup_vec = model_.supports[model_.frames[contact_ids_[static_cast<std::size_t>(i)]].parentJoint];
    std::unordered_set<pinocchio::JointIndex> c_sup(c_sup_vec.begin(), c_sup_vec.end());
    off_path_[static_cast<std::size_t>(i)].assign(static_cast<std::size_t>(n_), 1u);
    for (pinocchio::JointIndex j : imu_sup) {
      if (j != 0 && c_sup.count(j) == 0) {
        off_path_[static_cast<std::size_t>(i)][static_cast<std::size_t>(model_.joints[j].idx_v())] = 0u;
      }
    }
    for (pinocchio::JointIndex j : c_sup) {
      if (j != 0 && imu_sup.count(j) == 0) {
        off_path_[static_cast<std::size_t>(i)][static_cast<std::size_t>(model_.joints[j].idx_v())] = 0u;
      }
    }
  }

  // Preallocate all runtime scratch buffers.
  q_pin_.setZero(n_);
  J_I_.setZero(6, n_);
  J_C_.setZero(6, n_);
  tmp_3n_.setZero(3, n_);
  J_pin_.setZero(3, n_);
  J_all_.setZero(3 * m_, n_);
  y_.resize(m_, 3);
  y_.setZero();
  R_y_.resize(3 * m_, 3 * m_);
  R_y_.setZero();
}

void ContactKinematics::compute(const Eigen::Ref<const Eigen::VectorXd>& q_sensor) {
  for (int i = 0; i < n_; ++i) {
    q_pin_[i] = q_sensor[pin_of_sensor_[static_cast<std::size_t>(i)]];
  }
  pinocchio::computeJointJacobians(model_, data_, q_pin_);
  pinocchio::updateFramePlacements(model_, data_);

  const pinocchio::SE3& oMi = data_.oMf[imu_id_];
  const Mat3 R_IO = oMi.rotation().transpose();
  const Vec3 p_I = oMi.translation();

  J_I_.setZero();
  pinocchio::getFrameJacobian(model_, data_, imu_id_, pinocchio::LOCAL_WORLD_ALIGNED, J_I_);

  for (int i = 0; i < m_; ++i) {
    const pinocchio::FrameIndex fid = contact_ids_[static_cast<std::size_t>(i)];
    const Vec3 yi = R_IO * (data_.oMf[fid].translation() - p_I);
    y_.row(i) = yi.transpose();

    J_C_.setZero();
    pinocchio::getFrameJacobian(model_, data_, fid, pinocchio::LOCAL_WORLD_ALIGNED, J_C_);

    tmp_3n_.noalias() = J_C_.topRows<3>() - J_I_.topRows<3>();
    J_pin_.noalias() = R_IO * tmp_3n_;
    tmp_3n_.noalias() = R_IO * J_I_.bottomRows<3>();
    J_pin_.noalias() += so3::skew(yi) * tmp_3n_;

    const auto& off = off_path_[static_cast<std::size_t>(i)];
    for (int col = 0; col < n_; ++col) {
      if (off[static_cast<std::size_t>(col)]) {
        J_pin_.col(col).setZero();
      }
      J_all_.block<3, 1>(3 * i, sensor_column_[static_cast<std::size_t>(col)]) = J_pin_.col(col);
    }
  }
}

void ContactKinematics::compute_covariance(const KinematicNoise& noise) {
  R_y_.noalias() = J_all_ * J_all_.transpose();
  R_y_ *= noise.sigma2_q;
  for (int i = 0; i < m_; ++i) {
    R_y_(3 * i + 0, 3 * i + 0) += noise.sigma2_kin[0];
    R_y_(3 * i + 1, 3 * i + 1) += noise.sigma2_kin[1];
    R_y_(3 * i + 2, 3 * i + 2) += noise.sigma2_kin[2];
  }
}

pinocchio::SE3 ContactKinematics::root_to_imu() const { return model_.frames[imu_id_].placement; }

bool ContactKinematics::imu_on_root() const { return model_.frames[imu_id_].parentJoint == 0; }

}  // namespace legged::online
