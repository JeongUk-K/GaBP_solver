#pragma once

#include <Eigen/Core>

namespace gabp::factors::se2 {

// Pose matrices are 3x3 homogeneous transforms. Jacobians use right tangent increments.
using PoseView = Eigen::Ref<const Eigen::MatrixXd>;

Eigen::Matrix3d inverse_pose(const Eigen::Matrix3d& pose);

// Precompute the inverse measurement once when registering a pose factor.
Eigen::Vector3d pose_prior_residual(const Eigen::Matrix3d& inverse_measurement, const PoseView& pose);
Eigen::Matrix3d pose_prior_jacobian(const Eigen::Matrix3d& inverse_measurement, const PoseView& pose);
Eigen::Vector3d odometry_residual(const Eigen::Matrix3d& inverse_measurement,
                                  const PoseView& first, const PoseView& second);
Eigen::Matrix<double, 3, 6> odometry_jacobian(const Eigen::Matrix3d& inverse_measurement,
                                             const PoseView& first, const PoseView& second);

// Range is in metres and bearing is in radians in the observer frame.
Eigen::Vector2d landmark_observation_residual(const PoseView& observer, const Eigen::Vector2d& landmark,
                                              const Eigen::Vector2d& measurement);
Eigen::Matrix<double, 2, 3> landmark_observation_jacobian(const PoseView& observer,
                                                         const Eigen::Vector2d& landmark);
Eigen::Vector2d robot_observation_residual(const PoseView& observer, const PoseView& target,
                                           const Eigen::Vector2d& measurement);
Eigen::Matrix<double, 2, 6> robot_observation_jacobian(const PoseView& observer, const PoseView& target);

}  // namespace gabp::factors::se2
