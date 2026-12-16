#pragma once

#include <Eigen/Core>

namespace gabp::factors::se3 {

using Tangent = Eigen::Matrix<double, 6, 1>;
using PriorJacobian = Eigen::Matrix<double, 6, 6>;
using BetweenJacobian = Eigen::Matrix<double, 6, 12>;

// Poses are 4x4 transforms. Tangent vectors are [translation, rotation].
// Jacobian columns correspond to right increments, ordered first pose then second pose.
Tangent pose_prior_residual(const Eigen::Matrix4d& measurement, const Eigen::MatrixXd& pose);
PriorJacobian pose_prior_jacobian(const Eigen::Matrix4d& measurement, const Eigen::MatrixXd& pose);
Tangent between_residual(const Eigen::Matrix4d& measurement,
                         const Eigen::MatrixXd& first, const Eigen::MatrixXd& second);
BetweenJacobian between_jacobian(const Eigen::Matrix4d& measurement,
                                 const Eigen::MatrixXd& first, const Eigen::MatrixXd& second);

}  // namespace gabp::factors::se3
