#include "my_gbp_cpp/factors/se2_factors.h"

#include <cmath>

namespace gabp::factors::se2 {
namespace {

Eigen::Vector3d pose_error(const Eigen::Matrix3d& error) {
    return {error(0, 2), error(1, 2), std::atan2(error(1, 0), error(0, 0))};
}

Eigen::Vector2d quarter_turn(const Eigen::Vector2d& xy) {
    return {-xy.y(), xy.x()};
}

Eigen::Vector2d local_landmark(const PoseView& pose, const Eigen::Vector2d& landmark) {
    return pose.topLeftCorner<2, 2>().transpose() * (landmark - pose.topRightCorner<2, 1>());
}

Eigen::Vector2d range_bearing_error(const Eigen::Vector2d& local, const Eigen::Vector2d& measurement) {
    const double distance = local.norm();
    if (distance < 1e-9) {
        return Eigen::Vector2d::Zero();
    }
    const double angle_error = std::atan2(local.y(), local.x()) - measurement.y();
    return {distance - measurement.x(), std::atan2(std::sin(angle_error), std::cos(angle_error))};
}

Eigen::Matrix2d range_bearing_derivative(const Eigen::Vector2d& local, double distance) {
    Eigen::Matrix2d derivative;
    derivative.row(0) = local.transpose() / distance;
    derivative.row(1) = quarter_turn(local).transpose() / (distance * distance);
    return derivative;
}

}  // namespace

Eigen::Matrix3d inverse_pose(const Eigen::Matrix3d& pose) {
    Eigen::Matrix3d inverse = Eigen::Matrix3d::Identity();
    inverse.topLeftCorner<2, 2>() = pose.topLeftCorner<2, 2>().transpose();
    inverse.topRightCorner<2, 1>() = -inverse.topLeftCorner<2, 2>() * pose.topRightCorner<2, 1>();
    return inverse;
}

Eigen::Vector3d pose_prior_residual(const Eigen::Matrix3d& inverse_measurement, const PoseView& pose) {
    return pose_error(inverse_measurement * pose);
}

Eigen::Matrix3d pose_prior_jacobian(const Eigen::Matrix3d& inverse_measurement, const PoseView& pose) {
    Eigen::Matrix3d jacobian = Eigen::Matrix3d::Identity();
    jacobian.topLeftCorner<2, 2>() = inverse_measurement.topLeftCorner<2, 2>() * pose.topLeftCorner<2, 2>();
    return jacobian;
}

Eigen::Vector3d odometry_residual(const Eigen::Matrix3d& inverse_measurement,
                                  const PoseView& first, const PoseView& second) {
    const Eigen::Matrix3d prediction = inverse_pose(first) * second;
    return pose_error(inverse_measurement * prediction);
}

Eigen::Matrix<double, 3, 6> odometry_jacobian(const Eigen::Matrix3d& inverse_measurement,
                                             const PoseView& first, const PoseView& second) {
    const auto first_rotation = first.topLeftCorner<2, 2>().transpose();
    const Eigen::Vector2d translation =
        first_rotation * (second.topRightCorner<2, 1>() - first.topRightCorner<2, 1>());
    const auto measured_rotation = inverse_measurement.topLeftCorner<2, 2>();
    Eigen::Matrix<double, 3, 6> jacobian = Eigen::Matrix<double, 3, 6>::Zero();
    jacobian.topLeftCorner<2, 2>() = -measured_rotation;
    jacobian.block<2, 1>(0, 2) = -measured_rotation * quarter_turn(translation);
    jacobian.block<2, 2>(0, 3) = measured_rotation * first_rotation * second.topLeftCorner<2, 2>();
    jacobian(2, 2) = -1.0;
    jacobian(2, 5) = 1.0;
    return jacobian;
}

Eigen::Vector2d landmark_observation_residual(const PoseView& observer, const Eigen::Vector2d& landmark,
                                              const Eigen::Vector2d& measurement) {
    return range_bearing_error(local_landmark(observer, landmark), measurement);
}

Eigen::Matrix<double, 2, 3> landmark_observation_jacobian(const PoseView& observer,
                                                         const Eigen::Vector2d& landmark) {
    const Eigen::Vector2d local = local_landmark(observer, landmark);
    const double distance = local.norm();
    if (distance < 1e-9) {
        return Eigen::Matrix<double, 2, 3>::Zero();
    }
    const auto derivative = range_bearing_derivative(local, distance);
    Eigen::Matrix<double, 2, 3> jacobian;
    jacobian.leftCols<2>() = -derivative;
    jacobian.col(2) = -derivative * quarter_turn(local);
    return jacobian;
}

Eigen::Vector2d robot_observation_residual(const PoseView& observer, const PoseView& target,
                                           const Eigen::Vector2d& measurement) {
    return range_bearing_error(local_landmark(observer, target.topRightCorner<2, 1>()), measurement);
}

Eigen::Matrix<double, 2, 6> robot_observation_jacobian(const PoseView& observer, const PoseView& target) {
    const Eigen::Vector2d local = local_landmark(observer, target.topRightCorner<2, 1>());
    const double distance = local.norm();
    if (distance < 1e-9) {
        return Eigen::Matrix<double, 2, 6>::Zero();
    }
    const auto derivative = range_bearing_derivative(local, distance);
    Eigen::Matrix<double, 2, 6> jacobian = Eigen::Matrix<double, 2, 6>::Zero();
    jacobian.leftCols<2>() = -derivative;
    jacobian.col(2) = -derivative * quarter_turn(local);
    jacobian.block<2, 2>(0, 3) = derivative * observer.topLeftCorner<2, 2>().transpose()
                                            * target.topLeftCorner<2, 2>();
    return jacobian;
}

}  // namespace gabp::factors::se2
