#include "my_gbp_cpp/factors/se3_factors.h"
#include <my_gbp_cpp/manifold.hpp>

namespace gabp::factors::se3 {
namespace {

const my_gbp::Manifold& pose_model() {
    static const auto model = my_gbp::Manifold::se3();
    return model;
}

PriorJacobian local_jacobian(const Eigen::Matrix4d& reference, const Eigen::MatrixXd& pose) {
    // Native SE(3) computes this Jacobian directly from the two poses.
    return pose_model().rebase_jacobian(reference, pose, my_gbp::Vector{});
}

PriorJacobian relative_adjoint(const Eigen::MatrixXd& first, const Eigen::MatrixXd& second) {
    const Eigen::Matrix3d second_inverse_rotation = second.topLeftCorner<3, 3>().transpose();
    const Eigen::Matrix3d rotation = second_inverse_rotation * first.topLeftCorner<3, 3>();
    const Eigen::Vector3d p = second_inverse_rotation
        * (first.topRightCorner<3, 1>() - second.topRightCorner<3, 1>());
    Eigen::Matrix3d skew;
    skew << 0, -p.z(), p.y(), p.z(), 0, -p.x(), -p.y(), p.x(), 0;

    PriorJacobian adjoint = PriorJacobian::Zero();
    adjoint.topLeftCorner<3, 3>() = rotation;
    adjoint.topRightCorner<3, 3>() = skew * rotation;
    adjoint.bottomRightCorner<3, 3>() = rotation;
    return adjoint;
}

}  // namespace

Tangent pose_prior_residual(const Eigen::Matrix4d& measurement, const Eigen::MatrixXd& pose) {
    return pose_model().local(measurement, pose);
}

PriorJacobian pose_prior_jacobian(const Eigen::Matrix4d& measurement, const Eigen::MatrixXd& pose) {
    return local_jacobian(measurement, pose);
}

Tangent between_residual(const Eigen::Matrix4d& measurement,
                         const Eigen::MatrixXd& first, const Eigen::MatrixXd& second) {
    return pose_prior_residual(first * measurement, second);
}

BetweenJacobian between_jacobian(const Eigen::Matrix4d& measurement,
                                 const Eigen::MatrixXd& first, const Eigen::MatrixXd& second) {
    const PriorJacobian second_jacobian = local_jacobian(first * measurement, second);
    BetweenJacobian jacobian;
    // Moving the first pose contributes a right increment of -Ad(second^-1 * first) * delta.
    jacobian.leftCols<6>() = -second_jacobian * relative_adjoint(first, second);
    jacobian.rightCols<6>() = second_jacobian;
    return jacobian;
}

}  // namespace gabp::factors::se3
