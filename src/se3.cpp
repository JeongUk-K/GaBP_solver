#include <my_gbp_cpp/manifold.hpp>

#include <Eigen/Geometry>

#include <cmath>

namespace my_gbp {
namespace {

using Eigen::Matrix3d;
using Eigen::Matrix4d;
using Eigen::Vector3d;
using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;

Matrix3d hat(const Vector3d& vector) {
    const double x = vector.x();
    const double y = vector.y();
    const double z = vector.z();
    return (Matrix3d() << 0, -z, y, z, 0, -x, -y, x, 0).finished();
}

struct RelativePose {
    Vector3d translation;
    Vector3d rotation_vector;
};

RelativePose relative_pose(const Matrix& reference, const Matrix& state) {
    const auto inverse_rotation = reference.topLeftCorner<3, 3>().transpose();
    const Matrix3d rotation = inverse_rotation * state.topLeftCorner<3, 3>();
    const Eigen::AngleAxisd angle_axis(rotation);
    return {inverse_rotation * (state.topRightCorner<3, 1>() - reference.topRightCorner<3, 1>()),
            angle_axis.angle() * angle_axis.axis()};
}

struct InverseTranslationCoefficients {
    double value;
    double derivative_over_angle;
};

// Coefficients of W² in the inverse SO(3) left Jacobian and its radial derivative.
InverseTranslationCoefficients inverse_translation_coefficients(double theta) {
    const double theta2 = theta * theta;
    if (theta < 0.1) {
        return {1.0 / 12.0 + theta2 * (1.0 / 720.0 + theta2 * (1.0 / 30240.0 + theta2 / 1209600.0)),
                1.0 / 360.0 + theta2 * (1.0 / 7560.0 + theta2 / 201600.0)};
    }
    const double half = 0.5 * theta;
    const double ratio = half / std::sin(half);
    const double half_cot = ratio * std::cos(half);
    return {(1.0 - half_cot) / theta2, (ratio * ratio + half_cot - 2.0) / (theta2 * theta2)};
}

Matrix retract_se3(const Matrix& state, const Vector& delta) {
    const Vector3d omega = delta.tail<3>();
    const double theta = omega.norm();
    const double theta2 = theta * theta;
    const double half_sinc = theta == 0.0 ? 1.0 : std::sin(0.5 * theta) / (0.5 * theta);
    const double a = 0.5 * half_sinc * half_sinc;
    const double b = theta < 0.1
        ? 1.0 / 6.0 + theta2 * (-1.0 / 120.0 + theta2 * (1.0 / 5040.0 - theta2 / 362880.0))
        : (theta - std::sin(theta)) / (theta2 * theta);
    const Matrix3d W = hat(omega);
    const Matrix3d W2 = W * W;
    Matrix4d increment = Matrix4d::Identity();
    increment.topLeftCorner<3, 3>() += half_sinc * std::cos(0.5 * theta) * W + a * W2;
    increment.topRightCorner<3, 1>() = (Matrix3d::Identity() + a * W + b * W2) * delta.head<3>();
    return state * increment;
}

Vector local_se3(const Matrix& reference, const Matrix& state) {
    const auto [translation, omega] = relative_pose(reference, state);
    const Matrix3d W = hat(omega);
    const double c = inverse_translation_coefficients(omega.norm()).value;
    Vector6d delta;
    delta.head<3>() = (Matrix3d::Identity() - 0.5 * W + c * W * W) * translation;
    delta.tail<3>() = omega;
    return delta;
}

Matrix local_jacobian_se3(const Matrix& reference, const Matrix& state) {
    const auto [translation, omega] = relative_pose(reference, state);
    const auto [c, dc_over_theta] = inverse_translation_coefficients(omega.norm());
    const Matrix3d W = hat(omega);
    const Matrix3d W2 = W * W;
    const Matrix3d right_inverse = Matrix3d::Identity() + 0.5 * W + c * W2;
    // Differentiate the log's inverse translation map with respect to omega.
    const Matrix3d translation_derivative = 0.5 * hat(translation)
        - c * (hat(W * translation) + W * hat(translation))
        + dc_over_theta * (W2 * translation) * omega.transpose();
    Matrix6d jacobian = Matrix6d::Zero();
    jacobian.topLeftCorner<3, 3>() = right_inverse;
    jacobian.topRightCorner<3, 3>() = translation_derivative * right_inverse;
    jacobian.bottomRightCorner<3, 3>() = right_inverse;
    return jacobian;
}

bool valid_se3(const Matrix& state) {
    constexpr double tolerance = 1e-9;
    const auto rotation = state.topLeftCorner<3, 3>();
    return state.row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), tolerance)
        && (rotation.transpose() * rotation).isApprox(Matrix3d::Identity(), tolerance)
        && std::abs(rotation.determinant() - 1.0) <= tolerance;
}

}  // namespace

Manifold Manifold::se3() {
    static const Manifold model = custom(6, 4, 4, retract_se3, local_se3, local_jacobian_se3, valid_se3);
    return model;
}

bool Manifold::is_se3() const {
    return operations_ == se3().operations_;
}

}  // namespace my_gbp
