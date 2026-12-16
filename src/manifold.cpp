#include <my_gbp_cpp/manifold.hpp>

#include <Eigen/LU>

#include <cmath>
#include <stdexcept>
#include <utility>

namespace my_gbp {
namespace {

double sinc(double angle) {
    return angle == 0.0 ? 1.0 : std::sin(angle) / angle;
}

Eigen::Matrix2d translation_map(double theta) {
    const double a = sinc(theta);
    const double half_sinc = sinc(theta / 2.0);
    const double b = 0.5 * theta * half_sinc * half_sinc;
    return (Eigen::Matrix2d() << a, -b, b, a).finished();
}

}  // namespace

struct Manifold::Operations {
    Eigen::Index state_rows;
    Eigen::Index state_cols;
    Retract retract;
    Local local;
    LocalJacobian local_jacobian;
    StateValidator validate_state;
};

Manifold::Manifold(Geometry geometry, Eigen::Index dofs) : geometry(geometry), dofs(dofs) {
    if ((geometry != Geometry::Euclidean || dofs <= 0) && (geometry != Geometry::SE2 || dofs != 3)) {
        throw std::invalid_argument("Invalid built-in manifold or tangent dimension");
    }
}

Manifold::Manifold(Eigen::Index dofs, std::shared_ptr<const Operations> operations)
    : geometry(Geometry::Custom), dofs(dofs), operations_(std::move(operations)) {}

Manifold Manifold::custom(Eigen::Index dofs, Eigen::Index state_rows, Eigen::Index state_cols,
                          Retract retract, Local local, LocalJacobian local_jacobian,
                          StateValidator validate_state) {
    if (dofs <= 0 || state_rows <= 0 || state_cols <= 0 || !retract || !local || !local_jacobian) {
        throw std::invalid_argument("A custom manifold requires positive dimensions, retract, local, and a local Jacobian");
    }
    return Manifold(dofs, std::make_shared<const Operations>(Operations{
        state_rows, state_cols, std::move(retract), std::move(local),
        std::move(local_jacobian), std::move(validate_state),
    }));
}

bool Manifold::accepts(const Matrix& state) const {
    if (operations_) {
        return state.rows() == operations_->state_rows && state.cols() == operations_->state_cols
            && state.allFinite() && (!operations_->validate_state || operations_->validate_state(state));
    }
    const Eigen::Index cols = geometry == Geometry::Euclidean ? 1 : 3;
    return state.rows() == dofs && state.cols() == cols && state.allFinite();
}

Matrix Manifold::retract(const Matrix& state, const Vector& delta) const {
    if (operations_) {
        Matrix result = operations_->retract(state, delta);
        if (result.rows() != operations_->state_rows || result.cols() != operations_->state_cols || !result.allFinite()) {
            throw std::invalid_argument("Manifold retract must return a finite state of the registered shape");
        }
        return result;
    }
    if (geometry == Geometry::Euclidean) {
        return state.col(0) + delta;
    }

    const double theta = delta(2);
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    Eigen::Matrix3d increment = Eigen::Matrix3d::Identity();
    increment.topLeftCorner<2, 2>() << c, -s, s, c;
    increment.topRightCorner<2, 1>() = translation_map(theta) * delta.head<2>();
    return state * increment;
}

Vector Manifold::local(const Matrix& reference, const Matrix& state) const {
    if (operations_) {
        Vector result = operations_->local(reference, state);
        if (result.size() != dofs || !result.allFinite()) {
            throw std::invalid_argument("Manifold local must return a finite vector of the tangent dimension");
        }
        return result;
    }
    if (geometry == Geometry::Euclidean) {
        return state.col(0) - reference.col(0);
    }

    const auto inverse_rotation = reference.topLeftCorner<2, 2>().transpose();
    const Eigen::Matrix2d rotation = inverse_rotation * state.topLeftCorner<2, 2>();
    const double theta = std::atan2(rotation(1, 0), rotation(0, 0));
    const Eigen::Vector2d translation =
        inverse_rotation * (state.topRightCorner<2, 1>() - reference.topRightCorner<2, 1>());
    Eigen::Vector3d delta;
    delta.head<2>() = translation_map(theta).partialPivLu().solve(translation);
    delta(2) = theta;
    return delta;
}

Matrix Manifold::local_jacobian(const Vector& delta) const {
    if (operations_) {
        throw std::invalid_argument("A registered manifold's local Jacobian requires both reference states");
    }
    if (geometry == Geometry::Euclidean) {
        return Matrix::Identity(dofs, dofs);
    }

    const double theta = delta(2);
    const double theta2 = theta * theta;
    const double c = std::abs(theta) < 0.1
        ? theta * (1.0 / 6.0 - theta2 / 120.0 + theta2 * theta2 / 5040.0
                   - theta2 * theta2 * theta2 / 362880.0)
        : (theta - std::sin(theta)) / theta2;
    const double half_sinc = sinc(theta / 2.0);
    const double d = 0.5 * half_sinc * half_sinc;
    const Eigen::Vector2d perpendicular(-delta(1), delta(0));

    Eigen::Matrix3d right_jacobian = Eigen::Matrix3d::Identity();
    right_jacobian.topLeftCorner<2, 2>() = translation_map(-theta);
    right_jacobian.topRightCorner<2, 1>() = c * delta.head<2>() + d * perpendicular;
    return right_jacobian.partialPivLu().solve(Eigen::Matrix3d::Identity());
}

Matrix Manifold::rebase_jacobian(const Matrix& reference, const Matrix& state, const Vector& offset) const {
    if (!operations_) {
        return local_jacobian(offset);
    }
    Matrix jacobian = operations_->local_jacobian(reference, state);
    if (jacobian.rows() != dofs || jacobian.cols() != dofs || !jacobian.allFinite()) {
        throw std::invalid_argument("Manifold local Jacobian must be finite and square in the tangent dimension");
    }
    return jacobian;
}

}  // namespace my_gbp
