#pragma once

#include <Eigen/Core>

#include <functional>
#include <memory>

namespace my_gbp {

using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

enum class Geometry { Euclidean, SE2, Custom };

class Manifold {
public:
    using Retract = std::function<Matrix(const Matrix&, const Vector&)>;
    using Local = std::function<Vector(const Matrix&, const Matrix&)>;
    // Derivative of local(reference, retract(state, delta)) at delta = 0.
    using LocalJacobian = std::function<Matrix(const Matrix&, const Matrix&)>;
    using StateValidator = std::function<bool(const Matrix&)>;

    const Geometry geometry;
    const Eigen::Index dofs;

    Manifold(Geometry geometry, Eigen::Index dofs);
    static Manifold se3();
    bool is_se3() const;
    // The callbacks must be safe to call concurrently from OpenMP workers.
    static Manifold custom(Eigen::Index dofs, Eigen::Index state_rows, Eigen::Index state_cols,
                           Retract retract, Local local, LocalJacobian local_jacobian,
                           StateValidator validate_state = {});

    bool accepts(const Matrix& state) const;
    Matrix retract(const Matrix& state, const Vector& delta) const;
    Vector local(const Matrix& reference, const Matrix& state) const;
    Matrix local_jacobian(const Vector& delta) const;
    Matrix rebase_jacobian(const Matrix& reference, const Matrix& state, const Vector& offset) const;

private:
    struct Operations;
    std::shared_ptr<const Operations> operations_;

    Manifold(Eigen::Index dofs, std::shared_ptr<const Operations> operations);
};

}  // namespace my_gbp
