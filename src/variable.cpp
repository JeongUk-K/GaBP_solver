#include <my_gbp_cpp/variable.hpp>
#include "covariance.hpp"

#include <Eigen/Cholesky>

#include <stdexcept>

namespace my_gbp {
namespace detail {

Matrix inverse_covariance(const Matrix& covariance, Eigen::Index size) {
    if (size <= 0 || covariance.rows() != size || covariance.cols() != size
        || !covariance.allFinite() || !covariance.isApprox(covariance.transpose())) {
        throw std::invalid_argument("Covariance must be finite, symmetric, and match the state or residual dimension");
    }
    Eigen::LLT<Matrix> decomposition(covariance);
    if (decomposition.info() != Eigen::Success) {
        throw std::invalid_argument("Covariance must be positive definite");
    }
    const Matrix precision = decomposition.solve(Matrix::Identity(size, size));
    if (!precision.allFinite()) {
        throw std::invalid_argument("Covariance must have finite precision");
    }
    return precision;
}

}  // namespace detail

Gaussian::Gaussian(const Manifold& manifold, const Matrix& reference)
    : eta(Vector::Zero(manifold.dofs)), lam(Matrix::Zero(manifold.dofs, manifold.dofs)),
      reference(reference) {}

Gaussian Gaussian::rebase(const Manifold& manifold, const Matrix& new_reference) const {
    Gaussian result(manifold, new_reference);
    const Vector offset = manifold.local(reference, new_reference);
    if (manifold.geometry == Geometry::Euclidean) {
        result.eta = eta - lam * offset;
        result.lam = lam;
    } else {
        const Matrix jacobian = manifold.rebase_jacobian(reference, new_reference, offset);
        result.eta = jacobian.transpose() * (eta - lam * offset);
        const Matrix rebased_lam = jacobian.transpose() * lam * jacobian;
        result.lam = 0.5 * (rebased_lam + rebased_lam.transpose());
    }
    return result;
}

Variable::Variable(std::size_t id, Manifold manifold, Matrix mean, Matrix covariance,
                   std::optional<Matrix> initial_covariance)
    : id(id), manifold(manifold), mean(std::move(mean)), cov(std::move(covariance)),
      prior(manifold, this->mean), belief(manifold, this->mean),
      seed_new_edges(initial_covariance.has_value()) {
    prior.lam = detail::inverse_covariance(cov, manifold.dofs);
    if (initial_covariance) {
        belief.lam = detail::inverse_covariance(*initial_covariance, manifold.dofs);
        cov = std::move(*initial_covariance);
    }
}

}  // namespace my_gbp
