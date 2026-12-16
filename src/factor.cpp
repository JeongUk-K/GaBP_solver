#include <my_gbp_cpp/factor.hpp>
#include "covariance.hpp"

#include <cmath>
#include <stdexcept>

namespace my_gbp {
namespace {

std::vector<Eigen::Index> factor_offsets(const std::vector<const Variable*>& variables) {
    std::vector<Eigen::Index> offsets{0};
    for (const auto* variable : variables) {
        offsets.push_back(offsets.back() + variable->manifold.dofs);
    }
    return offsets;
}

struct LossEvaluation {
    double energy;
    double weight;
};

LossEvaluation evaluate_huber(double squared_norm, double threshold) {
    const double norm = std::sqrt(squared_norm);
    if (norm <= threshold) {
        return {0.5 * squared_norm, 1.0};
    }
    return {threshold * (norm - 0.5 * threshold), threshold / norm};
}

}  // namespace

Factor::Factor(std::size_t id, std::vector<const Variable*> variables, Matrix covariance,
               Residual residual, Jacobian jacobian, bool parallel_relinearization,
               std::optional<double> huber_threshold)
    : id(id), variables(std::move(variables)), offsets(factor_offsets(this->variables)),
      covariance(std::move(covariance)),
      precision(detail::inverse_covariance(this->covariance, this->covariance.rows())),
      residual(std::move(residual)), jacobian(std::move(jacobian)), huber_threshold(huber_threshold),
      references(states()),
      information({Geometry::Euclidean, offsets.back()}, Matrix::Zero(offsets.back(), 1)),
      parallel_relinearization(parallel_relinearization) {
    if (!this->residual || !this->jacobian) {
        throw std::invalid_argument("A factor requires an analytic Jacobian and a residual");
    }
    if (huber_threshold && (!std::isfinite(*huber_threshold) || *huber_threshold <= 0.0)) {
        throw std::invalid_argument("Huber threshold must be finite and positive");
    }
    for (std::size_t i = 0; i < this->variables.size(); ++i) {
        const auto& variable = *this->variables[i];
        messages.emplace_back(variable.manifold, references[i]);
        if (variable.seed_new_edges) {
            initial_cavities.resize(this->variables.size());
            auto& seed = initial_cavities[i].emplace(variable.manifold, references[i]);
            seed.lam = variable.belief.lam;
        }
    }
    linearize(references);
}

States Factor::states() const {
    States result;
    result.reserve(variables.size());
    for (const auto* variable : variables) {
        result.push_back(variable->mean);
    }
    return result;
}

Vector Factor::evaluate_residual(const States& states) const {
    Vector value = residual(states);
    if (value.size() != covariance.rows() || !value.allFinite()) {
        throw std::invalid_argument("Residual must be finite and match the measurement dimension");
    }
    return value;
}

double Factor::energy() const {
    const Vector error = evaluate_residual(states());
    const double squared_norm = error.dot(precision * error);
    if (huber_threshold) {
        return evaluate_huber(squared_norm, *huber_threshold).energy;
    }
    return 0.5 * squared_norm;
}

void Factor::linearize(States states) {
    const Matrix J = jacobian(states);
    if (J.rows() != covariance.rows() || J.cols() != offsets.back() || !J.allFinite()) {
        throw std::invalid_argument("Analytic Jacobian must have shape (residual dimension, total tangent dimension)");
    }
    const Vector error = evaluate_residual(states);
    Matrix weighted_transpose = J.transpose() * precision;
    if (huber_threshold) {
        const double squared_norm = error.dot(precision * error);
        weighted_transpose *= evaluate_huber(squared_norm, *huber_threshold).weight;
    }
    information.eta = -weighted_transpose * error;
    const Matrix lam = weighted_transpose * J;
    information.lam = 0.5 * (lam + lam.transpose());
    references = std::move(states);
}

}  // namespace my_gbp
