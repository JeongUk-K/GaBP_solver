#include <my_gbp_cpp/graph.hpp>
#include "my_gbp_cpp/factors/se3_factors.h"

#include <stdexcept>

namespace my_gbp {
namespace {

namespace se3 = gabp::factors::se3;

void check_se3(const Variable* variable) {
    if (!variable || !variable->manifold.is_se3()) {
        throw std::invalid_argument("This factor requires a native SE(3) pose variable");
    }
}

void check_measurement(const Eigen::Matrix4d& measurement) {
    if (!Manifold::se3().accepts(measurement)) {
        throw std::invalid_argument("SE(3) factor measurement must be a valid 4x4 pose");
    }
}

}  // namespace

const Factor& FactorGraph::add_se3_prior(const Variable* variable, const Eigen::Matrix4d& measurement,
                                         Matrix covariance, std::optional<double> huber_threshold) {
    check_se3(variable);
    check_measurement(measurement);
    return add_native_factor({variable}, std::move(covariance),
        [measurement](const States& states) -> Vector {
            return se3::pose_prior_residual(measurement, states.front());
        },
        [measurement](const States& states) -> Matrix {
            return se3::pose_prior_jacobian(measurement, states.front());
        }, huber_threshold);
}

std::pair<Factor::Residual, Factor::Jacobian> FactorGraph::se3_between_callbacks(
    const Variable* first, const Variable* second, const Eigen::Matrix4d& measurement) {
    check_se3(first);
    check_se3(second);
    check_measurement(measurement);
    return {
        [measurement](const States& states) -> Vector {
            return se3::between_residual(measurement, states[0], states[1]);
        },
        [measurement](const States& states) -> Matrix {
            return se3::between_jacobian(measurement, states[0], states[1]);
        },
    };
}

const Factor& FactorGraph::add_se3_between(const Variable* first, const Variable* second,
                                           const Eigen::Matrix4d& measurement, Matrix covariance,
                                           std::optional<double> huber_threshold) {
    auto [residual, jacobian] = se3_between_callbacks(first, second, measurement);
    return add_native_factor({first, second}, std::move(covariance), std::move(residual), std::move(jacobian),
                             huber_threshold);
}

}  // namespace my_gbp
