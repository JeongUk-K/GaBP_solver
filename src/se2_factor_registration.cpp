#include <my_gbp_cpp/graph.hpp>
#include "my_gbp_cpp/factors/se2_factors.h"

#include <stdexcept>

namespace my_gbp {
namespace {

namespace se2 = gabp::factors::se2;

void check_se2(const Variable* variable) {
    if (!variable || variable->manifold.geometry != Geometry::SE2) {
        throw std::invalid_argument("This factor requires an SE(2) pose variable");
    }
}

}  // namespace

const Factor& FactorGraph::add_pose_prior(const Variable* variable, const Eigen::Matrix3d& measurement,
                                          Matrix covariance, std::optional<double> huber_threshold) {
    check_se2(variable);
    const Eigen::Matrix3d inverse = se2::inverse_pose(measurement);
    return add_native_factor({variable}, std::move(covariance),
        [inverse](const States& states) -> Vector { return se2::pose_prior_residual(inverse, states.front()); },
        [inverse](const States& states) -> Matrix { return se2::pose_prior_jacobian(inverse, states.front()); },
        huber_threshold);
}

const Factor& FactorGraph::add_odometry(const Variable* first, const Variable* second,
                                        const Eigen::Matrix3d& measurement, Matrix covariance,
                                        std::optional<double> huber_threshold) {
    check_se2(first);
    check_se2(second);
    const Eigen::Matrix3d inverse = se2::inverse_pose(measurement);
    return add_native_factor({first, second}, std::move(covariance),
        [inverse](const States& states) -> Vector { return se2::odometry_residual(inverse, states[0], states[1]); },
        [inverse](const States& states) -> Matrix { return se2::odometry_jacobian(inverse, states[0], states[1]); },
        huber_threshold);
}

const Factor& FactorGraph::add_landmark_observation(const Variable* observer, const Eigen::Vector2d& landmark,
                                                    const Eigen::Vector2d& measurement, Matrix covariance,
                                                    std::optional<double> huber_threshold) {
    check_se2(observer);
    if (!landmark.allFinite() || !measurement.allFinite()) {
        throw std::invalid_argument("Landmark coordinates and range-bearing measurements must be finite");
    }
    return add_native_factor({observer}, std::move(covariance),
        [landmark, measurement](const States& states) -> Vector {
            return se2::landmark_observation_residual(states.front(), landmark, measurement);
        },
        [landmark](const States& states) -> Matrix {
            return se2::landmark_observation_jacobian(states.front(), landmark);
        }, huber_threshold);
}

std::pair<Factor::Residual, Factor::Jacobian> FactorGraph::robot_observation_callbacks(
    const Variable* observer, const Variable* target, const Eigen::Vector2d& measurement) {
    check_se2(observer);
    check_se2(target);
    if (!measurement.allFinite()) {
        throw std::invalid_argument("Range-bearing measurements must be finite");
    }
    return {
        [measurement](const States& states) -> Vector {
            return se2::robot_observation_residual(states[0], states[1], measurement);
        },
        [](const States& states) -> Matrix {
            return se2::robot_observation_jacobian(states[0], states[1]);
        },
    };
}

const Factor& FactorGraph::add_robot_observation(const Variable* observer, const Variable* target,
                                                 const Eigen::Vector2d& measurement, Matrix covariance,
                                                 std::optional<double> huber_threshold) {
    auto [residual, jacobian] = robot_observation_callbacks(observer, target, measurement);
    return add_native_factor({observer, target}, std::move(covariance), std::move(residual), std::move(jacobian),
                             huber_threshold);
}

}  // namespace my_gbp
