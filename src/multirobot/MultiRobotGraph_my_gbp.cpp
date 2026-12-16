#include "my_gbp_cpp/multirobot/MultiRobotGraph_my_gbp.h"
#include <my_gbp_cpp/detail/parallel_for.hpp>

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace my_gbp {

MultiRobotGraph_my_gbp::MultiRobotGraph_my_gbp(std::vector<std::shared_ptr<FactorGraph>> graphs)
    : graphs_(std::move(graphs)) {
    if (graphs_.empty() || std::any_of(graphs_.begin(), graphs_.end(),
                                      [](const auto& graph) { return !graph; })) {
        throw std::invalid_argument("A multi-robot graph needs at least one valid robot graph");
    }
    cross_graph_.options = graphs_.front()->options;
}

MultiRobotGraph_my_gbp::~MultiRobotGraph_my_gbp() {
    for (const auto& factor : cross_graph_.factors_) {
        detach(*factor);
    }
}

std::size_t MultiRobotGraph_my_gbp::add_cross_factor(
    const std::vector<Endpoint>& endpoints, Matrix covariance,
    Factor::Residual residual, Factor::Jacobian jacobian, std::optional<double> huber_threshold) {
    return attach_cross_factor(cross_variables(endpoints), std::move(covariance),
                               std::move(residual), std::move(jacobian), false, huber_threshold);
}

std::size_t MultiRobotGraph_my_gbp::add_native_cross_factor(
    const std::vector<Endpoint>& endpoints, Matrix covariance,
    Factor::Residual residual, Factor::Jacobian jacobian, std::optional<double> huber_threshold) {
    return attach_cross_factor(cross_variables(endpoints), std::move(covariance),
                               std::move(residual), std::move(jacobian), true, huber_threshold);
}

std::size_t MultiRobotGraph_my_gbp::add_robot_observation(
    const Endpoint& observer, const Endpoint& target, const Eigen::Vector2d& measurement, Matrix covariance,
    std::optional<double> huber_threshold) {
    const auto variables = cross_variables({observer, target});
    auto [residual, jacobian] = FactorGraph::robot_observation_callbacks(variables[0], variables[1], measurement);
    return attach_cross_factor(variables, std::move(covariance), std::move(residual), std::move(jacobian),
                               true, huber_threshold);
}

std::size_t MultiRobotGraph_my_gbp::add_se3_between(
    const Endpoint& first, const Endpoint& second, const Eigen::Matrix4d& measurement,
    Matrix covariance, std::optional<double> huber_threshold) {
    const auto variables = cross_variables({first, second});
    auto [residual, jacobian] = FactorGraph::se3_between_callbacks(variables[0], variables[1], measurement);
    return attach_cross_factor(variables, std::move(covariance), std::move(residual), std::move(jacobian),
                               true, huber_threshold);
}

std::vector<Variable*> MultiRobotGraph_my_gbp::cross_variables(const std::vector<Endpoint>& endpoints) const {
    if (endpoints.size() < 2) {
        throw std::invalid_argument("A cross-robot factor needs variables from different robots");
    }
    std::vector<Variable*> variables;
    variables.reserve(endpoints.size());
    const auto* first_graph = graphs_.at(endpoints.front().first).get();
    bool crosses_robots = false;
    for (const auto& [robot_id, variable_id] : endpoints) {
        auto& graph = *graphs_.at(robot_id);
        auto* variable = &graph.variables_.at(variable_id - graph.first_variable_id_);
        if (std::find(variables.begin(), variables.end(), variable) != variables.end()) {
            throw std::invalid_argument("A factor cannot connect to the same variable twice");
        }
        variables.push_back(variable);
        crosses_robots |= &graph != first_graph;
    }
    if (!crosses_robots) {
        throw std::invalid_argument("A cross-robot factor needs variables from different robots");
    }
    return variables;
}

std::size_t MultiRobotGraph_my_gbp::attach_cross_factor(
    const std::vector<Variable*>& variables, Matrix covariance,
    Factor::Residual residual, Factor::Jacobian jacobian, bool parallel_relinearization,
    std::optional<double> huber_threshold) {
    const auto& factor = cross_graph_.attach_factor(variables, std::move(covariance),
        std::move(residual), std::move(jacobian), parallel_relinearization, huber_threshold);
    for (auto* variable : variables) {
        ++variable->external_edge_count;
    }
    return factor.id;
}

void MultiRobotGraph_my_gbp::detach(const Factor& factor) {
    for (const auto* endpoint : factor.variables) {
        // Endpoints are mutable nodes owned by robot graphs that outlive the cross factor.
        auto& variable = *const_cast<Variable*>(endpoint);
        auto& edges = variable.edges;
        edges.erase(std::remove_if(edges.begin(), edges.end(), [&](const auto& edge) {
            return edge.first == &factor;
        }), edges.end());
        --variable.external_edge_count;
    }
}

void MultiRobotGraph_my_gbp::remove_cross_factor(std::size_t factor_id) {
    const auto& factor = cross_graph_.factor(factor_id);
    auto& factors = cross_graph_.factors_;
    const auto match = std::find_if(factors.begin(), factors.end(),
                                    [&](const auto& candidate) { return candidate.get() == &factor; });
    detach(factor);
    factors.erase(match);
}

void MultiRobotGraph_my_gbp::iterate_internal_parallel(std::size_t sweeps, bool local_relin, double update_weight) {
    if (sweeps == 0) {
        return;
    }
    // Only independent graphs can run concurrently. Keep callbacks on the invoking thread.
    std::unordered_set<const FactorGraph*> unique_graphs;
    const bool requires_serial = std::any_of(graphs_.begin(), graphs_.end(), [&](const auto& graph) {
        return !unique_graphs.insert(graph.get()).second ||
            (local_relin && graph->options.nonlinear_factors &&
             std::any_of(graph->factors_.begin(), graph->factors_.end(),
                         [](const auto& factor) { return !factor->parallel_relinearization; }));
    });
    if (requires_serial) {
        for (std::size_t step = 0; step < sweeps; ++step) {
            for (const auto& graph : graphs_) {
                graph->synchronous_iteration(local_relin, update_weight);
            }
        }
        return;
    }

    // Cross-robot messages stay fixed until the next external sweep.
    detail::parallel_for(graphs_.size(), [&](std::size_t robot) {
        for (std::size_t step = 0; step < sweeps; ++step) {
            graphs_[robot]->synchronous_iteration(local_relin, update_weight);
        }
    });
}

void MultiRobotGraph_my_gbp::iterate_external(bool local_relin, double update_weight) {
    if (!(update_weight > 0.0 && update_weight <= 1.0)) {
        throw std::invalid_argument("update_weight must be in (0, 1]");
    }
    const Options& robot_options = graphs_.front()->options;
    if (!(robot_options.eta_damping >= 0.0 && robot_options.eta_damping < 1.0)) {
        throw std::invalid_argument("eta_damping must be in [0, 1)");
    }
    cross_graph_.options = robot_options;
    std::unordered_set<Variable*> endpoints;
    for (const auto& factor : cross_graph_.factors_) {
        for (const auto* endpoint : factor->variables) {
            endpoints.insert(const_cast<Variable*>(endpoint));
        }
    }
    // Cross factors read the latest robot beliefs and replace their messages as one batch.
    if (local_relin) {
        cross_graph_.relinearise_factors();
    }
    cross_graph_.compute_all_messages(local_relin);
    for (auto* endpoint : endpoints) {
        FactorGraph::update_belief(*endpoint, update_weight);
    }
}

}  // namespace my_gbp
