#pragma once

#include <my_gbp_cpp/graph.hpp>

namespace my_gbp {

class MultiRobotGraph_my_gbp {
public:
    using Endpoint = std::pair<std::size_t, std::size_t>;

    explicit MultiRobotGraph_my_gbp(std::vector<std::shared_ptr<FactorGraph>> graphs);
    ~MultiRobotGraph_my_gbp();

    // Each endpoint is (robot index, graph-local variable ID), in Jacobian order.
    std::size_t add_cross_factor(const std::vector<Endpoint>& endpoints,
                                 Matrix covariance, Factor::Residual residual, Factor::Jacobian jacobian,
                                 std::optional<double> huber_threshold = std::nullopt);
    // Endpoint order determines Jacobian block order. Callbacks must be safe on OpenMP workers.
    std::size_t add_native_cross_factor(const std::vector<Endpoint>& endpoints, Matrix covariance,
                                        Factor::Residual residual, Factor::Jacobian jacobian,
                                        std::optional<double> huber_threshold = std::nullopt);
    std::size_t add_robot_observation(const Endpoint& observer, const Endpoint& target,
                                      const Eigen::Vector2d& measurement, Matrix covariance,
                                      std::optional<double> huber_threshold = std::nullopt);
    std::size_t add_se3_between(const Endpoint& first, const Endpoint& second,
                                const Eigen::Matrix4d& measurement, Matrix covariance,
                                std::optional<double> huber_threshold = std::nullopt);
    void remove_cross_factor(std::size_t factor_id);
    void iterate_internal_parallel(std::size_t sweeps, bool local_relin = true, double update_weight = 1.0);
    void iterate_external(bool local_relin = true, double update_weight = 1.0);

private:
    std::vector<Variable*> cross_variables(const std::vector<Endpoint>& endpoints) const;
    std::size_t attach_cross_factor(const std::vector<Variable*>& variables, Matrix covariance,
                                    Factor::Residual residual, Factor::Jacobian jacobian,
                                    bool parallel_relinearization, std::optional<double> huber_threshold);
    static void detach(const Factor& factor);

    std::vector<std::shared_ptr<FactorGraph>> graphs_;
    FactorGraph cross_graph_;
};

}  // namespace my_gbp
