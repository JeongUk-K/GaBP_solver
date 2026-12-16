#pragma once

#include <my_gbp_cpp/factor.hpp>

#include <deque>
#include <memory>

namespace my_gbp {

class MultiRobotGraph_my_gbp;

struct Options {
    bool nonlinear_factors = true;
    double eta_damping = 0.0;
    double beta = 0.0;
    int num_undamped_iters = 0;
    int min_linear_iters = 0;
};

class FactorGraph {
public:
    explicit FactorGraph(Options options = {});
    FactorGraph(const FactorGraph&) = delete;
    FactorGraph& operator=(const FactorGraph&) = delete;

    const Variable& add_variable(Manifold manifold, Matrix mean, Matrix covariance,
                                 std::optional<Matrix> initial_covariance = std::nullopt);
    const Factor& add_factor(std::vector<const Variable*> variables, Matrix covariance,
                             Factor::Residual residual, Factor::Jacobian jacobian,
                             std::optional<double> huber_threshold = std::nullopt);
    // Both callbacks and their captured data must be safe to use on OpenMP workers.
    const Factor& add_native_factor(std::vector<const Variable*> variables, Matrix covariance,
                                    Factor::Residual residual, Factor::Jacobian jacobian,
                                    std::optional<double> huber_threshold = std::nullopt);
    const Factor& add_pose_prior(const Variable* variable, const Eigen::Matrix3d& measurement, Matrix covariance,
                                std::optional<double> huber_threshold = std::nullopt);
    const Factor& add_odometry(const Variable* first, const Variable* second,
                               const Eigen::Matrix3d& measurement, Matrix covariance,
                               std::optional<double> huber_threshold = std::nullopt);
    const Factor& add_se3_prior(const Variable* variable, const Eigen::Matrix4d& measurement, Matrix covariance,
                                std::optional<double> huber_threshold = std::nullopt);
    const Factor& add_se3_between(const Variable* first, const Variable* second,
                                  const Eigen::Matrix4d& measurement, Matrix covariance,
                                  std::optional<double> huber_threshold = std::nullopt);
    const Factor& add_landmark_observation(const Variable* observer, const Eigen::Vector2d& landmark,
                                           const Eigen::Vector2d& measurement, Matrix covariance,
                                           std::optional<double> huber_threshold = std::nullopt);
    // Range in metres and bearing in radians, measured in the observer's frame.
    const Factor& add_robot_observation(const Variable* observer, const Variable* target,
                                        const Eigen::Vector2d& measurement, Matrix covariance,
                                        std::optional<double> huber_threshold = std::nullopt);
    // Drop variables with lower IDs and their incident factors. Other IDs and messages are retained.
    std::vector<std::size_t> prune_before(std::size_t first_variable_id);
    void compute_all_factors();
    void relinearise_factors();
    void compute_all_messages(bool local_relin = true);
    void update_all_beliefs(double update_weight = 1.0);
    void synchronous_iteration(bool local_relin = true, double update_weight = 1.0);
    double energy() const;
    States get_states() const;
    double mean_change(const States& previous) const;
    std::size_t variable_count() const { return variables_.size(); }
    std::size_t factor_count() const { return factors_.size(); }
    std::size_t edge_count() const;
    const Variable& variable(std::size_t id) const { return variables_.at(id - first_variable_id_); }
    const Factor& factor(std::size_t id) const;
    std::vector<std::size_t> factor_ids() const;

    Options options;

private:
    friend class MultiRobotGraph_my_gbp;
    static std::pair<Factor::Residual, Factor::Jacobian> robot_observation_callbacks(
        const Variable* observer, const Variable* target, const Eigen::Vector2d& measurement);
    static std::pair<Factor::Residual, Factor::Jacobian> se3_between_callbacks(
        const Variable* first, const Variable* second, const Eigen::Matrix4d& measurement);
    const Factor& add_factor_impl(std::vector<const Variable*> variables, Matrix covariance,
                                  Factor::Residual residual, Factor::Jacobian jacobian,
                                  bool parallel_relinearization, std::optional<double> huber_threshold);
    const Factor& attach_factor(const std::vector<Variable*>& variables, Matrix covariance,
                                Factor::Residual residual, Factor::Jacobian jacobian,
                                bool parallel_relinearization, std::optional<double> huber_threshold);
    static Gaussian cavity(const Variable& variable, const Matrix& reference, const Factor* excluded);
    static void update_belief(Variable& variable, double update_weight);
    std::vector<Gaussian> outgoing(const Factor& factor, double damping) const;

    std::size_t first_variable_id_ = 0;
    std::size_t next_factor_id_ = 0;
    std::deque<Variable> variables_;
    std::vector<std::unique_ptr<Factor>> factors_;
};

}  // namespace my_gbp
