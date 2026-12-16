#pragma once

#include <my_gbp_cpp/variable.hpp>

#include <functional>

namespace my_gbp {

using States = std::vector<Matrix>;

struct Factor {
    using Residual = std::function<Vector(const States&)>;
    using Jacobian = std::function<Matrix(const States&)>;

    std::size_t id;
    std::vector<const Variable*> variables;
    std::vector<Eigen::Index> offsets;
    Matrix covariance;
    Matrix precision;
    Residual residual;
    Jacobian jacobian;
    const std::optional<double> huber_threshold;
    States references;
    Gaussian information;
    std::vector<Gaussian> messages;
    std::vector<std::optional<Gaussian>> initial_cavities;
    int iters_since_relin = 1;
    double eta_damping = 0.0;
    bool parallel_relinearization;

    Factor(std::size_t id, std::vector<const Variable*> variables, Matrix covariance,
           Residual residual, Jacobian jacobian, bool parallel_relinearization = false,
           std::optional<double> huber_threshold = std::nullopt);
    States states() const;
    Vector evaluate_residual(const States& states) const;
    double energy() const;
    void linearize(States states);
};

}  // namespace my_gbp
