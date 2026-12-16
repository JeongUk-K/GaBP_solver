#pragma once

#include <my_gbp_cpp/manifold.hpp>

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace my_gbp {

struct Gaussian {
    Vector eta;
    Matrix lam;
    Matrix reference;

    Gaussian(const Manifold& manifold, const Matrix& reference);
    Gaussian rebase(const Manifold& manifold, const Matrix& new_reference) const;
};

struct Factor;

struct Variable {
    std::size_t id;
    Manifold manifold;
    Matrix mean;
    Matrix cov;
    Gaussian prior;
    Gaussian belief;
    bool seed_new_edges;
    std::vector<std::pair<const Factor*, std::size_t>> edges;
    std::size_t external_edge_count = 0;

    Variable(std::size_t id, Manifold manifold, Matrix mean, Matrix covariance,
             std::optional<Matrix> initial_covariance = std::nullopt);
};

}  // namespace my_gbp
