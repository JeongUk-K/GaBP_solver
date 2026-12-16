#pragma once

#include <my_gbp_cpp/manifold.hpp>

namespace my_gbp::detail {

Matrix inverse_covariance(const Matrix& covariance, Eigen::Index size);

}  // namespace my_gbp::detail
