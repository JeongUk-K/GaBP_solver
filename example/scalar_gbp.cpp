#include <my_gbp_cpp/gbp.hpp>

#include <iostream>

int main() {
    using namespace my_gbp;

    Options options;
    options.nonlinear_factors = false;  // Both factors in this example are linear.
    options.eta_damping = 0.2;
    FactorGraph graph(options);

    const Manifold euclidean(Geometry::Euclidean, 1);
    const Matrix initial = Matrix::Zero(1, 1);
    const Matrix weak_prior_covariance = Matrix::Constant(1, 1, 1e6);
    const Matrix measurement_covariance = Matrix::Constant(1, 1, 0.04);
    const auto& first = graph.add_variable(euclidean, initial, weak_prior_covariance);
    const auto& second = graph.add_variable(euclidean, initial, weak_prior_covariance);

    graph.add_factor({&first}, measurement_covariance,
        [](const States& states) -> Vector {
            return Vector::Constant(1, states[0](0, 0) - 1.0);
        },
        [](const States&) -> Matrix {
            return Matrix::Identity(1, 1);
        });

    graph.add_native_factor({&first, &second}, measurement_covariance,
        [](const States& states) -> Vector {
            return Vector::Constant(1, states[1](0, 0) - states[0](0, 0) - 2.0);
        },
        [](const States&) -> Matrix {
            Matrix jacobian(1, 2);
            jacobian << -1.0, 1.0;
            return jacobian;
        });

    constexpr double update_weight = 0.8;
    for (int sweep = 0; sweep < 25; ++sweep) {
        graph.synchronous_iteration(true, update_weight);
    }
    std::cout << first.mean(0, 0) << ", " << second.mean(0, 0) << '\n';
}
