"""Estimate two scalar states with a prior and a relative observation."""

from my_gbp_cpp import FactorGraph

graph = FactorGraph(nonlinear_factors=False, eta_damping=0.2)
first = graph.add_variable(1, prior_mean=[0.0], weak_std=1e3)
second = graph.add_variable(1, prior_mean=[0.0], weak_std=1e3)

graph.add_factor([first], lambda x: [x[0]], [1.0], [[0.04]],
                 jac_fn=lambda _: [[1.0]])
graph.add_factor([first, second], lambda x: [x[1] - x[0]], [2.0], [[0.04]],
                 jac_fn=lambda _: [[-1.0, 1.0]])

for _ in range(25):
    graph.synchronous_iteration(update_weight=0.8)

print(first.mean, second.mean)
print(second.cov)
