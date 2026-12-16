"""Estimate two poses with native SE(3) prior and between factors."""

import numpy as np

from my_gbp_cpp import FactorGraph
from my_gbp_cpp.manifold import SE3

graph = FactorGraph(eta_damping=0.2)
model = SE3()
first = graph.add_variable(6, prior_mean=np.eye(4), manifold=model)
second = graph.add_variable(6, prior_mean=np.eye(4), manifold=model)
relative_pose = np.eye(4)
relative_pose[0, 3] = 2.0
covariance = 0.01 * np.eye(6)

graph.add_se3_prior(first, np.eye(4), covariance)
graph.add_se3_between(first, second, relative_pose, covariance)
for _ in range(25):
    graph.synchronous_iteration(update_weight=0.8)

print(second.mean)
