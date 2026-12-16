import unittest

import numpy as np
from scipy.linalg import expm

from my_gbp_cpp import FactorGraph
from my_gbp_cpp.manifold import SE3


class SE3Test(unittest.TestCase):
    def test_retract_local_and_jacobian_use_right_increments(self):
        model = SE3()
        reference = model.retract(np.eye(4), np.array([0.1, -0.4, 0.5, -0.2, 0.3, 0.2]))
        axis = np.array([1.0, 2.0, -2.0]) / 3.0
        for angle in (0.0, 1e-8, 0.09, 0.11, 1.1, np.pi - 1e-3):
            with self.subTest(angle=angle):
                omega = angle * axis
                increment = np.r_[[1.0, 0.2, -0.4], omega]
                wx, wy, wz = omega
                algebra = np.zeros((4, 4))
                algebra[:3, :3] = [[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]]
                algebra[:3, 3] = increment[:3]
                state = model.retract(reference, increment)
                np.testing.assert_allclose(state, reference @ expm(algebra), atol=1e-12)
                np.testing.assert_allclose(model.local(reference, state), increment, atol=1e-12)

                epsilon = 1e-6
                numerical = np.column_stack([
                    (model.local(reference, model.retract(state, step))
                     - model.local(reference, model.retract(state, -step))) / (2 * epsilon)
                    for step in epsilon * np.eye(6)
                ])
                np.testing.assert_allclose(model.local_jacobian(reference, state), numerical, atol=1e-8)

    def test_variable_and_factor_run_through_python_graph(self):
        model = SE3()
        graph = FactorGraph()
        with self.assertRaises(ValueError):
            graph.add_variable(6, prior_mean=np.zeros((4, 4)), manifold=model)
        with self.assertRaises(ValueError):
            graph.add_variable(3, prior_mean=np.eye(4), manifold=model)
        pose = graph.add_variable(6, prior_mean=np.eye(4), manifold=model)
        target = model.retract(np.eye(4), np.array([0.8, -0.2, 0.6, 0.1, -0.3, 0.2]))
        graph.add_factor([pose], lambda states: model.local(target, states[0]), np.zeros(6), np.eye(6) * 0.01,
                         jac_fn=lambda states: model.local_jacobian(target, states[0]))

        graph.solve(max_iters=15)

        np.testing.assert_allclose(pose.mean, target, atol=1e-7)
        np.testing.assert_allclose(pose.cov, 0.01 * np.eye(6), atol=1e-7)

    def test_native_factors_linearize_with_right_increments(self):
        model = SE3()
        graph = FactorGraph()
        first = model.retract(np.eye(4), np.array([0.8, 0.2, -0.5, 0.1, -0.3, 0.5]))
        second = model.retract(np.eye(4), np.array([0.1, -0.7, 0.3, -0.2, 0.2, 0.4]))
        measurement = model.retract(np.eye(4), np.array([0.4, -0.3, 0.2, 0.3, 0.1, -0.2]))
        nodes = [graph.add_variable(6, pose, manifold=model) for pose in (first, second)]
        covariance = np.diag([0.2, 0.3, 0.1, 0.05, 0.04, 0.08])
        prior = graph.add_se3_prior(nodes[0], measurement, covariance)
        between = graph.add_se3_between(*nodes, measurement, covariance)

        def prior_residual(states):
            return model.local(measurement, states[0])

        def between_residual(states):
            return model.local(states[0] @ measurement, states[1])

        epsilon = 1e-6
        for factor, states, residual in (
            (prior, (first,), prior_residual), (between, (first, second), between_residual),
        ):
            columns = []
            for index, state in enumerate(states):
                for step in epsilon * np.eye(6):
                    plus, minus = list(states), list(states)
                    plus[index] = model.retract(state, step)
                    minus[index] = model.retract(state, -step)
                    columns.append((residual(plus) - residual(minus)) / (2 * epsilon))
            jacobian = np.column_stack(columns)
            value = residual(states)
            np.testing.assert_allclose(factor.compute_residual().ravel(), value, atol=1e-12)
            np.testing.assert_allclose(
                factor.factor.lam, jacobian.T @ np.linalg.solve(covariance, jacobian), atol=1e-7,
            )
            np.testing.assert_allclose(
                factor.factor.eta.ravel(), -jacobian.T @ np.linalg.solve(covariance, value), atol=1e-7,
            )
