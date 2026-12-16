import unittest

import numpy as np

from my_gbp_cpp import FactorGraph, MultiRobotGraph_my_gbp
from my_gbp_cpp.manifold import SE2, SE3


class SolverRegressionTest(unittest.TestCase):
    def test_eta_damping_range_validation(self):
        for bad_value in (-0.1, 1.0, 1.5, float("nan"), float("inf")):
            with self.subTest(ctor_value=bad_value):
                with self.assertRaises(ValueError):
                    FactorGraph(eta_damping=bad_value)

        graph = FactorGraph()
        for bad_value in (-0.01, 1.0, 2.0, float("nan")):
            with self.subTest(setter_value=bad_value):
                with self.assertRaises(ValueError):
                    graph.eta_damping = bad_value

    def test_eta_damping_applies_without_relinearization_and_updates_dynamically(self):
        graph = FactorGraph(nonlinear_factors=True, eta_damping=0.5, beta=100.0, num_undamped_iters=0)
        x = graph.add_variable(1, prior_mean=[0.0], weak_std=1e3)
        factor = graph.add_factor([x], lambda values: [values[0]], [2.0], [[1.0]],
                                  jac_fn=lambda _: [[1.0]])

        graph.synchronous_iteration()
        self.assertAlmostEqual(factor.eta_damping, 0.5, places=12)
        self.assertAlmostEqual(factor.messages[0].lam.item(), 0.5, places=12)
        self.assertAlmostEqual(factor.messages[0].eta.item(), 1.0, places=12)

        graph.eta_damping = 0.25
        graph.synchronous_iteration()
        self.assertAlmostEqual(factor.eta_damping, 0.25, places=12)
        self.assertAlmostEqual(factor.messages[0].lam.item(), 0.75 * 1.0 + 0.25 * 0.5, places=12)

    def test_num_undamped_iters_re_enables_damping(self):
        graph = FactorGraph(
            nonlinear_factors=True, eta_damping=0.4, beta=0.0,
            min_linear_iters=5, num_undamped_iters=2,
        )
        x = graph.add_variable(1, prior_mean=[0.0], weak_std=1e3)
        factor = graph.add_factor([x], lambda values: [values[0]], [2.0], [[1.0]],
                                  jac_fn=lambda _: [[1.0]])

        for _ in range(4):
            graph.synchronous_iteration()

        graph.synchronous_iteration()
        self.assertEqual(factor.iters_since_relin, 0)
        self.assertEqual(factor.eta_damping, 0.0)

        graph.synchronous_iteration()
        self.assertEqual(factor.iters_since_relin, 1)
        self.assertEqual(factor.eta_damping, 0.0)

        graph.synchronous_iteration()
        self.assertEqual(factor.iters_since_relin, 2)
        self.assertAlmostEqual(factor.eta_damping, 0.4, places=12)

        graph.synchronous_iteration()
        self.assertEqual(factor.iters_since_relin, 3)
        self.assertAlmostEqual(factor.eta_damping, 0.4, places=12)

    def test_solve_accepts_update_weight_and_validates_range(self):
        graph = FactorGraph(nonlinear_factors=False, eta_damping=0.2)
        first = graph.add_variable(1, prior_mean=[0.0], weak_std=1e3)
        second = graph.add_variable(1, prior_mean=[0.0], weak_std=1e3)
        graph.add_factor([first], lambda x: [x[0]], [1.0], [[0.04]], jac_fn=lambda _: [[1.0]])
        graph.add_factor([first, second], lambda x: [x[1] - x[0]], [2.0], [[0.04]],
                         jac_fn=lambda _: [[-1.0, 1.0]])

        for bad_weight in (0.0, -0.5, 1.1, float("nan")):
            with self.subTest(bad_weight=bad_weight):
                with self.assertRaises(ValueError):
                    graph.solve(max_iters=5, update_weight=bad_weight)

        converged, _, _ = graph.solve(max_iters=80, tol=1e-7, update_weight=0.7)
        self.assertTrue(converged)
        np.testing.assert_allclose([first.mean.item(), second.mean.item()], [1.0, 3.0], atol=1e-4)

    def test_linear_loop_matches_least_squares(self):
        design = np.array([[1, 0, 0], [-1, 1, 0], [0, -1, 1], [1, 0, -1]], dtype=float)
        reference = np.linalg.lstsq(design, [2.0, 2.0, 2.0, -3.0], rcond=None)[0]

        graph = FactorGraph(nonlinear_factors=False, eta_damping=0.5)
        a, b, c = [graph.add_variable(1, prior_mean=[0.0], weak_std=1e3) for _ in range(3)]
        graph.add_factor([a], lambda x: [x[0]], [2.0], [[1.0]], jac_fn=lambda _: [[1.0]])
        graph.add_factor([a, b], lambda x: [x[1] - x[0]], [2.0], [[1.0]], jac_fn=lambda _: [[-1.0, 1.0]])
        graph.add_factor([b, c], lambda x: [x[1] - x[0]], [2.0], [[1.0]], jac_fn=lambda _: [[-1.0, 1.0]])
        graph.add_factor([c, a], lambda x: [x[1] - x[0]], [-3.0], [[1.0]], jac_fn=lambda _: [[-1.0, 1.0]])

        converged, _, _ = graph.solve(max_iters=150, tol=1e-8)
        self.assertTrue(converged)
        np.testing.assert_allclose([a.mean.item(), b.mean.item(), c.mean.item()], reference, atol=1e-4)

    def test_huber_loss_suppresses_outlier(self):
        def run(loss):
            graph = FactorGraph(nonlinear_factors=True)
            node = graph.add_variable(1, prior_mean=[0.0], weak_std=1e3)
            for value in (1.0, 1.1, 0.9, 10.0):
                graph.add_factor([node], lambda x: [x[0]], [value], [[0.04]],
                                 jac_fn=lambda _: [[1.0]], loss=loss, mahalanobis_threshold=2.0)
            for _ in range(30):
                graph.synchronous_iteration()
            return node.mean.item()

        quadratic = run(None)
        robust = run("huber")
        self.assertAlmostEqual(quadratic, 3.25, places=3)
        self.assertLess(abs(robust - 1.0), 0.2)

    def test_se2_builtin_factors_linearize_and_converge(self):
        model = SE2()
        first = model.retract(np.eye(3), np.array([0.5, -0.3, 0.4]))
        second = model.retract(np.eye(3), np.array([1.7, 0.6, -0.2]))
        measurement = model.retract(np.eye(3), np.array([1.0, 0.2, -0.5]))
        landmark = np.array([3.2, -1.1])
        rb_meas = np.array([2.5, 0.3])

        graph = FactorGraph(eta_damping=0.2)
        nodes = [graph.add_variable(3, pose, manifold=model) for pose in (first, second)]
        pose_cov = np.diag([0.2, 0.3, 0.1])
        rb_cov = np.diag([0.05, 0.02])

        prior = graph.add_pose_prior(nodes[0], measurement, pose_cov)
        odom = graph.add_odometry(nodes[0], nodes[1], measurement, pose_cov)
        lm = graph.add_landmark_observation(nodes[0], landmark, rb_meas, rb_cov)
        rob = graph.add_robot_observation(nodes[0], nodes[1], rb_meas, rb_cov)

        def pose_error(err):
            return np.array([err[0, 2], err[1, 2], np.arctan2(err[1, 0], err[0, 0])])

        def rb_error(observer, point):
            local = observer[:2, :2].T @ (point - observer[:2, 2])
            angle = np.arctan2(local[1], local[0]) - rb_meas[1]
            return np.array([np.linalg.norm(local) - rb_meas[0], np.arctan2(np.sin(angle), np.cos(angle))])

        cases = (
            (prior, (first,), pose_cov, lambda s: pose_error(model.inverse(measurement) @ s[0])),
            (odom, (first, second), pose_cov,
             lambda s: pose_error(model.inverse(measurement) @ model.inverse(s[0]) @ s[1])),
            (lm, (first,), rb_cov, lambda s: rb_error(s[0], landmark)),
            (rob, (first, second), rb_cov, lambda s: rb_error(s[0], s[1][:2, 2])),
        )

        epsilon = 1e-6
        for factor, states, covariance, residual in cases:
            columns = []
            for idx, state in enumerate(states):
                for step in epsilon * np.eye(3):
                    plus, minus = list(states), list(states)
                    plus[idx] = model.retract(state, step)
                    minus[idx] = model.retract(state, -step)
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

        # Solve a clean SE(2) pose chain and check convergence + covariance symmetry.
        target = model.retract(np.eye(3), np.array([1.2, 0.3, 0.25]))
        solve_graph = FactorGraph(eta_damping=0.2)
        p0 = solve_graph.add_variable(3, np.eye(3), manifold=model)
        p1 = solve_graph.add_variable(3, np.eye(3), manifold=model)
        solve_graph.add_pose_prior(p0, np.eye(3), 0.01 * np.eye(3))
        between = solve_graph.add_odometry(p0, p1, target, 0.04 * np.eye(3))
        for _ in range(30):
            solve_graph.synchronous_iteration(update_weight=0.8)
        np.testing.assert_allclose(p1.mean, target, atol=1e-5)
        np.testing.assert_allclose(p1.cov, p1.cov.T, atol=0.0)
        np.testing.assert_allclose(between.messages[1].lam, between.messages[1].lam.T, atol=0.0)

    def test_multirobot_exchange_option_sync_and_prune(self):
        model = SE3()

        def x_pose(x):
            pose = np.eye(4)
            pose[0, 3] = x
            return pose

        robots = MultiRobotGraph_my_gbp(2, eta_damping=0.0)
        g0, g1 = robots.graphs
        a0 = g0.add_variable(6, prior_mean=x_pose(0.0), manifold=model)
        a1 = g0.add_variable(6, prior_mean=x_pose(1.0), manifold=model)
        b0 = g1.add_variable(6, prior_mean=x_pose(5.0), manifold=model)
        b1 = g1.add_variable(6, prior_mean=x_pose(6.0), manifold=model)
        g0.add_se3_prior(a0, x_pose(0.0), 0.01 * np.eye(6))
        g0.add_se3_between(a0, a1, x_pose(1.0), 0.04 * np.eye(6))
        g1.add_se3_between(b0, b1, x_pose(1.0), 0.04 * np.eye(6))
        edge_id = robots.add_se3_between(a1, b1, x_pose(2.0), 0.04 * np.eye(6))

        # Cannot prune a variable attached to a cross-robot factor.
        with self.assertRaises(ValueError):
            g0.prune_before(a1.variableID + 1)

        # Updating robot 0 damping syncs into cross_graph_ on iterate_external().
        g0.eta_damping = 0.3
        g1.eta_damping = 0.3
        robots.iterate_internal(0)
        for _ in range(15):
            robots.iterate_internal_parallel(sweeps=2)
            robots.iterate_external()

        np.testing.assert_allclose([a1.mean[0, 3], b1.mean[0, 3]], [1.0, 3.0], atol=1e-4)
        np.testing.assert_allclose(b1.cov, b1.cov.T, atol=0.0)

        robots.remove_cross_factor(edge_id)
        g0.prune_before(a1.variableID)
        self.assertEqual([node.variableID for node in g0.var_nodes], [a1.variableID])


if __name__ == "__main__":
    unittest.main()
