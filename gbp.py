"""Python API for the C++ Gaussian belief propagation solver."""

from time import perf_counter
from weakref import ref

import numpy as np

from _my_gbp_cpp import FactorGraph as NativeFactorGraph, Geometry, Options

from .factor import Factor
from .manifold import Euclidean, Manifold, SE2
from .utils.save_history import save_history
from .variable_node import VariableNode


def _huber_threshold(loss, mahalanobis_threshold):
    if loss is None or loss == "none":
        return None
    if loss == "huber":
        return float(mahalanobis_threshold)
    raise ValueError("Factor loss must be None, 'none', or 'huber'")


def _factor_callbacks(variables, meas_fn, measurement, jac_fn, args):
    if not callable(jac_fn):
        raise ValueError("The C++ solver requires an analytic Jacobian (jac_fn)")
    if not callable(meas_fn):
        raise TypeError("meas_fn must be callable")
    flat_input = all(isinstance(variable.manifold, Euclidean) for variable in variables)
    observed = np.asarray(measurement, dtype=float).reshape(-1).copy()
    dofs = sum(variable.dofs for variable in variables)

    def callback_input(states):
        if flat_input:
            return np.concatenate([state.ravel() for state in states])
        return tuple(states)

    def residual(states):
        prediction = np.asarray(meas_fn(callback_input(states), *args), dtype=float).reshape(-1)
        if prediction.shape != observed.shape:
            raise ValueError("Measurement prediction must match the observed dimension")
        return prediction - observed

    def derivative(states):
        jac = np.asarray(jac_fn(callback_input(states), *args), dtype=float)
        return jac.reshape(observed.size, dofs) if jac.ndim < 2 else jac

    return residual, derivative


class FactorGraph(NativeFactorGraph):
    def __init__(self, nonlinear_factors=True, eta_damping=0.0, beta=None,
                 num_undamped_iters=None, min_linear_iters=None):
        options = Options()
        options.nonlinear_factors = nonlinear_factors
        options.eta_damping = eta_damping
        options.beta = 0.0 if beta is None else beta
        options.num_undamped_iters = 0 if num_undamped_iters is None else num_undamped_iters
        options.min_linear_iters = 0 if min_linear_iters is None else min_linear_iters
        super().__init__(options)
        self.history = []
        self._manifolds = {}
        self._callbacks = {}

    @property
    def var_nodes(self):
        return [VariableNode(self, variable_id) for variable_id in self._manifolds]

    @property
    def factors(self):
        return [Factor(self, factor_id) for factor_id in self._factor_ids()]

    @property
    def nonlinear_factors(self):
        return self._options.nonlinear_factors

    @nonlinear_factors.setter
    def nonlinear_factors(self, value):
        self._options.nonlinear_factors = value

    @property
    def eta_damping(self):
        return self._options.eta_damping

    @eta_damping.setter
    def eta_damping(self, value):
        value = float(value)
        if not (0.0 <= value < 1.0):
            raise ValueError("eta_damping must be in [0, 1)")
        self._options.eta_damping = value

    @property
    def beta(self):
        return self._options.beta

    @beta.setter
    def beta(self, value):
        self._options.beta = value

    @property
    def num_undamped_iters(self):
        return self._options.num_undamped_iters

    @num_undamped_iters.setter
    def num_undamped_iters(self, value):
        self._options.num_undamped_iters = value

    @property
    def min_linear_iters(self):
        return self._options.min_linear_iters

    @min_linear_iters.setter
    def min_linear_iters(self, value):
        self._options.min_linear_iters = value

    def add_variable(self, dofs, prior_mean=None, prior_cov=None, weak_std=1e3, *,
                     manifold=None, initial_cov=None):
        """Use initial_cov to seed new edges separately from the fixed prior."""
        manifold = Euclidean(dofs) if manifold is None else manifold
        if isinstance(manifold, Euclidean):
            native_model = (Geometry.Euclidean, dofs)
            mean = np.zeros((dofs, 1)) if prior_mean is None else np.asarray(prior_mean, float).reshape(dofs, 1)
        elif isinstance(manifold, (SE2, Manifold)):
            if prior_mean is None:
                raise ValueError("prior_mean is required when supplying a manifold state")
            native_model = (Geometry.SE2, dofs) if isinstance(manifold, SE2) else (manifold,)
            mean = np.asarray(prior_mean, dtype=float)
        else:
            raise TypeError("Use Euclidean, SE2, or a registered C++ Manifold")
        if manifold.tangent_dim != dofs:
            raise ValueError("dofs must match the manifold's tangent dimension")
        covariance = np.eye(dofs) * weak_std**2 if prior_cov is None else np.asarray(prior_cov, dtype=float)
        initial_cov = None if initial_cov is None else np.asarray(initial_cov, dtype=float)
        variable_id = self._add_variable(*native_model, mean, covariance, initial_cov)
        self._manifolds[variable_id] = manifold
        return VariableNode(self, variable_id)

    def prune_before(self, first_variable_id):
        """Remove older variables and their incident factors, keeping the other messages."""
        for factor_id in self._prune_before(first_variable_id):
            self._callbacks.pop(factor_id, None)
        self._manifolds = {
            variable_id: manifold for variable_id, manifold in self._manifolds.items()
            if variable_id >= first_variable_id
        }

    def add_factor(self, variables, meas_fn, measurement, noise_cov, jacobian="analytic",
                   jac_fn=None, loss=None, mahalanobis_threshold=2, args=()):
        """Register an analytic factor with an optional Huber loss on its whitened residual norm."""
        if jacobian != "analytic" or not callable(jac_fn):
            raise ValueError("The C++ solver requires an analytic Jacobian (jac_fn)")
        if not callable(meas_fn):
            raise TypeError("meas_fn must be callable")

        variables = list(variables)
        native_variables = [self._native_variable(variable) for variable in variables]
        residual, derivative = _factor_callbacks(variables, meas_fn, measurement, jac_fn, args)

        # Keep user callbacks visible to Python's garbage collector even when they capture the graph.
        residual_ref, derivative_ref = ref(residual), ref(derivative)
        factor_id = self._add_factor(native_variables, np.asarray(noise_cov, dtype=float),
                                     lambda states: residual_ref()(states),
                                     lambda states: derivative_ref()(states),
                                     _huber_threshold(loss, mahalanobis_threshold))
        self._callbacks[factor_id] = (residual, derivative)
        return Factor(self, factor_id)

    def _native_variable(self, variable):
        if not isinstance(variable, VariableNode) or variable._graph is not self:
            raise ValueError("Factor variables must belong to the graph")
        return self._variable(variable.variableID)

    def add_pose_prior(self, variable, measurement, noise_cov, *, loss=None, mahalanobis_threshold=2):
        """Add a native SE(2) prior with a covariance in the measured pose's frame."""
        factor_id = self._add_pose_prior(self._native_variable(variable), np.asarray(measurement, dtype=float),
                                         np.asarray(noise_cov, dtype=float), _huber_threshold(loss, mahalanobis_threshold))
        return Factor(self, factor_id)

    def add_odometry(self, first, second, measurement, noise_cov, *, loss=None, mahalanobis_threshold=2):
        """Add a native SE(2) relative-pose measurement from first to second."""
        factor_id = self._add_odometry(self._native_variable(first), self._native_variable(second),
                                       np.asarray(measurement, dtype=float), np.asarray(noise_cov, dtype=float),
                                       _huber_threshold(loss, mahalanobis_threshold))
        return Factor(self, factor_id)

    def add_se3_prior(self, variable, measurement, noise_cov, *, loss=None, mahalanobis_threshold=2):
        """Add an SE(3) prior with covariance ordered as translation then rotation."""
        factor_id = self._add_se3_prior(
            self._native_variable(variable), np.asarray(measurement, dtype=float),
            np.asarray(noise_cov, dtype=float), _huber_threshold(loss, mahalanobis_threshold),
        )
        return Factor(self, factor_id)

    def add_se3_between(self, first, second, measurement, noise_cov, *, loss=None, mahalanobis_threshold=2):
        """Measure first^-1 @ second with covariance ordered as translation then rotation."""
        factor_id = self._add_se3_between(
            self._native_variable(first), self._native_variable(second), np.asarray(measurement, dtype=float),
            np.asarray(noise_cov, dtype=float), _huber_threshold(loss, mahalanobis_threshold),
        )
        return Factor(self, factor_id)

    def add_landmark_observation(self, observer, landmark_xy, measurement, noise_cov, *,
                                 loss=None, mahalanobis_threshold=2):
        """Add a native range-bearing observation of a fixed landmark, in metres and radians."""
        factor_id = self._add_landmark_observation(
            self._native_variable(observer), np.asarray(landmark_xy, dtype=float),
            np.asarray(measurement, dtype=float), np.asarray(noise_cov, dtype=float),
            _huber_threshold(loss, mahalanobis_threshold),
        )
        return Factor(self, factor_id)

    def add_robot_observation(self, observer, target, measurement, noise_cov, *,
                              loss=None, mahalanobis_threshold=2):
        """Add a native SE(2) range-bearing observation of another robot."""
        factor_id = self._add_robot_observation(
            self._native_variable(observer), self._native_variable(target),
            np.asarray(measurement, dtype=float), np.asarray(noise_cov, dtype=float),
            _huber_threshold(loss, mahalanobis_threshold),
        )
        return Factor(self, factor_id)

    def get_states(self):
        return tuple(super().get_states())

    def get_means(self):
        states = self.get_states()
        if any(not isinstance(manifold, Euclidean) for manifold in self._manifolds.values()):
            return states
        return np.concatenate([state.ravel() for state in states]) if states else np.empty(0)

    def converged_mean_change(self, prev_means, tol):
        if not isinstance(prev_means, tuple):
            return np.linalg.norm(self.get_means() - prev_means) < tol
        change = self._mean_change(prev_means)
        return change < tol, change

    def synchronous_iteration(self, local_relin=True, robustify=False, *, update_weight=1.0):
        """Run one sweep using the loss configured on each factor."""
        # The legacy robustify argument is retained for callers. Each factor selects its own loss.
        super().synchronous_iteration(local_relin, update_weight)

    def solve(self, max_iters=200, tol=1e-6, local_relin=True, robustify=False,
              monitoring=False, history=False, history_path=None, *, update_weight=1.0):
        """Run until the belief step is smaller than tol, preserving the CSV history format."""
        if not (0.0 < update_weight <= 1.0):
            raise ValueError("update_weight must be in (0, 1]")
        if monitoring:
            print("Solving factor graph with", self.n_var_nodes, "variables and", self.n_factor_nodes, "factors")

        self.history = []
        if history:
            variable_ids = [node.variableID for node in self.var_nodes]
            history_csv = save_history(None, variable_ids, history_path, append=False)
        self.update_all_beliefs()
        elapsed_time = 0.0
        for iteration in range(1, max_iters + 1):
            start = perf_counter()
            previous = self.get_states()
            self.synchronous_iteration(local_relin=local_relin, update_weight=update_weight)
            if history:
                frame = {
                    "iter": iteration,
                    "means": list(self.get_states()),
                    "covs": [node.cov for node in self.var_nodes],
                }
                self.history.append(frame)
                save_history(frame, variable_ids, history_csv)
            converged, change = self.converged_mean_change(previous, tol)
            if monitoring:
                energy = self.energy()
                elapsed_time += perf_counter() - start
                print(f"Iteration {iteration} / {max_iters} . Elapsed time: {elapsed_time:.3f} seconds."
                      f" Step norm: {change:.6f} Energy: {energy:.6f}", flush=True)
            if converged:
                return True, iteration, self.history
        return False, max_iters, self.history
