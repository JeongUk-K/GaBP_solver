"""Robot-local GBP graphs with separately scheduled shared-memory exchanges."""

from operator import index
from weakref import ref

import numpy as np

from .gbp import FactorGraph, _factor_callbacks, _huber_threshold
from .variable_node import VariableNode


class MultiRobotGraph_my_gbp:
    def __init__(self, robot_count, **graph_options):
        from _my_gbp_cpp import MultiRobotGraph_my_gbp as NativeMultiRobotGraph

        robot_count = index(robot_count)
        if robot_count < 1:
            raise ValueError("robot_count must be positive")
        self._graphs = tuple(FactorGraph(**graph_options) for _ in range(robot_count))
        self._robot_ids = {graph: i for i, graph in enumerate(self._graphs)}
        self._native = NativeMultiRobotGraph(self._graphs)
        self._callbacks = {}

    @property
    def graphs(self):
        """Local graphs, ordered by zero-based robot ID."""
        return self._graphs

    def _endpoints(self, variables):
        if any(not isinstance(variable, VariableNode) or variable._graph not in self._robot_ids
               for variable in variables):
            raise ValueError("Cross-factor variables must belong to this multi-robot graph")
        return [(self._robot_ids[variable._graph], variable.variableID) for variable in variables]

    def add_cross_factor(self, variables, meas_fn, measurement, noise_cov, *,
                         jac_fn, args=(), loss=None, mahalanobis_threshold=2):
        """Register a callback factor spanning multiple robots and return its ID."""
        variables = tuple(variables)
        endpoints = self._endpoints(variables)
        residual, derivative = _factor_callbacks(variables, meas_fn, measurement, jac_fn, args)
        residual_ref, derivative_ref = ref(residual), ref(derivative)
        factor_id = self._native.add_cross_factor(endpoints, np.asarray(noise_cov, dtype=float),
                                                  lambda states: residual_ref()(states),
                                                  lambda states: derivative_ref()(states),
                                                  _huber_threshold(loss, mahalanobis_threshold))
        self._callbacks[factor_id] = (residual, derivative)
        return factor_id

    def add_robot_observation(self, observer, target, measurement, noise_cov, *,
                              loss=None, mahalanobis_threshold=2):
        """Register a native SE(2) observation across robots and return its factor ID."""
        observer_endpoint, target_endpoint = self._endpoints((observer, target))
        return self._native.add_robot_observation(
            observer_endpoint, target_endpoint, np.asarray(measurement, dtype=float), np.asarray(noise_cov, dtype=float),
            _huber_threshold(loss, mahalanobis_threshold),
        )

    def add_se3_between(self, first, second, measurement, noise_cov, *, loss=None, mahalanobis_threshold=2):
        """Measure first^-1 @ second across robots, with translation-first covariance."""
        first_endpoint, second_endpoint = self._endpoints((first, second))
        return self._native.add_se3_between(
            first_endpoint, second_endpoint, np.asarray(measurement, dtype=float),
            np.asarray(noise_cov, dtype=float), _huber_threshold(loss, mahalanobis_threshold),
        )

    def remove_cross_factor(self, factor_id):
        self._native.remove_cross_factor(factor_id)
        self._callbacks.pop(factor_id, None)

    def iterate_internal(self, robot_id=None, *, local_relin=True, update_weight=1.0):
        """Run one local sweep per selected robot, using the last exchanged messages."""
        graphs = self._graphs if robot_id is None else (self._graphs[robot_id],)
        for graph in graphs:
            graph.synchronous_iteration(local_relin, update_weight=update_weight)

    def iterate_internal_parallel(self, sweeps=1, *, local_relin=True, update_weight=1.0):
        """Run independent robot graphs concurrently while their cross messages stay fixed."""
        sweeps = index(sweeps)
        if sweeps < 0:
            raise ValueError("sweeps must be nonnegative")
        self._native.iterate_internal_parallel(sweeps, local_relin, update_weight)

    def iterate_external(self, *, local_relin=True, update_weight=1.0):
        """Exchange all cross-robot messages, then apply them to local beliefs."""
        self._native.iterate_external(local_relin, update_weight)
