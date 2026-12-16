class VariableNode:
    """A graph-owned variable with mean and covariance snapshots."""

    def __init__(self, graph, variable_id):
        self._graph = graph
        self.variableID = variable_id

    @property
    def manifold(self):
        return self._graph._manifolds[self.variableID]

    def __getattr__(self, name):
        return getattr(self._graph._variable(self.variableID), name)
