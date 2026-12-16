from .variable_node import VariableNode


class Factor:
    """A graph-owned factor and its current Gaussian messages."""

    def __init__(self, graph, factor_id):
        self._graph = graph
        self.factorID = factor_id

    @property
    def adj_var_nodes(self):
        return [VariableNode(self._graph, index) for index in self.adj_vIDs]

    @property
    def adj_beliefs(self):
        return [variable.belief for variable in self.adj_var_nodes]

    def compute_residual(self):
        return self._graph._factor(self.factorID).compute_residual()

    def __getattr__(self, name):
        return getattr(self._graph._factor(self.factorID), name)
