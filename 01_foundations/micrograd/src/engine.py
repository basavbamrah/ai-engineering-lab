"""
Micrograd Engine Module
Defines the Value class for scalar-level automatic differentiation.
"""


class Value:
    """
    Stores a single scalar value and its gradient for automatic differentiation.
    """

    def __init__(self, data, _children=(), _op=""):
        self.data = data
        self.grad = 0.0
        # Internal variables used for autograd graph construction
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"
