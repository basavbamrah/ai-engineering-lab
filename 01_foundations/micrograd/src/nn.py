"""
Micrograd Neural Network Module
Defines Neuron, Layer, and MLP primitives built on top of the Value autograd engine.
"""


class Module:
    """
    Base class for neural network modules.
    """

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        return []
