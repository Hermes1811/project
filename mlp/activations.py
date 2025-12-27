import numpy as np
from .layers import Layer

class Activation(Layer):
    def __init__(self): self.input=None

class ReLU(Activation):
    def forward(self, x): self.input=x; return np.maximum(0, x)
    def backward(self, g): return g * (self.input > 0)

class Tanh(Activation):
    def forward(self, x): self.input=x; return np.tanh(x)
    def backward(self, g): return g * (1 - np.tanh(self.input)**2)

class Sigmoid(Activation):
    def forward(self, x):
        self.input=x
        return 1/(1+np.exp(-np.clip(x, -500, 500)))
    def backward(self, g):
        s = self.forward(self.input)
        return g * s * (1 - s)

class Linear(Activation):
    def forward(self, x): self.input=x; return x
    def backward(self, g): return g
