import numpy as np

class Layer:
    def forward(self, x): raise NotImplementedError
    def backward(self, grad_output): raise NotImplementedError
    def update_params(self, lr): pass

class Dense(Layer):
    def __init__(self, input_dim, output_dim, weight_initializer='he'):
        self.input_dim, self.output_dim = input_dim, output_dim
        if weight_initializer == 'he':
            self.weights = np.random.randn(input_dim, output_dim) * np.sqrt(2 / input_dim)
        elif weight_initializer == 'xavier':
            self.weights = np.random.randn(input_dim, output_dim) * np.sqrt(1 / (input_dim + output_dim))
        else:
            raise ValueError("init must be he/xavier")
        self.biases = np.zeros((1, output_dim))
        self.input = None
        self.grad_weights, self.grad_biases = None, None

    def forward(self, x):
        self.input = x
        return x @ self.weights + self.biases

    def backward(self, grad_output):
        self.grad_weights = self.input.T @ grad_output / self.input.shape[0]
        self.grad_biases = grad_output.mean(axis=0, keepdims=True)
        return grad_output @ self.weights.T

    def update_params(self, lr):
        self.weights -= lr * self.grad_weights
        self.biases  -= lr * self.grad_biases
