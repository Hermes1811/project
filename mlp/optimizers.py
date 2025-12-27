import numpy as np

class Optimizer: 
    def update(self, layer): raise NotImplementedError

class SGD(Optimizer):
    def __init__(self, lr=0.01, momentum=0.0):
        self.lr, self.momentum = lr, momentum
        self.v_w, self.v_b = {}, {}
    def update(self, layer):
        if not hasattr(layer, 'weights'): return
        lid = id(layer)
        self.v_w.setdefault(lid, 0); self.v_b.setdefault(lid, 0)
        self.v_w[lid] = self.momentum*self.v_w[lid] - self.lr*layer.grad_weights
        self.v_b[lid] = self.momentum*self.v_b[lid] - self.lr*layer.grad_biases
        layer.weights += self.v_w[lid]; layer.biases += self.v_b[lid]

class Adam(Optimizer):
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = learning_rate, beta1, beta2, eps
        self.t=0; self.m_w={}; self.m_b={}; self.v_w={}; self.v_b={}
    def update(self, layer):
        if not hasattr(layer, 'weights'): return
        lid = id(layer); self.t += 1
        self.m_w.setdefault(lid, 0); self.m_b.setdefault(lid, 0)
        self.v_w.setdefault(lid, 0); self.v_b.setdefault(lid, 0)
        self.m_w[lid] = self.b1*self.m_w[lid] + (1-self.b1)*layer.grad_weights
        self.m_b[lid] = self.b1*self.m_b[lid] + (1-self.b1)*layer.grad_biases
        self.v_w[lid] = self.b2*self.v_w[lid] + (1-self.b2)*(layer.grad_weights**2)
        self.v_b[lid] = self.b2*self.v_b[lid] + (1-self.b2)*(layer.grad_biases**2)
        mwh = self.m_w[lid]/(1-self.b1**self.t); mbh = self.m_b[lid]/(1-self.b1**self.t)
        vwh = self.v_w[lid]/(1-self.b2**self.t); vbh = self.v_b[lid]/(1-self.b2**self.t)
        layer.weights -= self.lr * mwh/(vwh**0.5 + self.eps)
        layer.biases  -= self.lr * mbh/(vbh**0.5 + self.eps)
