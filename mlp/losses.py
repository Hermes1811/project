import numpy as np

class Loss:
    def forward(self, y_pred, y_true): raise NotImplementedError
    def backward(self, y_pred, y_true): raise NotImplementedError

class MSE(Loss):
    def forward(self, y_pred, y_true):
        y_pred = y_pred.reshape(-1,1); y_true = y_true.reshape(-1,1)
        return ((y_pred - y_true)**2).mean()
    def backward(self, y_pred, y_true):
        y_pred = y_pred.reshape(-1,1); y_true = y_true.reshape(-1,1)
        return 2*(y_pred - y_true)/y_pred.shape[0]
