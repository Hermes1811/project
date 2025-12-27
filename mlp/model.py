import numpy as np, os, matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score

class MLP:
    def __init__(self): 
        self.layers=[]; self.loss=None; self.optimizer=None
        self.history={'train_loss':[], 'val_loss':[]}

    def add_layer(self, layer): self.layers.append(layer)
    def set_loss(self, loss): self.loss=loss
    def set_optimizer(self, opt): self.optimizer=opt

    def forward(self, x, training=True):
        out=x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, y_pred, y_true):
        grad = self.loss.backward(y_pred, y_true)
        for layer in reversed(self.layers): grad = layer.backward(grad)

    def update(self):
        for layer in self.layers: 
            if self.optimizer: self.optimizer.update(layer)

    def train(self, X_train, y_train, epochs=100, batch_size=32, validation_data=None):
        n = X_train.shape[0]; y_train = y_train.reshape(-1,1)
        for ep in range(1, epochs+1):
            idx = np.random.permutation(n)
            Xs, ys = X_train[idx], y_train[idx]
            L=0.0; nb = n//batch_size if n>=batch_size else 1
            for i in range(nb):
                xb = Xs[i*batch_size:(i+1)*batch_size]
                yb = ys[i*batch_size:(i+1)*batch_size]
                yp = self.forward(xb)
                L += self.loss.forward(yp, yb)
                self.backward(yp, yb); self.update()
            self.history['train_loss'].append(L/nb)
            if validation_data:
                Xv, yv = validation_data
                yv = yv.reshape(-1,1)
                yvp = self.forward(Xv)
                self.history['val_loss'].append(self.loss.forward(yvp, yv))
            if ep%10==0:
                if validation_data:
                    print(f"Epoch {ep:3d}  Train {self.history['train_loss'][-1]:.4f}  Val {self.history['val_loss'][-1]:.4f}")
                else:
                    print(f"Epoch {ep:3d}  Train {self.history['train_loss'][-1]:.4f}")
        return self.history

    def evaluate(self, X, y):
        y = y.reshape(-1,1)
        yp = self.forward(X).reshape(-1,1)
        loss = self.loss.forward(yp, y)
        return loss, {'mae': mean_absolute_error(y, yp), 'r2': r2_score(y, yp)}

    def predict(self, X): return self.forward(X).reshape(-1)

    def plot_history(self, path='results/training_curve.png'):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        import matplotlib.pyplot as plt
        plt.figure(); plt.plot(self.history['train_loss'], label='Train')
        if self.history['val_loss']: plt.plot(self.history['val_loss'], '--', label='Val')
        plt.legend(); plt.xlabel('Epoch'); plt.ylabel('MSE'); plt.title('MLP Training'); plt.grid(True); plt.savefig(path, dpi=300)

    def plot_predictions(self, X, y, path='results/predictions.png'):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        yp = self.predict(X)
        plt.figure(); plt.scatter(y, yp, alpha=0.6)
        mn, mx = min(y.min(), yp.min()), max(y.max(), yp.max())
        plt.plot([mn,mx],[mn,mx],'r--'); plt.xlabel('True'); plt.ylabel('Pred'); plt.title('True vs Pred'); plt.grid(True); plt.savefig(path, dpi=300)
