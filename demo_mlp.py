from mlp.model import MLP
from mlp.layers import Dense
from mlp.activations import ReLU, Linear
from mlp.losses import MSE
from mlp.optimizers import Adam
from mlp.datasets import BostonHousingLoader

if __name__ == "__main__":
    Xtr, ytr, Xte, yte = BostonHousingLoader().load_data()
    m = MLP()
    m.add_layer(Dense(13,64,'he')); m.add_layer(ReLU())
    m.add_layer(Dense(64,32,'he')); m.add_layer(ReLU())
    m.add_layer(Dense(32,1,'he'));  m.add_layer(Linear())
    m.set_loss(MSE()); m.set_optimizer(Adam(learning_rate=0.001))
    m.train(Xtr,ytr,epochs=100,batch_size=32,validation_data=(Xte,yte))
    loss, metrics = m.evaluate(Xte,yte)
    print(f"Test MSE={loss:.4f}  MAE={metrics['mae']:.3f}  R2={metrics['r2']:.4f}")
    m.plot_history(); m.plot_predictions(Xte,yte)
