import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class BostonHousingLoader:
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size, self.random_state = test_size, random_state
        self.scaler = StandardScaler()

    def load_data(self):
        try:
            from sklearn.datasets import fetch_openml
            data = fetch_openml(name="boston", version=1, as_frame=True, parser="pandas")
            X = data.data.values; y = data.target.values.astype(np.float32)
        except Exception:
            url = "https://archive.ics.uci.edu/ml/machine-learning-databases/housing/housing.data"
            cols = ['CRIM','ZN','INDUS','CHAS','NOX','RM','AGE','DIS','RAD','TAX','PTRATIO','B','LSTAT','MEDV']
            df = pd.read_csv(url, sep=r'\s+', names=cols)
            X = df.drop('MEDV', axis=1).values; y = df['MEDV'].values.astype(np.float32)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=self.test_size, random_state=self.random_state, shuffle=True)
        Xtr = self.scaler.fit_transform(Xtr); Xte = self.scaler.transform(Xte)
        return Xtr, ytr, Xte, yte
