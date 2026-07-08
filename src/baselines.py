import numpy as np
from sklearn.linear_model import Ridge

class NaivePersistence:
    """
    Predicts next week's price to be equal to this week's price (lag 1).
    """
    def __init__(self):
        self.rmse_train = 0.0

    def fit(self, X_train, y_train):
        # Naive doesn't train, but we calculate its train RMSE for homoscedastic uncertainty baseline
        # In our dataset, y_train is current_price, and price_lag_1 is in X_train at index 0.
        # X_train is a pandas DataFrame or numpy array. We assume pandas for ease.
        price_lag_1 = X_train["price_lag_1"].values
        residuals = y_train.values - price_lag_1
        self.rmse_train = np.sqrt(np.mean(residuals ** 2))

    def predict(self, X):
        # Simply returns the prior week's price
        return X["price_lag_1"].values

    def predict_distribution(self, X):
        # Returns mean (prior price) and a constant standard deviation (RMSE on train)
        means = self.predict(X)
        stds = np.full_like(means, self.rmse_train)
        return means, stds

class RidgeBaseline:
    """
    Linear Ridge Regression baseline. Fits on engineered features.
    """
    def __init__(self, alpha=1.0):
        self.model = Ridge(alpha=alpha)
        self.rmse_train = 0.0

    def fit(self, X_train, y_train, feature_cols):
        X = X_train[feature_cols].values
        y = y_train.values
        self.model.fit(X, y)
        preds = self.model.predict(X)
        residuals = y - preds
        self.rmse_train = np.sqrt(np.mean(residuals ** 2))

    def predict(self, X, feature_cols):
        return self.model.predict(X[feature_cols].values)

    def predict_distribution(self, X, feature_cols):
        # Returns predicted mean and a constant standard deviation (RMSE on train)
        means = self.predict(X, feature_cols)
        stds = np.full_like(means, self.rmse_train)
        return means, stds
