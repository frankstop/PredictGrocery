import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

def custom_nll_loss(y_true, y_pred):
    """
    Custom Gaussian Negative Log-Likelihood loss.
    y_pred contains [mean, log_variance] as columns.
    """
    mu = y_pred[:, 0:1]
    log_var = y_pred[:, 1:2]
    
    # Clip log_var for stability
    log_var = tf.clip_by_value(log_var, -15.0, 15.0)
    var = tf.exp(log_var)
    
    # Standard Gaussian NLL formula (excluding constant terms)
    nll = 0.5 * log_var + 0.5 * tf.square(y_true - mu) / var
    return tf.reduce_mean(nll)

class TFProbabilisticModel:
    """
    TensorFlow Keras MLP for heteroscedastic probabilistic regression.
    """
    def __init__(self, input_dim):
        self.input_dim = input_dim
        self.model = self._build_model()
        
    def _build_model(self):
        inputs = layers.Input(shape=(self.input_dim,))
        x = layers.Dense(128, activation="relu")(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.1)(x)
        x = layers.Dense(32, activation="relu")(x)
        
        # Output 2 units: mean and log variance
        outputs = layers.Dense(2)(x)
        
        model = models.Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer="adam", loss=custom_nll_loss)
        return model

    def fit(self, X_train, y_train, X_val, y_val, feature_cols, epochs=100, batch_size=512):
        X_tr = X_train[feature_cols].values
        y_tr = y_train.values.reshape(-1, 1)
        X_v = X_val[feature_cols].values
        y_v = y_val.values.reshape(-1, 1)
        
        early_stopping = callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        )
        
        history = self.model.fit(
            X_tr, y_tr,
            validation_data=(X_v, y_v),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=1
        )
        return history

    def predict_distribution(self, X, feature_cols):
        X_val = X[feature_cols].values
        preds = self.model.predict(X_val)
        
        means = preds[:, 0]
        log_vars = preds[:, 1]
        
        # Clip log variance to prevent numerical errors
        log_vars = np.clip(log_vars, -15.0, 15.0)
        stds = np.sqrt(np.exp(log_vars))
        
        return means, stds
