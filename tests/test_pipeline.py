import unittest
import numpy as np
import pandas as pd
import torch
import tensorflow as tf

from src.baselines import NaivePersistence, RidgeBaseline
from src.tf_model import TFProbabilisticModel
from src.torch_model import TorchProbabilisticModel
from src.evaluation import compute_accuracy_metrics, compute_calibration_metrics

class TestPredictGroceryPipeline(unittest.TestCase):
    def setUp(self):
        # Create a simple synthetic dataframe for testing
        np.random.seed(42)
        self.n_samples = 100
        self.feature_cols = ["feat_1", "feat_2", "price_lag_1"]
        self.target_col = "current_price"
        
        self.X_train = pd.DataFrame({
            "feat_1": np.random.randn(self.n_samples),
            "feat_2": np.random.randn(self.n_samples),
            "price_lag_1": np.random.uniform(1.0, 5.0, self.n_samples)
        })
        self.y_train = pd.Series(self.X_train["price_lag_1"] + np.random.normal(0, 0.1, self.n_samples))
        
        self.X_val = pd.DataFrame({
            "feat_1": np.random.randn(20),
            "feat_2": np.random.randn(20),
            "price_lag_1": np.random.uniform(1.0, 5.0, 20)
        })
        self.y_val = pd.Series(self.X_val["price_lag_1"] + np.random.normal(0, 0.1, 20))

    def test_baselines(self):
        # Test Naive
        naive = NaivePersistence()
        naive.fit(self.X_train, self.y_train)
        means, stds = naive.predict_distribution(self.X_val)
        self.assertEqual(len(means), 20)
        self.assertEqual(len(stds), 20)
        self.assertTrue(np.all(stds > 0.0))
        
        # Test Ridge
        ridge = RidgeBaseline()
        ridge.fit(self.X_train, self.y_train, self.feature_cols)
        means, stds = ridge.predict_distribution(self.X_val, self.feature_cols)
        self.assertEqual(len(means), 20)
        self.assertEqual(len(stds), 20)

    def test_tf_model_shape(self):
        # Test TF model compilation and shapes
        model = TFProbabilisticModel(input_dim=len(self.feature_cols))
        preds = model.model.predict(self.X_train[self.feature_cols].values)
        self.assertEqual(preds.shape, (self.n_samples, 2))
        
        # Verify standard deviation prediction shape
        means, stds = model.predict_distribution(self.X_val, self.feature_cols)
        self.assertEqual(len(means), 20)
        self.assertEqual(len(stds), 20)
        self.assertTrue(np.all(stds > 0.0))

    def test_torch_model_shape(self):
        # Test PyTorch model compilation and forward pass
        model = TorchProbabilisticModel(input_dim=len(self.feature_cols))
        means, stds = model.predict_distribution(self.X_val, self.feature_cols)
        self.assertEqual(len(means), 20)
        self.assertEqual(len(stds), 20)
        self.assertTrue(np.all(stds > 0.0))

    def test_evaluation_metrics(self):
        # Simple test of evaluation metric calculations
        y_true = [1.0, 2.0, 3.0]
        y_pred = [1.1, 1.9, 3.2]
        
        acc = compute_accuracy_metrics(y_true, y_pred)
        self.assertAlmostEqual(acc["MAE"], 0.4 / 3.0)
        
        # Test calibration
        means = np.array([1.0, 2.0, 3.0])
        stds = np.array([0.1, 0.1, 0.1])
        cal = compute_calibration_metrics(y_true, means, stds, nominal_coverage=0.80)
        # For 80% coverage, z is ~1.28. With std 0.1, range is +/- 0.128.
        # actuals: 1.0 (mean=1.0, error=0 -> covered), 2.0 (mean=2.0, error=0 -> covered), 3.0 (mean=3.0, error=0 -> covered)
        # All three are covered, so PICP should be 1.0
        self.assertEqual(cal["PICP"], 1.0)

if __name__ == "__main__":
    unittest.main()
