import numpy as np
import pandas as pd
from scipy.stats import norm

def compute_accuracy_metrics(y_true, y_pred):
    """
    Computes MAE and RMSE.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    return {
        "MAE": mae,
        "RMSE": rmse
    }

def compute_calibration_metrics(y_true, means, stds, nominal_coverage=0.80):
    """
    Computes Prediction Interval Coverage Probability (PICP), Mean Interval Width (MIW),
    and average Pinball Loss for nominal coverage.
    """
    y_true = np.array(y_true)
    means = np.array(means)
    stds = np.array(stds)
    
    # Critical value (z-score) for two-tailed normal distribution
    alpha = 1.0 - nominal_coverage
    z_score = norm.ppf(1.0 - alpha / 2.0)
    
    # Calculate interval bounds
    lower_bound = means - z_score * stds
    upper_bound = means + z_score * stds
    
    # PICP: Fraction of actuals within bounds
    covered = (y_true >= lower_bound) & (y_true <= upper_bound)
    picp = np.mean(covered)
    
    # MIW: Average width of the intervals
    widths = upper_bound - lower_bound
    miw = np.mean(widths)
    
    # Pinball Loss for lower and upper quantiles (e.g., 0.10 and 0.90 for 80% coverage)
    tau_low = alpha / 2.0
    tau_high = 1.0 - alpha / 2.0
    
    q_low = means - z_score * stds  # norm.ppf(tau_low) = -z_score
    q_high = means + z_score * stds # norm.ppf(tau_high) = z_score
    
    loss_low = np.mean(np.maximum(tau_low * (y_true - q_low), (tau_low - 1.0) * (y_true - q_low)))
    loss_high = np.mean(np.maximum(tau_high * (y_true - q_high), (tau_high - 1.0) * (y_true - q_high)))
    
    avg_pinball_loss = (loss_low + loss_high) / 2.0
    
    return {
        "PICP": picp,
        "MIW": miw,
        "PinballLoss": avg_pinball_loss,
        "NominalCoverage": nominal_coverage
    }

def evaluate_predictions(y_true, means, stds, model_name):
    """
    Evaluates point and probabilistic forecasts.
    """
    acc = compute_accuracy_metrics(y_true, means)
    cal_80 = compute_calibration_metrics(y_true, means, stds, nominal_coverage=0.80)
    cal_95 = compute_calibration_metrics(y_true, means, stds, nominal_coverage=0.95)
    
    return {
        "model": model_name,
        "MAE": acc["MAE"],
        "RMSE": acc["RMSE"],
        "PICP_80": cal_80["PICP"],
        "MIW_80": cal_80["MIW"],
        "Pinball_80": cal_80["PinballLoss"],
        "PICP_95": cal_95["PICP"],
        "MIW_95": cal_95["MIW"],
        "Pinball_95": cal_95["PinballLoss"]
    }
