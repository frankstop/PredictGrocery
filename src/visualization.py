import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm

# Set style for high-quality visuals
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16,
    "figure.dpi": 200
})

def plot_product_forecasts(df_test, predictions, target_upcs, output_dir):
    """
    Plots the price history and forecasts (with 80% and 95% uncertainty intervals)
    for a list of selected products.
    predictions is a dict: {model_name: (means, stds)}
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # We want to show history + forecast. Let's merge test predictions with the test dataframe.
    # Note: df_test contains the test week (Week 8). But to show a nice time-series,
    # we can show Weeks 2-7 as history, and Week 8 as the forecast target!
    # Wait, df_test only contains Week 8 observations. If we want a longitudinal plot,
    # we can load the full splits to show the past weeks, and then plot Week 8 with uncertainty!
    # Let's write a plotting function that accepts the full dataframe (history + test)
    # and plots the actual prices over all weeks, and plots the predicted distribution for the test week.
    
    # Let's group by UPC and plot
    for upc in target_upcs:
        prod_data = df_test[df_test["upc"] == upc]
        if prod_data.empty:
            continue
        
        name = prod_data["name"].iloc[0]
        cat = prod_data["category"].iloc[0]
        
        plt.figure(figsize=(10, 5))
        
        # Plot models
        for model_name, (means, stds) in predictions.items():
            # Find the index of this product in df_test
            idx = df_test[df_test["upc"] == upc].index
            # Since df_test indices might not be 0-based sequential, we map using the index alignment
            # The predictions are aligned with df_test rows.
            # Let's find the position in the predictions arrays.
            # predictions arrays are aligned with df_test.
            pos = np.where(df_test["upc"].values == upc)[0]
            if len(pos) == 0:
                continue
            
            p_mean = means[pos][0]
            p_std = stds[pos][0]
            
            # Since test is just 1 week (Week 8: 2026-07-05), let's plot it as a point with error bars!
            # Or if we have multiple weeks in df_test, we plot as lines.
            # Since df_test has exactly 1 week (July 5, 2026), let's plot:
            # - Weeks 2-7 as actual prices (line)
            # - Week 8 actual price (point)
            # - Week 8 predicted price mean and 80%/95% interval (shaded bar or error bar)
            
            # Let's extract history for this product
            # Wait, the history can be retrieved from training/validation splits.
            # If we don't have the full history inside this function, we can just print the predicted distribution.
            # Let's make sure the function is passed the full history or we load it.
            # Let's design the function to accept the full historical dataframe.
            
def plot_forecast_time_series(df_full, df_test, predictions, target_upcs, output_dir):
    """
    Plots historical prices and predicted test week price distribution (mean and intervals).
    predictions: dict {model_name: (means_test, stds_test)}
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Unique dates sorted
    dates = sorted(df_full["date"].unique())
    # Test date is the last date
    test_date = dates[-1]
    hist_dates = dates[:-1]
    
    for upc in target_upcs:
        prod_hist = df_full[(df_full["upc"] == upc) & (df_full["date"] != test_date)].sort_values("date")
        prod_test = df_test[df_test["upc"] == upc]
        
        if prod_test.empty:
            continue
            
        name = prod_test["name"].iloc[0]
        cat = prod_test["category"].iloc[0]
        actual_test_price = prod_test["current_price"].iloc[0]
        
        plt.figure(figsize=(10, 5))
        
        # Plot history
        plt.plot(prod_hist["date"], prod_hist["current_price"], marker="o", color="#1f77b4", label="Historical Price", linewidth=2)
        
        # Plot actual test point
        plt.scatter([test_date], [actual_test_price], color="black", s=80, zorder=5, label=f"Actual Price ({test_date})")
        
        # Plot model forecasts
        colors = {"TensorFlow": "#ff7f0e", "PyTorch": "#2ca02c", "Ridge": "#d62728", "Naive": "#7f7f7f"}
        offset = -0.15
        
        # Get position of UPC in test set
        test_pos = np.where(df_test["upc"].values == upc)[0][0]
        
        for model_name, (means, stds) in predictions.items():
            mean_val = means[test_pos]
            std_val = stds[test_pos]
            color = colors.get(model_name, "#9467bd")
            
            # Confidence intervals
            z_80 = norm.ppf(0.90)
            z_95 = norm.ppf(0.975)
            
            # Draw predictions with error bars (offset slightly to avoid overlap)
            x_pos = len(hist_dates) + offset
            
            # Plot predicted mean
            plt.scatter([x_pos], [mean_val], color=color, marker="D", s=60, zorder=4, label=f"{model_name} Predict (Mean)")
            
            # 80% CI (inner bar, thicker)
            plt.plot([x_pos, x_pos], [mean_val - z_80 * std_val, mean_val + z_80 * std_val], color=color, linewidth=4, alpha=0.6, zorder=3)
            # 95% CI (outer bar, thinner)
            plt.plot([x_pos, x_pos], [mean_val - z_95 * std_val, mean_val + z_95 * std_val], color=color, linewidth=1.5, alpha=0.4, zorder=2)
            
            offset += 0.1
            
        plt.xticks(ticks=range(len(dates)), labels=dates, rotation=15)
        plt.title(f"Price Forecast & Uncertainty: {name[:50]}...\nUPC: {upc} | Category: {cat}")
        plt.ylabel("Price ($)")
        plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
        plt.tight_layout()
        
        # Save plot
        filename = f"forecast_{upc}.png"
        plt.savefig(os.path.join(output_dir, filename), dpi=200, bbox_inches="tight")
        plt.close()

def plot_calibration_curves(y_true, predictions, output_dir):
    """
    Plots empirical vs nominal coverage curves.
    predictions: dict {model_name: (means, stds)}
    """
    os.makedirs(output_dir, exist_ok=True)
    y_true = np.array(y_true)
    
    # Coverage levels to test
    nominal_coverages = np.linspace(0.05, 0.95, 19)
    
    plt.figure(figsize=(7, 7))
    # Diagonal line (perfect calibration)
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration", alpha=0.7)
    
    colors = {"TensorFlow": "#ff7f0e", "PyTorch": "#2ca02c", "Ridge": "#d62728", "Naive": "#7f7f7f"}
    
    for model_name, (means, stds) in predictions.items():
        empirical_coverages = []
        
        for nominal in nominal_coverages:
            alpha = 1.0 - nominal
            z = norm.ppf(1.0 - alpha / 2.0)
            
            lower = means - z * stds
            upper = means + z * stds
            
            covered = (y_true >= lower) & (y_true <= upper)
            empirical = np.mean(covered)
            empirical_coverages.append(empirical)
            
        plt.plot(nominal_coverages, empirical_coverages, marker="o", color=colors.get(model_name), label=model_name, linewidth=2)
        
    plt.title("Uncertainty Calibration Curve\n(Nominal vs. Empirical Coverage)")
    plt.xlabel("Nominal Coverage")
    plt.ylabel("Empirical Coverage (PICP)")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "calibration_curve.png"), dpi=200, bbox_inches="tight")
    plt.close()

def plot_error_vs_uncertainty(y_true, means, stds, model_name, output_dir):
    """
    Plots prediction absolute error vs predicted uncertainty (standard deviation).
    This validates whether the uncertainty represents actual model error.
    """
    os.makedirs(output_dir, exist_ok=True)
    y_true = np.array(y_true)
    
    abs_errors = np.abs(y_true - means)
    
    plt.figure(figsize=(7, 5))
    # Hexbin plot is cleaner than scatter plot for dense points
    plt.hexbin(stds, abs_errors, gridsize=30, cmap="Blues", mincnt=1)
    cb = plt.colorbar()
    cb.set_label("Count")
    
    # Fit trendline
    slope, intercept = np.polyfit(stds, abs_errors, 1)
    stds_range = np.linspace(np.min(stds), np.max(stds), 100)
    plt.plot(stds_range, slope * stds_range + intercept, "r-", linewidth=2.5, label=f"Trend (slope={slope:.3f})")
    
    plt.title(f"Error vs. Predicted Uncertainty ({model_name})")
    plt.xlabel("Predicted Standard Deviation ($\sigma$)")
    plt.ylabel("Absolute Prediction Error ($|y - \hat{y}|$)")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"error_vs_uncertainty_{model_name.lower()}.png"), dpi=200, bbox_inches="tight")
    plt.close()

def plot_metric_comparisons(results_list, output_dir):
    """
    results_list: list of dicts, each with model, MAE, RMSE, PICP_80, PICP_95, etc.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(results_list)
    
    # 1. Accuracy comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    sns.barplot(data=df, x="model", y="MAE", ax=axes[0], palette="muted")
    axes[0].set_title("Mean Absolute Error (MAE) - Lower is Better")
    axes[0].set_ylabel("MAE ($)")
    axes[0].set_xlabel("Model")
    
    sns.barplot(data=df, x="model", y="RMSE", ax=axes[1], palette="muted")
    axes[1].set_title("Root Mean Squared Error (RMSE) - Lower is Better")
    axes[1].set_ylabel("RMSE ($)")
    axes[1].set_xlabel("Model")
    
    plt.suptitle("Model Accuracy Comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "accuracy_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close()
    
    # 2. Calibration comparison (PICP vs Nominal)
    plt.figure(figsize=(8, 5))
    # Reshape for seaborn plotting
    df_melt = pd.melt(df, id_vars=["model"], value_vars=["PICP_80", "PICP_95"], var_name="nominal", value_name="empirical")
    df_melt["nominal"] = df_melt["nominal"].map({"PICP_80": 0.80, "PICP_95": 0.95})
    
    sns.barplot(data=df_melt, x="nominal", y="empirical", hue="model", palette="muted")
    # Draw horizontal target lines
    plt.axhline(0.80, color="gray", linestyle="--", alpha=0.7)
    plt.axhline(0.95, color="gray", linestyle="-.", alpha=0.7)
    
    plt.title("Prediction Interval Coverage Probability (PICP)\n(Target: 80% and 95%)")
    plt.ylabel("Empirical Coverage")
    plt.xlabel("Nominal Target Coverage")
    plt.ylim(0, 1.1)
    plt.legend(title="Model", loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "calibration_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close()
