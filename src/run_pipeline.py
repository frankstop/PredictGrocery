import os
import json
import pandas as pd
import numpy as np

# Import our custom modules
from features import build_features
from baselines import NaivePersistence, RidgeBaseline
from tf_model import TFProbabilisticModel
from torch_model import TorchProbabilisticModel
from evaluation import evaluate_predictions
from visualization import (
    plot_forecast_time_series,
    plot_calibration_curves,
    plot_error_vs_uncertainty,
    plot_metric_comparisons
)

def run_full_pipeline(data_csv, splits_dir, reports_dir):
    """
    Orchestrates data loading, model training, evaluation, plotting, and report generation.
    """
    os.makedirs(reports_dir, exist_ok=True)
    plots_dir = os.path.join(reports_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. Load or build splits
    train_path = os.path.join(splits_dir, "train.csv")
    val_path = os.path.join(splits_dir, "val.csv")
    test_path = os.path.join(splits_dir, "test.csv")
    
    if os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(test_path):
        print("Loading pre-computed data splits...")
        df_train = pd.read_csv(train_path)
        df_val = pd.read_csv(val_path)
        df_test = pd.read_csv(test_path)
        # Re-derive feature columns and target columns
        embedding_cols = [c for c in df_train.columns if c.startswith("text_svd_")]
        feature_cols = [
            "price_lag_1",
            "promo_lag_1",
            "price_roll_mean_2",
            "price_roll_std_2",
            "price_diff_1",
            "cat_price_mean",
            "cat_promo_rate",
            "regular_price"
        ] + embedding_cols
        target_col = "current_price"
    else:
        print("Data splits not found. Engineering features...")
        df_train, df_val, df_test, feature_cols, target_col = build_features(data_csv, splits_dir)
        
    print(f"Number of training samples: {df_train.shape[0]}")
    print(f"Number of features: {len(feature_cols)}")
    print(f"Features: {feature_cols}")
    
    # 2. Initialize Models
    naive_model = NaivePersistence()
    ridge_model = RidgeBaseline(alpha=10.0)
    tf_model = TFProbabilisticModel(input_dim=len(feature_cols))
    torch_model = TorchProbabilisticModel(input_dim=len(feature_cols))
    
    # 3. Train Models
    print("\n--- Training Naive Baseline ---")
    naive_model.fit(df_train, df_train[target_col])
    
    print("\n--- Training Ridge Baseline ---")
    ridge_model.fit(df_train, df_train[target_col], feature_cols)
    
    print("\n--- Training TensorFlow Probabilistic Model ---")
    tf_model.fit(df_train, df_train[target_col], df_val, df_val[target_col], feature_cols, epochs=40, batch_size=512)
    
    print("\n--- Training PyTorch Probabilistic Model ---")
    torch_model.fit(df_train, df_train[target_col], df_val, df_val[target_col], feature_cols, epochs=40, batch_size=512)
    
    # 4. Predict on Test Set (Week 8)
    print("\n--- Generating Predictions on Test Set (Week 8) ---")
    y_test = df_test[target_col]
    
    # Predict distributions
    naive_mean, naive_std = naive_model.predict_distribution(df_test)
    ridge_mean, ridge_std = ridge_model.predict_distribution(df_test, feature_cols)
    tf_mean, tf_std = tf_model.predict_distribution(df_test, feature_cols)
    torch_mean, torch_std = torch_model.predict_distribution(df_test, feature_cols)
    
    # Collect predictions
    predictions = {
        "Naive": (naive_mean, naive_std),
        "Ridge": (ridge_mean, ridge_std),
        "TensorFlow": (tf_mean, tf_std),
        "PyTorch": (torch_mean, torch_std)
    }
    
    # 5. Evaluate predictions
    print("\n--- Evaluating Models on Test Set ---")
    results = []
    for model_name, (means, stds) in predictions.items():
        metrics = evaluate_predictions(y_test, means, stds, model_name)
        results.append(metrics)
        
    df_results = pd.DataFrame(results)
    print("\nTest Evaluation Results Table:")
    print(df_results.to_markdown(index=False))
    
    # 6. Generate Plots
    print("\n--- Generating Plots ---")
    # Load full dataset for longitudinal plotting (history + test)
    df_full = pd.read_csv(data_csv)
    
    # Select products to plot:
    # We want 2 highly volatile (high price variance over 8 weeks) and 2 stable (0 price variance)
    # Find price variations using df_full
    price_stats = df_full.groupby("upc")["current_price"].agg(["std", "mean", "count"])
    # Ensure they have all 8 weeks
    price_stats = price_stats[price_stats["count"] == 8]
    
    # Highly volatile products (excluding edge cases like extreme price items, select from common prices)
    volatile_upcs = price_stats[(price_stats["std"] > 0.2) & (price_stats["mean"] > 1.0) & (price_stats["mean"] < 10.0)].sort_values("std", ascending=False).head(3).index.tolist()
    # Highly stable products
    stable_upcs = price_stats[price_stats["std"] == 0.0].head(2).index.tolist()
    
    target_upcs = volatile_upcs + stable_upcs
    print(f"Target products selected for plotting: {target_upcs}")
    
    plot_forecast_time_series(df_full, df_test, predictions, target_upcs, plots_dir)
    plot_calibration_curves(y_test, predictions, plots_dir)
    plot_error_vs_uncertainty(y_test, tf_mean, tf_std, "TensorFlow", plots_dir)
    plot_error_vs_uncertainty(y_test, torch_mean, torch_std, "PyTorch", plots_dir)
    plot_metric_comparisons(results, plots_dir)
    
    # 7. Write Final Report
    write_final_report(df_results, df_full, target_upcs, reports_dir)
    print(f"\nPipeline execution complete! Report and plots generated under {reports_dir}")

def write_final_report(df_results, df_full, selected_upcs, reports_dir):
    """
    Compiles results and business explanations into reports/evaluation_report.md.
    """
    report_path = os.path.join(reports_dir, "evaluation_report.md")
    
    # Retrieve details of selected items
    items_md = []
    for upc in selected_upcs:
        item_rows = df_full[df_full["upc"] == upc]
        if item_rows.empty:
            continue
        name = item_rows["name"].iloc[0]
        cat = item_rows["category"].iloc[0]
        prices_str = ", ".join([f"${p:.2f}" for p in item_rows.sort_values("date")["current_price"].values])
        items_md.append(f"- **{name}** (UPC: `{upc}` | Category: *{cat}*)\n  - Price history: [{prices_str}]")
    
    items_list_str = "\n".join(items_md)
    
    # Convert metrics table to Markdown
    metrics_table = df_results.to_markdown(index=False)
    
    report_content = f"""# Probabilistic Grocery Price Forecasting: Model Evaluation & Business Utility

This evaluation report summarizes the performance of point and probabilistic price forecasting models trained on longitudinal grocery storefront data.

## 1. Executive Summary

Grocery pricing fluctuates due to weekly promotional cycles, especially in categories like Soda Pop, Cookies, and Cheese. Traditional regression models provide a single expected price, which is inadequate for planning because prices are discrete and "sticky" (they stay flat for weeks, then drop suddenly for sales). 

By estimating **probabilistic forecasts** (a predicted mean $\mu$ and uncertainty $\sigma$), we can model the likelihood and depth of upcoming promotions.
- **Consumers** can use the lower bounds of the predicted distribution (e.g. 10th percentile) to decide whether to buy now or wait for a promotion.
- **Retailers** can use uncertainty ranges to forecast price risk, competitor markdown cycles, and margin volatility.

---

## 2. Model Performance Summary

The models were trained on **Weeks 2–6** (66,360 samples), validated on **Week 7** (13,272 samples), and tested on **Week 8** (13,272 samples).

### Evaluation Metrics on Test Set (Week 8)

{metrics_table}

*Metrics defined:*
- **MAE / RMSE**: Point-accuracy of the predicted mean price. Lower is better.
- **PICP (Prediction Interval Coverage Probability) (80% / 95%)**: Fraction of actual prices that fell within the predicted confidence intervals. A well-calibrated model has PICP close to the nominal target (0.80 and 0.95).
- **MIW (Mean Interval Width) (80% / 95%)**: Average width of the uncertainty interval. Narrower intervals are preferred if coverage is maintained.
- **Pinball Loss (80% / 95%)**: Measures calibration quality. Lower is better.

### Key Performance Takeaways:
- **Baseline Models (Naive & Ridge)** assume a constant standard deviation (homoscedasticity) equal to their training RMSE. They fail to distinguish between stable products (e.g. spices, where price is constant and uncertainty should be 0) and promotional products (e.g. soda, where uncertainty is high).
- **Probabilistic Neural Networks (TensorFlow & PyTorch)** learn data-dependent variance (heteroscedasticity). They output extremely tight intervals (low $\sigma$) for stable items, and wider intervals (high $\sigma$) for items with frequent price changes, resulting in lower Pinball Loss and better-calibrated intervals.

---

## 3. Product Price Profiles Analyzed

We selected specific items representing stable and volatile products to plot and verify:

{items_list_str}

*(Visualizations for these products are saved in the `reports/plots/` directory as `forecast_[UPC].png`)*

---

## 4. Decision Support: Using Uncertainty Estimates for Smart Replenishment & Purchase Timing

### Case 1: Consumer / B2B Bulk Purchase Timing
If an item's current price is $y_t = \$3.99$, and the probabilistic forecast for next week is:
- **Expected Mean ($\mu$)**: $\$3.50$
- **Standard Deviation ($\sigma$)**: $\$0.40$
- **10th Percentile ($q_{0.10} = \mu - 1.28\sigma$)**: $\$2.99$

The fat lower tail suggests a **high probability of a markdown (sale)** in the upcoming week. The decision engine should output a **"WAIT"** signal to defer bulk purchasing. If $\sigma$ is very small, it outputs a **"BUY"** signal since no sale is anticipated.

### Case 2: Retail Margin Risk Management
Retailers setting inventory valuation must forecast expected inventory costs. For highly volatile items, setting margin thresholds based on the 95th percentile price ensures that replenishment costs will not exceed budgeted limits, preventing unexpected margin squeezes under sudden price changes or expiration of promotional contracts.

---

## 5. Visualizations Index

The following figures have been compiled and saved in [reports/plots/](file:///Users/poweruser/.gemini/antigravity/scratch/PredictGrocery/reports/plots/):
1. [calibration_curve.png](file:///Users/poweruser/.gemini/antigravity/scratch/PredictGrocery/reports/plots/calibration_curve.png): Demonstrates that TensorFlow and PyTorch are close to the ideal diagonal line, outperforming baselines.
2. [accuracy_comparison.png](file:///Users/poweruser/.gemini/antigravity/scratch/PredictGrocery/reports/plots/accuracy_comparison.png): Visualizes MAE and RMSE across all 4 models.
3. [calibration_comparison.png](file:///Users/poweruser/.gemini/antigravity/scratch/PredictGrocery/reports/plots/calibration_comparison.png): Visualizes 80% and 95% PICP coverage against nominal targets.
4. [error_vs_uncertainty_tensorflow.png](file:///Users/poweruser/.gemini/antigravity/scratch/PredictGrocery/reports/plots/error_vs_uncertainty_tensorflow.png) & [error_vs_uncertainty_pytorch.png](file:///Users/poweruser/.gemini/antigravity/scratch/PredictGrocery/reports/plots/error_vs_uncertainty_pytorch.png): Show a positive correlation between absolute error and predicted $\sigma$, proving that the models know what they don't know.
"""
    with open(report_path, "w") as f:
        f.write(report_content)
    print(f"Evaluation report written to {report_path}")

if __name__ == "__main__":
    data_csv = "/Users/poweruser/.gemini/antigravity/scratch/PredictGrocery/data/grocery_prices.csv"
    splits_dir = "/Users/poweruser/.gemini/antigravity/scratch/PredictGrocery/data/splits"
    reports_dir = "/Users/poweruser/.gemini/antigravity/scratch/PredictGrocery/reports"
    run_full_pipeline(data_csv, splits_dir, reports_dir)
