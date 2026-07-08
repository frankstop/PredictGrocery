import json
import os

def create_demo_notebook(filepath):
    """
    Programmatically creates the interactive Jupyter notebook.
    """
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Interactive Probabilistic Grocery Price Forecasting Demo\n",
                    "\n",
                    "This notebook demonstrates how to load grocery price datasets, extract features, and use probabilistic forecasts to make smart buying decisions under price uncertainty.\n",
                    "\n",
                    "### The Core Problem\n",
                    "Standard forecasting models output a single predicted price. However, grocery pricing is highly discrete: prices stay flat for weeks, then drop suddenly during sales (promotions). A probabilistic model predicts a **mean ($\mu$)** and a **variance ($\sigma^2$)**, which allows us to estimate the probability and depth of upcoming promotions to optimize purchase timing."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "from scipy.stats import norm\n",
                    "\n",
                    "# Set plots to display inline\n",
                    "%matplotlib inline\n",
                    "sns.set_theme(style=\"whitegrid\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Load Compiled Dataset\n",
                    "We load the clean panel dataset containing exactly 13,272 products tracked over 8 weeks."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df = pd.read_csv(\"../data/grocery_prices.csv\")\n",
                    "print(f\"Dataset contains {df['upc'].nunique()} unique products across {df['date'].nunique()} weeks.\")\n",
                    "print(f\"Total rows: {df.shape[0]}\")\n",
                    "df.head()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Inspect Price Volatility\n",
                    "Let's see which categories have the highest price volatility (standard deviation over the 8 weeks)."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "volatility_by_cat = df.groupby(\"category\")[\"current_price\"].std().sort_values(ascending=False).head(10)\n",
                    "plt.figure(figsize=(10, 4))\n",
                    "sns.barplot(x=volatility_by_cat.values, y=volatility_by_cat.index, palette=\"viridis\")\n",
                    "plt.title(\"Top 10 Grocery Categories by Price Volatility\")\n",
                    "plt.xlabel(\"Price Standard Deviation ($)\")\n",
                    "plt.ylabel(\"Category\")\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Load Engineered Splits & Feature Columns"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df_train = pd.read_csv(\"../data/splits/train.csv\")\n",
                    "df_test = pd.read_csv(\"../data/splits/test.csv\")\n",
                    "\n",
                    "embedding_cols = [c for c in df_train.columns if c.startswith(\"text_svd_\")]\n",
                    "feature_cols = [\n",
                    "    \"price_lag_1\",\n",
                    "    \"promo_lag_1\",\n",
                    "    \"price_roll_mean_2\",\n",
                    "    \"price_roll_std_2\",\n",
                    "    \"price_diff_1\",\n",
                    "    \"cat_price_mean\",\n",
                    "    \"cat_promo_rate\",\n",
                    "    \"regular_price\"\n",
                    "] + embedding_cols\n",
                    "\n",
                    "print(f\"Train set: {df_train.shape[0]} rows\")\n",
                    "print(f\"Test set: {df_test.shape[0]} rows\")\n",
                    "print(f\"Features used for training ({len(feature_cols)}):\\n\", feature_cols)"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Probabilistic Buying Decision Engine (Simulation)\n",
                    "We implement a decision rule: if the current price of a product is high relative to its predicted distribution's lower bounds, we output a **WAIT** signal (anticipating a promotion). If the predicted standard deviation is extremely low, it indicates a stable price, outputting a **BUY** signal."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "def make_buying_recommendation(current_price, regular_price, pred_mean, pred_std, threshold_percentile=15):\n",
                    "    \"\"\"\n",
                    "    Outputs a BUY or WAIT recommendation based on the predicted price distribution.\n",
                    "    \"\"\"\n",
                    "    # Calculate the target lower percentile of next week's predicted price\n",
                    "    z_score = norm.ppf(threshold_percentile / 100.0)\n",
                    "    percentile_price = pred_mean + z_score * pred_std\n",
                    "    \n",
                    "    # Potential discount depth\n",
                    "    potential_discount = current_price - percentile_price\n",
                    "    discount_ratio = potential_discount / current_price\n",
                    "    \n",
                    "    # Decision logic\n",
                    "    # If next week's 15th percentile is significantly lower than current price (e.g. > 10% lower),\n",
                    "    # it suggests a very high likelihood of a sale. We advise waiting.\n",
                    "    if discount_ratio > 0.10 and pred_std > 0.15:\n",
                    "        recommendation = \"WAIT (Promotion Likely Next Week)\"\n",
                    "        reason = f\"Expected price next week could drop to ${percentile_price:.2f} (a potential {discount_ratio:.1%} savings).\"\n",
                    "    else:\n",
                    "        recommendation = \"BUY (Price Stable)\"\n",
                    "        reason = f\"Predicted price is stable near ${pred_mean:.2f} with low volatility ($\\\\sigma = {pred_std:.2f}$).\"\n",
                    "        \n",
                    "    return {\n",
                    "        \"Current Price\": f\"${current_price:.2f}\",\n",
                    "        \"Regular Price\": f\"${regular_price:.2f}\",\n",
                    "        \"Predicted Mean\": f\"${pred_mean:.2f}\",\n",
                    "        \"Predicted Std\": f\"${pred_std:.2f}\",\n",
                    "        \"15th Percentile\": f\"${percentile_price:.2f}\",\n",
                    "        \"Recommendation\": recommendation,\n",
                    "        \"Explanation\": reason\n",
                    "    }\n",
                    "\n",
                    "# Demo simulation on sample cases\n",
                    "demo_cases = [\n",
                    "    {\"name\": \"Coca-Cola 12 Pack (Volatile)\", \"curr\": 8.99, \"reg\": 8.99, \"mean\": 6.99, \"std\": 1.50},\n",
                    "    {\"name\": \"Organic Cinnamon Powder (Stable)\", \"curr\": 3.99, \"reg\": 3.99, \"mean\": 3.99, \"std\": 0.01},\n",
                    "    {\"name\": \"Tillamook Cheddar Cheese (On Sale Now)\", \"curr\": 4.99, \"reg\": 6.49, \"mean\": 6.20, \"std\": 0.60}\n",
                    "]\n",
                    "\n",
                    "results = []\n",
                    "for case in demo_cases:\n",
                    "    rec = make_buying_recommendation(case[\"curr\"], case[\"reg\"], case[\"mean\"], case[\"std\"])\n",
                    "    rec[\"Product Name\"] = case[\"name\"]\n",
                    "    results.append(rec)\n",
                    "    \n",
                    "pd.DataFrame(results)[[\"Product Name\", \"Current Price\", \"Predicted Mean\", \"Predicted Std\", \"Recommendation\", \"Explanation\"]]"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Review Saved Evaluation Plots\n",
                    "Let's look at the generated calibration curve from the training pipeline. If the curves for TensorFlow and PyTorch are close to the diagonal, it shows that the neural networks are well-calibrated and can be trusted to output valid probabilities."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from IPython.display import Image, display\n",
                    "\n",
                    "if os.path.exists(\"../reports/plots/calibration_curve.png\"):\n",
                    "    print(\"Loading Calibration Curve:\")\n",
                    "    display(Image(filename=\"../reports/plots/calibration_curve.png\", width=500))\n",
                    "else:\n",
                    "    print(\"Calibration plot not found. Make sure to run the main pipeline script first.\")"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "if os.path.exists(\"../reports/plots/accuracy_comparison.png\"):\n",
                    "    print(\"Loading Model Accuracy Comparison:\")\n",
                    "    display(Image(filename=\"../reports/plots/accuracy_comparison.png\", width=800))"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(notebook, f, indent=2)
    print(f"Jupyter notebook generated at {filepath}")

if __name__ == "__main__":
    filepath = "/Users/poweruser/.gemini/antigravity/scratch/PredictGrocery/notebooks/probabilistic_forecasting_demo.ipynb"
    create_demo_notebook(filepath)
