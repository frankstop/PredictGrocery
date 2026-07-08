# Probabilistic Grocery Price and Promotion Forecasting (`PredictGrocery`)

This project builds probabilistic price forecasting models using longitudinal weekly price snapshot data collected from the freshop storefront API of King Kullen. 

The core objective is to predict the probability distribution (the expected price $\mu$ and the uncertainty range $\sigma$) of grocery items for the next week, enabling consumers to optimize purchase timing and retailers to manage margin risk.

## 🏛 Project Architecture

```
PredictGrocery/
├── pyproject.toml              # Project dependencies and metadata
├── README.md                   # Setup and execution guide
├── data/
│   ├── grocery_prices.csv      # Compiled clean panel dataset
│   └── splits/                 # Train/Val/Test data splits
├── src/
│   ├── data_loader.py          # Panel builder from KingKullenResearch
│   ├── features.py             # Lag, rolling, category & text features
│   ├── baselines.py            # Naive & Ridge baseline models
│   ├── tf_model.py             # TensorFlow probabilistic MLP
│   ├── torch_model.py          # PyTorch probabilistic MLP
│   ├── evaluation.py           # Point & probabilistic metrics
│   ├── visualization.py        # Forecasting plots & calibration curves
│   └── run_pipeline.py         # Full orchestrator script
├── notebooks/
│   └── probabilistic_forecasting_demo.ipynb   # Interactive demo notebook
└── tests/
    └── test_pipeline.py        # Automated test suite
```

---

## 🚀 Setup and Installation

This project uses `uv` (a fast Python package manager and runner). 

Ensure you have `uv` installed. If not, follow instructions at [astral.sh/uv](https://astral.sh/uv).

### Development Environment Setup

All execution commands will automatically set up the virtual environment and install dependencies listed in `pyproject.toml` on first run.

---

## 🏃 Execution Guide

### 1. Run the Full Forecasting Pipeline
To load data, run feature engineering, train all models (Naive, Ridge, TensorFlow, PyTorch), evaluate accuracy/calibration, and generate plots and the markdown report:
```bash
uv run python3 src/run_pipeline.py
```
This command outputs:
- Chronological train/val/test split datasets under `data/splits/`
- Prediction interval and calibration plots under `reports/plots/`
- Evaluation report under `reports/evaluation_report.md`

### 2. Run the Automated Tests
To run unit tests verifying features, baseline models, and neural network architectures:
```bash
uv run python3 -m unittest discover tests
```

### 3. Open the Demo Notebook
To open the interactive Jupyter walkthrough:
```bash
uv run jupyter notebook notebooks/probabilistic_forecasting_demo.ipynb
```

---

## 📊 Probabilistic Forecasting & Decision Logic

In standard forecasting, a single point estimate (e.g. expected price = \$3.50) is returned. This is inadequate for grocery pricing which is "sticky" and discrete: a soda pack might cost \$8.99 for four weeks, then drop to \$5.99 on sale.

By predicting both the mean ($\mu$) and standard deviation ($\sigma$) using **heteroscedastic regression** (variance changing depending on product features, text, category, and past sales), we can model the distribution:

$$\text{Price} \sim \mathcal{N}(\mu, \sigma^2)$$

### Purchase Decision Rule (Consumer / B2B Buyer)
For a target percentile threshold (e.g. $\tau = 15\%$):
- Compute the lower bounds: $q_{0.15} = \mu - 1.036\sigma$
- If the current price $y_t$ is significantly higher than next week's 15th percentile ($y_t - q_{0.15} > \text{margin}$), a **WAIT (Promotion Likely)** signal is triggered.
- If the standard deviation $\sigma$ is extremely small (stable commodities like spices or canned goods), a **BUY (Price Stable)** signal is triggered.
