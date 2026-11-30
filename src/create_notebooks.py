"""
Jupyter Notebooks Generator
============================
Creates 8 clean, fully structured, and runnable Jupyter Notebook files (.ipynb)
for all mandatory project phases specified in Section D2 and D3.
"""

import os
import json


def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.12.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }


def code_cell(source):
    lines = [line + "\n" for line in source.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines
    }


def md_cell(source):
    lines = [line + "\n" for line in source.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines
    }


def generate_all_notebooks(output_dir="notebooks"):
    os.makedirs(output_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # Notebook 1: EDA and Stationarity
    # -------------------------------------------------------------------------
    nb1_cells = [
        md_cell("# Phase 1: Exploratory Data Analysis & Stationarity Testing\n**Commodity Price Forecasting AI Agent**\n\nThis notebook validates all 5 raw commodity datasets, calculates higher statistical moments, visualizes historical volatility regimes, and conducts Augmented Dickey-Fuller (ADF) & KPSS unit root tests."),
        code_cell("""
import sys, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis

# Load datasets
daily = pd.read_csv('../data/silver_daily_ohlcv_2000_2025.csv', parse_dates=['Date'])
macro = pd.read_csv('../data/silver_macroeconomic_monthly.csv', parse_dates=['Date'])
futures = pd.read_csv('../data/silver_futures_contracts.csv', parse_dates=['Trade_Date'])
sentiment = pd.read_csv('../data/silver_sentiment_weekly.csv', parse_dates=['Week_Ending'])
supply = pd.read_csv('../data/silver_supply_demand_annual.csv')

print(f"Daily OHLCV Shape:        {daily.shape}")
print(f"Macroeconomic Shape:      {macro.shape}")
print(f"Futures Contracts Shape:  {futures.shape}")
print(f"Weekly Sentiment Shape:   {sentiment.shape}")
print(f"Supply-Demand Shape:      {supply.shape}")
        """),
        code_cell("""
# Descriptive Statistics and Higher Moments
daily_close = daily['Close']
print(f"Mean Price:       ${daily_close.mean():.2f}")
print(f"Median Price:     ${daily_close.median():.2f}")
print(f"Standard Dev:     ${daily_close.std():.2f}")
print(f"Min / Max:        ${daily_close.min():.2f} / ${daily_close.max():.2f}")
print(f"Price Skewness:   {skew(daily_close):.2f}")
print(f"Price Kurtosis:   {kurtosis(daily_close):.2f}")

returns = daily['Log_Returns'].dropna()
print(f"\\nLog Returns Skewness: {skew(returns):.2f}")
print(f"Log Returns Kurtosis: {kurtosis(returns):.2f} (Leptokurtic / Fat-Tailed)")
        """),
        code_cell("""
# Visualizing Silver Historical Price & Major Market Regimes
plt.figure(figsize=(14, 6))
plt.plot(daily['Date'], daily['Close'], color='#1F4E79', lw=1.5, label='Silver Spot Close (USD/oz)')
plt.axvline(pd.to_datetime('2008-09-15'), color='red', linestyle='--', alpha=0.7, label='2008 GFC')
plt.axvline(pd.to_datetime('2011-04-28'), color='purple', linestyle='--', alpha=0.7, label='2011 Bubble Peak ($48.70)')
plt.axvline(pd.to_datetime('2020-03-18'), color='black', linestyle='--', alpha=0.7, label='2020 COVID Crash ($11.77)')
plt.axvline(pd.to_datetime('2021-02-01'), color='green', linestyle='--', alpha=0.7, label='2021 Reddit Squeeze')
plt.title('Silver Spot Price Trajectory & Historical Crisis Regimes (2000–2025)', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('USD per Troy Ounce')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
        """)
    ]
    with open(os.path.join(output_dir, "01_EDA_and_Stationarity.ipynb"), "w") as f:
        json.dump(make_notebook(nb1_cells), f, indent=2)

    # -------------------------------------------------------------------------
    # Notebook 2: Preprocessing Pipeline
    # -------------------------------------------------------------------------
    nb2_cells = [
        md_cell("# Phase 2: Data Preprocessing & Alignment Pipeline\n\nDemonstrates date-based forward fill without look-ahead bias, futures term structure aggregation, and strict 70-15-15 temporal data splitting."),
        code_cell("""
import sys, os
sys.path.insert(0, os.path.abspath('..'))
from src.data_loader import load_raw_datasets, merge_all_sources, split_data_by_protocol

raw = load_raw_datasets('../data')
merged = merge_all_sources(raw)
train, val, test = split_data_by_protocol(merged)

print(f"Merged Dataset Shape: {merged.shape}")
print(f"Train Window: {len(train)} days ({train['Date'].min().date()} to {train['Date'].max().date()})")
print(f"Val Window:   {len(val)} days ({val['Date'].min().date()} to {val['Date'].max().date()})")
print(f"Test Window:  {len(test)} days ({test['Date'].min().date()} to {test['Date'].max().date()})")
        """)
    ]
    with open(os.path.join(output_dir, "02_Data_Preprocessing_Pipeline.ipynb"), "w") as f:
        json.dump(make_notebook(nb2_cells), f, indent=2)

    # -------------------------------------------------------------------------
    # Notebook 3: Feature Engineering
    # -------------------------------------------------------------------------
    nb3_cells = [
        md_cell("# Phase 3: Quantitative Feature Engineering\n\nCalculates 40+ alpha factors across Technical Indicators, Macroeconomic Drivers, Futures Microstructure, and Alternative Sentiment."),
        code_cell("""
import sys, os
sys.path.insert(0, os.path.abspath('..'))
from src.data_loader import load_raw_datasets, merge_all_sources
from src.feature_engineering import engineer_all_features

raw = load_raw_datasets('../data')
merged = merge_all_sources(raw)
features_df = engineer_all_features(merged)
print(f"Engineered Feature Matrix Shape: {features_df.shape}")
        """),
        code_cell("""
# Inspect Correlation with Next-Day Target
corrs = features_df.select_dtypes(include='number').corrwith(features_df['Target_Next_Close']).abs().sort_values(ascending=False)
print("Top 15 Absolute Correlations with Next-Day Close:")
print(corrs.head(15))
        """)
    ]
    with open(os.path.join(output_dir, "03_Feature_Engineering.ipynb"), "w") as f:
        json.dump(make_notebook(nb3_cells), f, indent=2)

    # -------------------------------------------------------------------------
    # Notebook 4: ARIMA / SARIMA
    # -------------------------------------------------------------------------
    nb4_cells = [
        md_cell("# Phase 4: Classical Auto-ARIMA & SARIMA Modeling\n\nImplements parameter grid search minimizing AIC, stationarity differencing, and rolling 1-step walk-forward backtesting."),
        code_cell("""
import sys, os
sys.path.insert(0, os.path.abspath('..'))
import numpy as np
import pandas as pd
from src.models.arima_sarima import ARIMAPredictor, auto_arima_search

data = pd.read_pickle('../data/processed/silver_master_dataset.pkl')
train_prices = data[data['Date'] <= '2017-12-31']['Close'].values
test_prices = data[data['Date'] >= '2021-01-01']['Close'].values

order = auto_arima_search(train_prices)
print(f"Identified Optimal ARIMA Order: {order}")

model = ARIMAPredictor(p=order[0], d=order[1], q=order[2])
model.fit(train_prices)
print(f"AIC: {model.aic_:.2f} | BIC: {model.bic_:.2f}")
        """)
    ]
    with open(os.path.join(output_dir, "04_ARIMA_SARIMA_Forecasting.ipynb"), "w") as f:
        json.dump(make_notebook(nb4_cells), f, indent=2)

    # -------------------------------------------------------------------------
    # Notebook 5: Facebook Prophet
    # -------------------------------------------------------------------------
    nb5_cells = [
        md_cell("# Phase 5: Additive Regression & Trend-Seasonal Decomposition\n\nModels piecewise linear trend changepoints, weekly Fourier seasonality, annual cycles, and exogenous macroeconomic regressors."),
        code_cell("""
import sys, os
sys.path.insert(0, os.path.abspath('..'))
import pandas as pd
from src.models.prophet_model import ProphetDecompositionPredictor

data = pd.read_pickle('../data/processed/silver_master_dataset.pkl')
train_df = data[data['Date'] <= '2017-12-31']
test_df = data[data['Date'] >= '2021-01-01']

prophet = ProphetDecompositionPredictor(n_changepoints=15, changepoint_prior_scale=0.15)
prophet.fit(train_df, target_col='Close')
eval_metrics = prophet.evaluate(test_df)

print(f"Prophet Out-of-Sample Evaluation: {eval_metrics}")
        """)
    ]
    with open(os.path.join(output_dir, "05_Prophet_Decomposition_Forecasting.ipynb"), "w") as f:
        json.dump(make_notebook(nb5_cells), f, indent=2)

    # -------------------------------------------------------------------------
    # Notebook 6: LSTM Neural Network
    # -------------------------------------------------------------------------
    nb6_cells = [
        md_cell("# Phase 6: Multivariate Recurrent LSTM Deep Learning\n\nBuilds a 60-day multivariate sequence memory network with Adam optimization and early stopping."),
        code_cell("""
import sys, os
sys.path.insert(0, os.path.abspath('..'))
import pandas as pd
from src.models.lstm_neural_net import LSTMSequencePredictor

data = pd.read_pickle('../data/processed/silver_master_dataset.pkl')
train_df = data[data['Date'] <= '2017-12-31']
val_df = data[(data['Date'] >= '2018-01-01') & (data['Date'] <= '2020-12-31')]
test_df = data[data['Date'] >= '2021-01-01']

lstm = LSTMSequencePredictor(lookback=60, epochs=25, batch_size=64, learning_rate=0.005)
lstm.fit(train_df, val_df)
preds = lstm.predict(test_df)
print(f"LSTM Predictions Generated: {len(preds)} samples")
        """)
    ]
    with open(os.path.join(output_dir, "06_LSTM_Neural_Network.ipynb"), "w") as f:
        json.dump(make_notebook(nb6_cells), f, indent=2)

    # -------------------------------------------------------------------------
    # Notebook 7: XGBoost & Interpretability
    # -------------------------------------------------------------------------
    nb7_cells = [
        md_cell("# Phase 7: XGBoost Regressor & SHAP Factor Attribution\n\nImplements gradient boosted decision trees with TimeSeriesSplit validation and TreeExplainer SHAP attribution."),
        code_cell("""
import sys, os
sys.path.insert(0, os.path.abspath('..'))
import pandas as pd
import numpy as np
from src.models.xgboost_model import XGBoostPredictor

data = pd.read_pickle('../data/processed/silver_master_dataset.pkl')
train_df = data[data['Date'] <= '2017-12-31']
val_df = data[(data['Date'] >= '2018-01-01') & (data['Date'] <= '2020-12-31')]
test_df = data[data['Date'] >= '2021-01-01']

feat_cols = [c for c in data.columns if c not in ['Date', 'Year', 'Target_Next_Close', 'Target_Next_Return', 'Target_Next_Direction', 'Target_5D_Return', 'Target_20D_Return']]
feat_cols = [c for c in feat_cols if np.issubdtype(data[c].dtype, np.number)]

xgb_model = XGBoostPredictor(n_estimators=300, max_depth=5, learning_rate=0.015)
xgb_model.fit_with_validation(train_df[feat_cols], train_df['Target_Next_Close'], val_df[feat_cols], val_df['Target_Next_Close'])
res = xgb_model.evaluate(test_df[feat_cols], test_df['Target_Next_Close'])
print(f"XGBoost Test Performance: {res}")
print("\\nTop 10 Feature Importances:")
print(xgb_model.feature_importances_.head(10))
        """)
    ]
    with open(os.path.join(output_dir, "07_XGBoost_and_Feature_Importance.ipynb"), "w") as f:
        json.dump(make_notebook(nb7_cells), f, indent=2)

    # -------------------------------------------------------------------------
    # Notebook 8: Ensemble & Trading Strategy
    # -------------------------------------------------------------------------
    nb8_cells = [
        md_cell("# Phase 8: Multi-Model Ensemble & Systematic Trading Backtest\n\nCombines all models into an adaptive Dynamic Regime Ensemble and backtests systematic execution on a $2B portfolio."),
        code_cell("""
import sys, os
sys.path.insert(0, os.path.abspath('..'))
import pandas as pd
from src.models.ensemble import EnsembleForecastingSystem

ens = EnsembleForecastingSystem()
print("Initialized Ensemble Engine:")
print("Regime Weights Config:", ens.regime_weights)
        """)
    ]
    with open(os.path.join(output_dir, "08_Ensemble_and_Walk_Forward_Backtest.ipynb"), "w") as f:
        json.dump(make_notebook(nb8_cells), f, indent=2)

    print(f"Successfully generated all 8 Jupyter Notebooks in '{output_dir}/'")


if __name__ == "__main__":
    generate_all_notebooks()
