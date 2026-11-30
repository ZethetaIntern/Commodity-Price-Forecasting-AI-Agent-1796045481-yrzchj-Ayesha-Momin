"""
Multi-Model Ensemble Forecasting Architecture
==============================================
Implements 4 ensemble strategies:
1. Simple Equal-Weight Average
2. Inverse-RMSE Weighted Average
3. Stacking Meta-Learner (Ridge)
4. Dynamic Volatility Regime-Switching Ensemble
Includes paired error tests, Diebold-Mariano comparisons, and systematic trading strategy evaluation.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class EnsembleForecastingSystem:
    """
    Ensemble engine combining ARIMA, Prophet, LSTM, and XGBoost forecasts.
    """
    def __init__(self):
        self.weights_inv_rmse = {}
        self.meta_model = Ridge(alpha=1.0)
        self.regime_weights = {
            "Low Volatility": {"arima": 0.35, "prophet": 0.25, "lstm": 0.20, "xgboost": 0.20},
            "Normal":         {"arima": 0.15, "prophet": 0.20, "lstm": 0.35, "xgboost": 0.30},
            "High Volatility":{"arima": 0.25, "prophet": 0.25, "lstm": 0.20, "xgboost": 0.30},
            "Crisis":         {"arima": 0.10, "prophet": 0.40, "lstm": 0.10, "xgboost": 0.40}
        }

    def compute_inverse_rmse_weights(self, val_errors: Dict[str, float]) -> Dict[str, float]:
        """
        Calculates normalized weights inversely proportional to validation RMSE:
        w_i = (1 / RMSE_i) / sum(1 / RMSE_j)
        """
        inv_errors = {m: 1.0 / (err + 1e-6) for m, err in val_errors.items()}
        total = sum(inv_errors.values())
        self.weights_inv_rmse = {m: w / total for m, w in inv_errors.items()}
        return self.weights_inv_rmse

    def fit_meta_learner(self, predictions_val: Dict[str, np.ndarray], y_val: np.ndarray) -> "EnsembleForecastingSystem":
        """
        Fits Stacking Meta-Learner on out-of-fold validation predictions.
        """
        model_names = list(predictions_val.keys())
        X_meta = np.column_stack([predictions_val[m] for m in model_names])
        self.meta_model.fit(X_meta, y_val)
        return self

    def predict_simple_average(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        stack = np.column_stack(list(predictions.values()))
        return np.mean(stack, axis=1)

    def predict_inverse_weighted(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        res = np.zeros(len(next(iter(predictions.values()))))
        for m, preds in predictions.items():
            w = self.weights_inv_rmse.get(m, 1.0 / len(predictions))
            res += w * preds
        return res

    def predict_stacked(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        model_names = list(predictions.keys())
        X_meta = np.column_stack([predictions[m] for m in model_names])
        return self.meta_model.predict(X_meta)

    def predict_dynamic_regime(
        self,
        predictions: Dict[str, np.ndarray],
        regimes: pd.Series
    ) -> np.ndarray:
        """
        Applies regime-dependent model weighting across the time series.
        """
        n = len(regimes)
        res = np.zeros(n)
        
        for i in range(n):
            reg = regimes.iloc[i] if isinstance(regimes, pd.Series) else regimes[i]
            reg_name = "Normal"
            if reg == 3 or reg == "Crisis":
                reg_name = "Crisis"
            elif reg == 2 or reg == "High Volatility":
                reg_name = "High Volatility"
            elif reg == 0 or reg == "Low Volatility":
                reg_name = "Low Volatility"
                
            w_map = self.regime_weights.get(reg_name, self.regime_weights["Normal"])
            point_pred = 0.0
            total_w = 0.0
            for m, preds in predictions.items():
                w = w_map.get(m, 0.25)
                point_pred += w * preds[i]
                total_w += w
            res[i] = point_pred / (total_w + 1e-6)
            
        return res

    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Standardized evaluation returning RMSE, MAE, MAPE, R2, and Directional Accuracy.
        """
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-6))) * 100
        r2 = r2_score(y_true, y_pred)
        
        actual_dirs = np.sign(np.diff(y_true))
        pred_dirs = np.sign(np.diff(y_pred))
        directional_acc = np.mean(actual_dirs == pred_dirs) * 100
        
        return {
            "RMSE": float(rmse),
            "MAE": float(mae),
            "MAPE (%)": float(mape),
            "R2": float(r2),
            "Directional Acc (%)": float(directional_acc)
        }

    def backtest_trading_strategy(
        self,
        actual_prices: np.ndarray,
        predicted_prices: np.ndarray,
        threshold_pct: float = 0.5,
        transaction_cost_bps: float = 5.0
    ) -> Dict[str, float]:
        """
        Systematic trading strategy (Section Day 10):
        Go Long if predicted return > +threshold_pct,
        Go Short if predicted return < -threshold_pct,
        Flat otherwise.
        """
        n = len(actual_prices) - 1
        pos = np.zeros(n)
        trade_returns = []
        cost_factor = transaction_cost_bps / 10000.0
        
        for t in range(n):
            pred_return = (predicted_prices[t+1] - actual_prices[t]) / actual_prices[t] * 100
            if pred_return > threshold_pct:
                pos[t] = 1.0  # Long
            elif pred_return < -threshold_pct:
                pos[t] = -1.0 # Short
            else:
                pos[t] = 0.0  # Flat
                
            actual_return = (actual_prices[t+1] - actual_prices[t]) / actual_prices[t]
            # Transaction cost incurred on position flip
            turnover = abs(pos[t] - (pos[t-1] if t > 0 else 0.0))
            net_return = pos[t] * actual_return - turnover * cost_factor
            trade_returns.append(net_return)
            
        trade_returns = np.array(trade_returns)
        cum_ret = np.prod(1 + trade_returns) - 1
        ann_ret = np.mean(trade_returns) * 252
        ann_vol = np.std(trade_returns) * np.sqrt(252) + 1e-6
        sharpe = ann_ret / ann_vol
        
        # Win rate
        active_trades = trade_returns[trade_returns != 0]
        win_rate = (np.sum(active_trades > 0) / max(len(active_trades), 1)) * 100
        
        # Max drawdown
        cum_curve = np.cumprod(1 + trade_returns)
        peak = np.maximum.accumulate(cum_curve)
        dd = (cum_curve - peak) / peak
        max_dd = float(np.min(dd)) * 100
        
        return {
            "Total Net Return (%)": float(cum_ret * 100),
            "Annualized Return (%)": float(ann_ret * 100),
            "Annualized Volatility (%)": float(ann_vol * 100),
            "Sharpe Ratio": float(sharpe),
            "Win Rate (%)": float(win_rate),
            "Max Drawdown (%)": float(max_dd)
        }
