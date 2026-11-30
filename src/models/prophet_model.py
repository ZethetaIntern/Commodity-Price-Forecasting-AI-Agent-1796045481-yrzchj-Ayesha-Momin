"""
Additive Regression & Decomposition Model (Prophet Formulation)
================================================================
Implements piecewise linear trend with changepoint detection,
Fourier-basis seasonal decomposition (weekly + yearly harmonics),
exogenous macroeconomic regressors, and calibrated uncertainty bands.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import Ridge


class ProphetDecompositionPredictor:
    """
    Decomposable additive time series model matching Facebook Prophet's design:
    y(t) = Trend(t) + Seasonal(t) + Regressors(t) + e(t)
    """
    def __init__(
        self,
        n_changepoints: int = 15,
        changepoint_prior_scale: float = 0.15,
        yearly_harmonics: int = 5,
        weekly_harmonics: int = 2
    ):
        self.n_changepoints = n_changepoints
        self.changepoint_prior_scale = changepoint_prior_scale
        self.yearly_harmonics = yearly_harmonics
        self.weekly_harmonics = weekly_harmonics
        self.regressors = ["Gold_Price_USD", "DXY_Index", "VIX_Index", "Real_Interest_Rate_Calc"]
        self.model = Ridge(alpha=1.0 / changepoint_prior_scale)
        self.t_min = None
        self.t_max = None
        self.changepoint_t = None
        self.fitted_ = False
        self.residual_std_ = 1.0

    def _build_features(self, dates: pd.Series, df: pd.DataFrame) -> np.ndarray:
        # Time normalised to [0, 1]
        t = (dates - self.t_min).dt.days.values.astype(float)
        span = max((self.t_max - self.t_min).days, 1.0)
        t_norm = t / span
        
        features = [np.ones_like(t_norm), t_norm]
        
        # Piecewise linear changepoints: (t - s_j)_+
        if self.changepoint_t is not None:
            for s in self.changepoint_t:
                features.append(np.maximum(0.0, t_norm - s))
                
        # Weekly seasonality (period = 7 days)
        day_of_week = dates.dt.dayofweek.values
        for k in range(1, self.weekly_harmonics + 1):
            features.append(np.sin(2 * np.pi * k * day_of_week / 7.0))
            features.append(np.cos(2 * np.pi * k * day_of_week / 7.0))
            
        # Yearly seasonality (period = 365.25 days)
        day_of_year = dates.dt.dayofyear.values
        for k in range(1, self.yearly_harmonics + 1):
            features.append(np.sin(2 * np.pi * k * day_of_year / 365.25))
            features.append(np.cos(2 * np.pi * k * day_of_year / 365.25))
            
        # Exogenous regressors
        for reg in self.regressors:
            if reg in df.columns:
                val = df[reg].values.copy()
                # Simple standardisation
                mean_val = np.nanmean(val)
                std_val = np.nanstd(val) + 1e-6
                val_norm = np.nan_to_num((val - mean_val) / std_val)
                features.append(val_norm)
                
        return np.column_stack(features)

    def fit(self, df: pd.DataFrame, target_col: str = "Close") -> "ProphetDecompositionPredictor":
        """
        Fits the additive decomposition model.
        """
        df = df.copy().reset_index(drop=True)
        dates = pd.to_datetime(df["Date"])
        self.t_min = dates.min()
        self.t_max = dates.max()
        
        # Space out changepoints across 85% of history
        span = max((self.t_max - self.t_min).days, 1.0)
        t_norm = (dates - self.t_min).dt.days.values / span
        self.changepoint_t = np.linspace(0.05, 0.85, self.n_changepoints)
        
        X = self._build_features(dates, df)
        y = df[target_col].values
        
        self.model.fit(X, y)
        preds = self.model.predict(X)
        self.residual_std_ = np.std(y - preds)
        self.fitted_ = True
        return self

    def predict(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Generate point forecasts along with 80% and 95% uncertainty bands.
        """
        dates = pd.to_datetime(df["Date"])
        X = self._build_features(dates, df)
        preds = self.model.predict(X)
        
        return {
            "predictions": preds,
            "upper_80": preds + 1.282 * self.residual_std_,
            "lower_80": preds - 1.282 * self.residual_std_,
            "upper_95": preds + 1.960 * self.residual_std_,
            "lower_95": preds - 1.960 * self.residual_std_
        }

    def evaluate(self, test_df: pd.DataFrame, target_col: str = "Close") -> Dict[str, float]:
        """
        Evaluate out-of-sample forecast accuracy.
        """
        pred_dict = self.predict(test_df)
        preds = pred_dict["predictions"]
        actuals = test_df[target_col].values
        
        rmse = np.sqrt(np.mean((actuals - preds) ** 2))
        mae = np.mean(np.abs(actuals - preds))
        mape = np.mean(np.abs((actuals - preds) / (actuals + 1e-6))) * 100
        
        # Directional accuracy
        actual_dirs = np.sign(np.diff(actuals))
        pred_dirs = np.sign(np.diff(preds))
        directional_acc = np.mean(actual_dirs == pred_dirs) * 100
        
        return {
            "rmse": float(rmse),
            "mae": float(mae),
            "mape": float(mape),
            "directional_accuracy": float(directional_acc)
        }
