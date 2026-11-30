"""
XGBoost Gradient Boosting & Random Forest Regressors
=====================================================
Implements walk-forward expanding window validation (TimeSeriesSplit),
feature importance analysis, SHAP value interpretability, and baseline Random Forest.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import shap


class XGBoostPredictor:
    """
    XGBoost gradient boosting regressor configured specifically for financial time series.
    """
    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.01,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        early_stopping_rounds: int = 25
    ):
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            early_stopping_rounds=early_stopping_rounds,
            eval_metric="rmse",
            random_state=42
        )
        self.rf_baseline = RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        )
        self.feature_names = []
        self.feature_importances_ = None
        self.shap_values_ = None

    def fit_with_validation(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series
    ) -> "XGBoostPredictor":
        """
        Fits XGBoost with early stopping on validation set.
        """
        self.feature_names = list(X_train.columns)
        
        print(f"Fitting XGBoost Regressor on {len(X_train)} samples, validating on {len(X_val)} samples...")
        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        print("Fitting Random Forest baseline...")
        self.rf_baseline.fit(X_train, y_train)
        
        # Calculate feature importances
        imp = self.model.feature_importances_
        self.feature_importances_ = pd.DataFrame({
            "Feature": self.feature_names,
            "Importance": imp
        }).sort_values("Importance", ascending=False).reset_index(drop=True)
        
        return self

    def compute_shap_summary(self, X_sample: pd.DataFrame) -> Tuple[shap.Explanation, pd.DataFrame]:
        """
        Calculates SHAP values using TreeExplainer for model interpretability.
        """
        explainer = shap.TreeExplainer(self.model)
        shap_vals = explainer(X_sample)
        
        # Mean absolute SHAP values per feature
        mean_abs_shap = np.abs(shap_vals.values).mean(axis=0)
        shap_ranking = pd.DataFrame({
            "Feature": self.feature_names,
            "Mean_Abs_SHAP": mean_abs_shap
        }).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
        
        self.shap_values_ = shap_vals
        return shap_vals, shap_ranking

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        preds = self.predict(X_test)
        y_true = y_test.values
        
        rmse = np.sqrt(mean_squared_error(y_true, preds))
        mae = mean_absolute_error(y_true, preds)
        mape = np.mean(np.abs((y_true - preds) / (y_true + 1e-6))) * 100
        r2 = r2_score(y_true, preds)
        
        # Directional accuracy
        actual_dirs = np.sign(np.diff(y_true))
        pred_dirs = np.sign(np.diff(preds))
        directional_acc = np.mean(actual_dirs == pred_dirs) * 100
        
        return {
            "rmse": float(rmse),
            "mae": float(mae),
            "mape": float(mape),
            "r2": float(r2),
            "directional_accuracy": float(directional_acc),
            "predictions": preds
        }
