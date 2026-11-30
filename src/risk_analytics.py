"""
Volatility Modelling, Risk Analytics & Regime Detection
========================================================
Implements GARCH(1,1) conditional volatility, VaR (95%/99%), CVaR (Expected Shortfall),
Maximum Drawdown & Duration, Sharpe/Sortino/Calmar ratios, Skewness, Kurtosis,
Beta to Gold, and multi-state Regime Detection.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
from scipy.optimize import minimize
from scipy.stats import norm, skew, kurtosis
from sklearn.mixture import GaussianMixture


class GARCH11Estimator:
    """
    Standard GARCH(1,1) conditional volatility model:
    sigma_t^2 = omega + alpha * e_{t-1}^2 + beta * sigma_{t-1}^2
    """
    def __init__(self):
        self.omega = 1e-4
        self.alpha = 0.10
        self.beta = 0.85
        self.fitted_ = False
        self.conditional_vol = None

    def fit(self, returns: np.ndarray) -> "GARCH11Estimator":
        """
        Fits GARCH(1,1) via Maximum Likelihood Estimation (Normal / quasi-MLE).
        """
        r = returns - np.mean(returns)
        var_init = np.var(r)
        n = len(r)

        def neg_log_likelihood(params):
            omega, alpha, beta = params
            if omega <= 0 or alpha < 0 or beta < 0 or (alpha + beta) >= 1.0:
                return 1e10
            sigma2 = np.zeros(n)
            sigma2[0] = var_init
            for t in range(1, n):
                sigma2[t] = omega + alpha * (r[t-1] ** 2) + beta * sigma2[t-1]
            # Avoid numerical log of zero
            sigma2 = np.maximum(sigma2, 1e-8)
            ll = -0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + (r ** 2) / sigma2)
            return -ll

        res = minimize(
            neg_log_likelihood,
            [var_init * 0.05, 0.08, 0.88],
            bounds=[(1e-6, 1.0), (0.001, 0.5), (0.4, 0.98)],
            method="L-BFGS-B"
        )
        
        self.omega, self.alpha, self.beta = res.x
        
        # Compute fitted conditional variance
        sigma2 = np.zeros(n)
        sigma2[0] = var_init
        for t in range(1, n):
            sigma2[t] = self.omega + self.alpha * (r[t-1] ** 2) + self.beta * sigma2[t-1]
            
        self.conditional_vol = np.sqrt(sigma2)
        self.fitted_ = True
        return self

    def forecast_volatility_annualized(self, horizon: int = 30) -> float:
        """
        Forecasts average annualized conditional volatility over forward horizon.
        """
        if not self.fitted_ or self.conditional_vol is None:
            return 30.0
            
        last_sig2 = self.conditional_vol[-1] ** 2
        uncond_var = self.omega / (1.0 - (self.alpha + self.beta) + 1e-6)
        
        future_vars = []
        sig2 = last_sig2
        persistence = self.alpha + self.beta
        
        for h in range(1, horizon + 1):
            sig2_h = uncond_var + (persistence ** h) * (last_sig2 - uncond_var)
            future_vars.append(sig2_h)
            
        avg_var = np.mean(future_vars)
        ann_vol = np.sqrt(avg_var) * np.sqrt(252) * 100
        return float(ann_vol)


class CommodityRiskAnalytics:
    """
    Computes comprehensive portfolio and commodity risk metrics.
    """
    @staticmethod
    def calculate_drawdown_series(prices: pd.Series) -> Tuple[pd.Series, pd.Series, float, int]:
        """
        Computes Drawdown series, Running Max, Max Drawdown (%), and Max Duration (days).
        """
        running_max = prices.cummax()
        drawdown = (prices - running_max) / running_max
        max_dd = float(drawdown.min()) * 100
        
        # Duration calculation
        is_dd = drawdown < 0
        dd_runs = (~is_dd).cumsum()
        duration_series = is_dd.groupby(dd_runs).cumsum()
        max_duration = int(duration_series.max()) if len(duration_series) > 0 else 0
        
        return drawdown, running_max, max_dd, max_duration

    @staticmethod
    def calculate_var_cvar(returns: np.ndarray, confidence: float = 0.95) -> Dict[str, float]:
        """
        Calculates Historical and Parametric VaR and Conditional VaR (CVaR).
        """
        clean_ret = returns[~np.isnan(returns)]
        if len(clean_ret) == 0:
            return {"Historical_VaR": 0.0, "Parametric_VaR": 0.0, "CVaR": 0.0}
            
        alpha = 1.0 - confidence
        h_var = -float(np.percentile(clean_ret, alpha * 100))
        losses_beyond = clean_ret[clean_ret <= -h_var]
        cvar = -float(np.mean(losses_beyond)) if len(losses_beyond) > 0 else h_var
        
        mu = np.mean(clean_ret)
        sigma = np.std(clean_ret)
        z = norm.ppf(confidence)
        p_var = -(mu - z * sigma)
        
        return {
            "Historical_VaR": h_var * 100,
            "Parametric_VaR": p_var * 100,
            "CVaR": cvar * 100
        }

    @staticmethod
    def calculate_risk_adjusted_ratios(
        returns: np.ndarray,
        risk_free_rate_ann: float = 0.05
    ) -> Dict[str, float]:
        """
        Computes Sharpe, Sortino, Calmar, Skewness, and Kurtosis.
        """
        clean_ret = returns[~np.isnan(returns)]
        rf_daily = risk_free_rate_ann / 252.0
        excess_ret = clean_ret - rf_daily
        
        ann_mean = np.mean(clean_ret) * 252.0
        ann_vol = np.std(clean_ret) * np.sqrt(252.0)
        sharpe = (ann_mean - risk_free_rate_ann) / (ann_vol + 1e-6)
        
        # Sortino (downside deviation only)
        downside = clean_ret[clean_ret < 0]
        downside_std = np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0) if len(downside) > 0 else 1e-6
        sortino = (ann_mean - risk_free_rate_ann) / downside_std
        
        # Cum return for Calmar
        cum_ret = np.prod(1.0 + clean_ret) - 1.0
        prices = np.cumprod(1.0 + clean_ret)
        mdd = abs(np.min((prices - np.maximum.accumulate(prices)) / np.maximum.accumulate(prices)))
        calmar = ann_mean / (mdd + 1e-6)
        
        return {
            "Sharpe_Ratio": float(sharpe),
            "Sortino_Ratio": float(sortino),
            "Calmar_Ratio": float(calmar),
            "Skewness": float(skew(clean_ret)),
            "Kurtosis": float(kurtosis(clean_ret))
        }

    @staticmethod
    def calculate_rolling_beta(
        silver_ret: pd.Series,
        gold_ret: pd.Series,
        window: int = 60
    ) -> pd.Series:
        """
        Calculates rolling 60-day Beta of Silver to Gold: Cov(Ag, Au) / Var(Au)
        """
        cov = silver_ret.rolling(window).cov(gold_ret)
        var_gold = gold_ret.rolling(window).var()
        beta = cov / (var_gold + 1e-6)
        return beta


class MarketRegimeDetector:
    """
    Identifies market regimes:
    0: Low Volatility / Consolidation
    1: Normal / Expansionary
    2: High Volatility
    3: Crisis / Liquidity Shock
    """
    def __init__(self):
        self.gmm = GaussianMixture(n_components=3, random_state=42)

    def fit_predict_volatility_regimes(self, returns: pd.Series) -> pd.Series:
        vol_20d = returns.rolling(20).std() * np.sqrt(252)
        q25 = vol_20d.quantile(0.25)
        q75 = vol_20d.quantile(0.75)
        q90 = vol_20d.quantile(0.90)
        
        regimes = pd.Series("Normal", index=returns.index)
        regimes[vol_20d <= q25] = "Low Volatility"
        regimes[vol_20d > q75] = "High Volatility"
        regimes[vol_20d > q90] = "Crisis"
        return regimes
