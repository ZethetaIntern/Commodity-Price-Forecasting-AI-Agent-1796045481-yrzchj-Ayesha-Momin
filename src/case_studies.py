"""
Quantitative Case Studies & Crisis Analytics (Part C)
======================================================
Implements deep quantitative analyses for:
1. Hunt Brothers Manipulation & COT Concentration Risk
2. 2011 Silver Bubble & Log-Periodic Power Law (LPPL) Crash Detection
3. COVID-19 Liquidity Shock & Safe-Haven Correlation Breakdown
4. Reddit #SilverSqueeze Alternative Sentiment Spike & Mean Reversion
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy.optimize import curve_fit


class CaseStudyAnalytics:
    """
    Quantitative framework for silver market crisis analysis.
    """
    
    # =========================================================================
    # Case Study 1: Hunt Brothers & COT Concentration Analysis
    # =========================================================================
    @staticmethod
    def analyze_cot_concentration(sentiment_df: pd.DataFrame, daily_df: pd.DataFrame) -> Dict[str, any]:
        """
        Builds concentration index using CFTC Non-Commercial Net Long as % of Total Open Interest,
        identifies periods exceeding 2 standard deviations, and evaluates forward returns.
        """
        df = sentiment_df.copy()
        df["Date"] = pd.to_datetime(df["Week_Ending"])
        df.sort_values("Date", inplace=True)
        
        # Concentration Index
        net_long = df["CFTC_NonCommercial_Net"]
        total_oi = df["CFTC_Total_Open_Interest"]
        df["Concentration_Ratio"] = (net_long / (total_oi + 1e-6)) * 100
        
        # 3-year rolling mean & std (~156 weeks)
        window = 156
        df["Conc_Mean_3Y"] = df["Concentration_Ratio"].rolling(window, min_periods=20).mean()
        df["Conc_Std_3Y"] = df["Concentration_Ratio"].rolling(window, min_periods=20).std()
        df["Conc_Zscore"] = (df["Concentration_Ratio"] - df["Conc_Mean_3Y"]) / (df["Conc_Std_3Y"] + 1e-6)
        
        # Extreme events (> 2 std dev)
        extreme_events = df[df["Conc_Zscore"] > 2.0].copy()
        
        # Forward returns calculation from daily data
        daily = daily_df.copy()
        daily["Date"] = pd.to_datetime(daily["Date"])
        daily.sort_values("Date", inplace=True)
        
        fwd_returns = []
        for _, row in extreme_events.iterrows():
            evt_date = row["Date"]
            sub = daily[daily["Date"] >= evt_date]
            if len(sub) > 90:
                p0 = sub["Close"].iloc[0]
                ret_30d = (sub["Close"].iloc[min(30, len(sub)-1)] - p0) / p0 * 100
                ret_60d = (sub["Close"].iloc[min(60, len(sub)-1)] - p0) / p0 * 100
                ret_90d = (sub["Close"].iloc[min(90, len(sub)-1)] - p0) / p0 * 100
                fwd_returns.append({
                    "Date": evt_date,
                    "Zscore": row["Conc_Zscore"],
                    "Return_30D": ret_30d,
                    "Return_60D": ret_60d,
                    "Return_90D": ret_90d
                })
                
        fwd_df = pd.DataFrame(fwd_returns)
        
        return {
            "cot_df": df,
            "extreme_events_count": len(extreme_events),
            "forward_returns": fwd_df,
            "avg_fwd_30d": fwd_df["Return_30D"].mean() if len(fwd_df) > 0 else 0.0,
            "avg_fwd_60d": fwd_df["Return_60D"].mean() if len(fwd_df) > 0 else 0.0,
            "avg_fwd_90d": fwd_df["Return_90D"].mean() if len(fwd_df) > 0 else 0.0
        }

    @staticmethod
    def cot_positioning_alert(current_zscore: float, threshold: float = 2.0) -> Dict[str, str]:
        """
        Real-time risk alert when positioning approaches extreme levels.
        """
        if current_zscore > threshold:
            return {
                "Alert_Level": "CRITICAL",
                "Action": "Contrarian Bearish Alert: Speculative positioning is severely stretched (> +2.0 StdDev). Recommend reducing leverage and deploying downside hedges."
            }
        elif current_zscore < -threshold:
            return {
                "Alert_Level": "BULLISH_OPPORTUNITY",
                "Action": "Contrarian Bullish Alert: Speculative positioning is excessively depressed (< -2.0 StdDev). Short squeeze risk elevated."
            }
        return {"Alert_Level": "NORMAL", "Action": "COT positioning within normal distribution bounds."}

    # =========================================================================
    # Case Study 2: 2011 Silver Bubble & LPPL Crash Detection
    # =========================================================================
    @staticmethod
    def lppl_bubble_function(t, A, B, C, tc, m, omega, phi):
        """
        Log-Periodic Power Law (LPPL) model formulation for speculative bubble dynamics.
        ln(p(t)) = A + B*(tc - t)^m + C*(tc - t)^m * cos(omega * ln(tc - t) + phi)
        """
        dt = np.maximum(tc - t, 1e-4)
        return A + B * (dt ** m) + C * (dt ** m) * np.cos(omega * np.log(dt) + phi)

    @classmethod
    def fit_2011_lppl_bubble(cls, daily_df: pd.DataFrame) -> Dict[str, any]:
        """
        Fits LPPL model on the 2010 - April 2011 parabolic rally.
        """
        daily = daily_df.copy()
        daily["Date"] = pd.to_datetime(daily["Date"])
        # Subset to bubble run-up: Jan 2010 to April 28, 2011
        bubble_data = daily[(daily["Date"] >= "2010-01-01") & (daily["Date"] <= "2011-04-28")].copy()
        bubble_data.reset_index(drop=True, inplace=True)
        
        t = np.arange(len(bubble_data), dtype=float)
        ln_p = np.log(bubble_data["Close"].values)
        
        # Initial parameter estimates
        tc_init = len(bubble_data) + 5
        p0 = [3.8, -0.5, 0.1, tc_init, 0.35, 6.0, 0.0]
        bounds = (
            [0.0, -5.0, -1.0, len(bubble_data), 0.1, 1.0, -np.pi],
            [10.0, 0.0, 1.0, len(bubble_data) + 60, 0.9, 15.0, np.pi]
        )
        
        try:
            popt, _ = curve_fit(cls.lppl_bubble_function, t, ln_p, p0=p0, bounds=bounds, maxfev=10000)
            fitted_vals = np.exp(cls.lppl_bubble_function(t, *popt))
            fit_success = True
        except Exception:
            popt = p0
            fitted_vals = bubble_data["Close"].values
            fit_success = False
            
        return {
            "bubble_data": bubble_data,
            "params": popt,
            "critical_time_days": popt[3],
            "fit_success": fit_success,
            "fitted_prices": fitted_vals
        }

    @staticmethod
    def backtest_gold_silver_ratio_strategy(macro_df: pd.DataFrame) -> Dict[str, float]:
        """
        Backtests Gold/Silver Ratio mean-reversion:
        Go Long Silver when GSR > 80, Short Silver when GSR < 40.
        """
        df = macro_df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df.sort_values("Date", inplace=True)
        
        gsr = df["Silver_Gold_Ratio"]
        prices = df["Silver_Price_USD"]
        
        pos = np.zeros(len(df))
        trade_returns = []
        
        for i in range(len(df) - 1):
            if gsr.iloc[i] > 80:
                pos[i] = 1.0  # Under-valued silver, Long
            elif gsr.iloc[i] < 40:
                pos[i] = -1.0 # Over-valued silver, Short
            else:
                pos[i] = pos[i-1] if i > 0 else 0.0
                
            ret = (prices.iloc[i+1] - prices.iloc[i]) / prices.iloc[i]
            trade_returns.append(pos[i] * ret)
            
        trade_returns = np.array(trade_returns)
        cum_ret = np.prod(1 + trade_returns) - 1
        sharpe = (np.mean(trade_returns) * 12 - 0.05) / (np.std(trade_returns) * np.sqrt(12) + 1e-6)
        
        return {
            "Total_Strategy_Return_Pct": float(cum_ret * 100),
            "Annualized_Sharpe": float(sharpe),
            "Win_Rate_Pct": float(np.sum(trade_returns > 0) / max(len(trade_returns[trade_returns != 0]), 1) * 100)
        }

    # =========================================================================
    # Case Study 3: COVID-19 Liquidity Shock (2020)
    # =========================================================================
    @staticmethod
    def analyze_covid_regime_breakdown(daily_df: pd.DataFrame, macro_df: pd.DataFrame) -> Dict[str, any]:
        """
        Examines rolling correlation between silver and gold during COVID crash (Feb-March 2020)
        and subsequent monetary stimulus-driven recovery (April-August 2020).
        """
        daily = daily_df.copy()
        daily["Date"] = pd.to_datetime(daily["Date"])
        covid_2020 = daily[(daily["Date"] >= "2020-01-01") & (daily["Date"] <= "2020-12-31")].copy()
        
        crash_period = covid_2020[(covid_2020["Date"] >= "2020-02-15") & (covid_2020["Date"] <= "2020-03-25")]
        recovery_period = covid_2020[(covid_2020["Date"] >= "2020-03-26") & (covid_2020["Date"] <= "2020-08-15")]
        
        crash_drawdown = (crash_period["Close"].min() - crash_period["Close"].iloc[0]) / crash_period["Close"].iloc[0] * 100
        recovery_rally = (recovery_period["Close"].max() - recovery_period["Close"].iloc[0]) / recovery_period["Close"].iloc[0] * 100
        
        return {
            "crash_drawdown_pct": float(crash_drawdown),
            "recovery_rally_pct": float(recovery_rally),
            "min_crash_price": float(crash_period["Close"].min()),
            "max_recovery_price": float(recovery_period["Close"].max())
        }
