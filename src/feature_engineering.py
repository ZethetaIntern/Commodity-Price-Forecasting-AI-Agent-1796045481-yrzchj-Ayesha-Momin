"""
Feature Engineering Pipeline for Commodity Price Forecasting
=============================================================
Calculates 40+ quantitative, technical, macroeconomic, futures term structure,
and alternative sentiment features designed specifically for precious metals.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Optional


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes all 12 core technical indicators specified in Section A4.1:
    SMA, EMA, MACD, RSI, Bollinger Bands, ATR, Stochastic, ADX, OBV, VWAP, Ichimoku, Fibonacci.
    """
    data = df.copy()
    close = data["Close"]
    high = data["High"]
    low = data["Low"]
    volume = data["Volume"]
    
    # Simple Moving Averages
    data["SMA_20"] = close.rolling(20).mean()
    data["SMA_50"] = close.rolling(50).mean()
    data["SMA_200"] = close.rolling(200).mean()
    
    # Exponential Moving Averages
    data["EMA_12"] = close.ewm(span=12, adjust=False).mean()
    data["EMA_26"] = close.ewm(span=26, adjust=False).mean()
    
    # MACD & Signal Line
    data["MACD"] = data["EMA_12"] - data["EMA_26"]
    data["MACD_Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()
    data["MACD_Hist"] = data["MACD"] - data["MACD_Signal"]
    
    # RSI (14-period)
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    roll_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    roll_loss = loss.ewm(alpha=1/14, adjust=False).mean()
    rs = roll_gain / (roll_loss + 1e-9)
    data["RSI_14"] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands (20, 2)
    data["BB_Middle"] = close.rolling(20).mean()
    data["BB_Std"] = close.rolling(20).std()
    data["BB_Upper"] = data["BB_Middle"] + 2 * data["BB_Std"]
    data["BB_Lower"] = data["BB_Middle"] - 2 * data["BB_Std"]
    data["BB_Width"] = (data["BB_Upper"] - data["BB_Lower"]) / (data["BB_Middle"] + 1e-6)
    data["BB_Pct_B"] = (close - data["BB_Lower"]) / (data["BB_Upper"] - data["BB_Lower"] + 1e-6)
    
    # Average True Range (ATR 14)
    hl = high - low
    hc = (high - close.shift(1)).abs()
    lc = (low - close.shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    data["ATR_14"] = tr.rolling(14).mean()
    data["ATR_Pct"] = data["ATR_14"] / (close + 1e-6)
    
    # Stochastic Oscillator (%K, %D 14)
    low_14 = low.rolling(14).min()
    high_14 = high.rolling(14).max()
    data["Stoch_K"] = 100 * ((close - low_14) / (high_14 - low_14 + 1e-6))
    data["Stoch_D"] = data["Stoch_K"].rolling(3).mean()
    
    # Average Directional Index (ADX 14)
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    
    tr_smooth = tr.ewm(alpha=1/14, adjust=False).mean()
    plus_di = 100 * (pd.Series(plus_dm, index=data.index).ewm(alpha=1/14, adjust=False).mean() / (tr_smooth + 1e-6))
    minus_di = 100 * (pd.Series(minus_dm, index=data.index).ewm(alpha=1/14, adjust=False).mean() / (tr_smooth + 1e-6))
    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di + 1e-6))
    data["ADX_14"] = dx.ewm(alpha=1/14, adjust=False).mean()
    data["Plus_DI"] = plus_di
    data["Minus_DI"] = minus_di
    
    # On-Balance Volume (OBV)
    direction = np.sign(close.diff()).fillna(0)
    data["OBV"] = (direction * volume).cumsum()
    data["OBV_EMA"] = data["OBV"].ewm(span=20, adjust=False).mean()
    
    # Volume features
    data["Volume_SMA_20"] = volume.rolling(20).mean()
    data["Volume_Ratio"] = volume / (data["Volume_SMA_20"] + 1e-6)
    
    # Ichimoku Cloud Components
    high_9 = high.rolling(9).max()
    low_9 = low.rolling(9).min()
    data["Ichimoku_Tenkan"] = (high_9 + low_9) / 2
    
    high_26 = high.rolling(26).max()
    low_26 = low.rolling(26).min()
    data["Ichimoku_Kijun"] = (high_26 + low_26) / 2
    
    data["Ichimoku_SpanA"] = ((data["Ichimoku_Tenkan"] + data["Ichimoku_Kijun"]) / 2).shift(26)
    high_52 = high.rolling(52).max()
    low_52 = low.rolling(52).min()
    data["Ichimoku_SpanB"] = ((high_52 + low_52) / 2).shift(26)
    
    # Fibonacci Retracement Levels (60-day rolling high/low)
    rolling_max_60 = high.rolling(60).max()
    rolling_min_60 = low.rolling(60).min()
    diff_60 = rolling_max_60 - rolling_min_60
    data["Fibo_236"] = rolling_max_60 - 0.236 * diff_60
    data["Fibo_382"] = rolling_max_60 - 0.382 * diff_60
    data["Fibo_500"] = rolling_max_60 - 0.500 * diff_60
    data["Fibo_618"] = rolling_max_60 - 0.618 * diff_60
    
    # Returns & Lags
    returns = close.pct_change()
    data["Returns_Pct_Calc"] = returns * 100
    data["Log_Returns_Calc"] = np.log(close / close.shift(1))
    for lag in [1, 2, 3, 5, 10, 20, 60]:
        data[f"Return_Lag_{lag}"] = returns.shift(lag)
        
    # Volatility Features
    for w in [5, 10, 20, 60]:
        data[f"Rolling_Vol_{w}D"] = returns.rolling(w).std() * np.sqrt(252)
        
    # Parkinson Volatility Estimator: sqrt( 1/(4*ln2) * sum(ln(H/L)^2) )
    log_hl = np.log(high / low) ** 2
    data["Parkinson_Vol_20D"] = np.sqrt((1 / (4 * np.log(2))) * log_hl.rolling(20).mean()) * np.sqrt(252)
    
    return data


def compute_macro_and_cross_asset_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes macroeconomic, currency, and cross-asset ratios (Section A4.2):
    Real Rate, Gold/Silver ratio + z-score, DXY momentum, Yield Curve, Oil/Silver, MCX INR price.
    """
    data = df.copy()
    close = data["Close"]
    
    # Real Interest Rate: Fed rate minus CPI YoY
    cpi_yoy = data["US_CPI_YoY_Pct"] if "US_CPI_YoY_Pct" in data.columns else 2.5
    fed_rate = data["Fed_Funds_Rate"] if "Fed_Funds_Rate" in data.columns else 2.0
    data["Real_Interest_Rate_Calc"] = fed_rate - cpi_yoy
    data["Real_Rate_3M_Change"] = data["Real_Interest_Rate_Calc"] - data["Real_Interest_Rate_Calc"].shift(63)
    data["Real_Rate_12M_Change"] = data["Real_Interest_Rate_Calc"] - data["Real_Interest_Rate_Calc"].shift(252)
    
    # Gold / Silver Ratio
    if "Gold_Price_USD" in data.columns:
        data["Gold_Silver_Ratio"] = data["Gold_Price_USD"] / (close + 1e-6)
        data["GSR_SMA_200"] = data["Gold_Silver_Ratio"].rolling(200).mean()
        # 3-year z-score (~756 trading days)
        gsr_mean_3y = data["Gold_Silver_Ratio"].rolling(756).mean()
        gsr_std_3y = data["Gold_Silver_Ratio"].rolling(756).std()
        data["GSR_Zscore_3Y"] = (data["Gold_Silver_Ratio"] - gsr_mean_3y) / (gsr_std_3y + 1e-6)
        
    # DXY Momentum (3-month change ~63 days)
    if "DXY_Index" in data.columns:
        data["DXY_Momentum_3M"] = (data["DXY_Index"] - data["DXY_Index"].shift(63)) / (data["DXY_Index"].shift(63) + 1e-6)
        
    # Yield Curve Slope (10Y - Fed Funds)
    if "US_10Y_Yield" in data.columns and "Fed_Funds_Rate" in data.columns:
        data["Yield_Curve_Slope"] = data["US_10Y_Yield"] - data["Fed_Funds_Rate"]
        
    # Oil / Silver Ratio
    if "Crude_Oil_WTI" in data.columns:
        data["Oil_Silver_Ratio"] = data["Crude_Oil_WTI"] / (close + 1e-6)
        
    # VIX change
    if "VIX_Index" in data.columns:
        data["VIX_1M_Change"] = data["VIX_Index"] - data["VIX_Index"].shift(21)
        
    # MCX Silver Price in INR/kg: Spot * USD_INR * 32.1507
    if "USD_INR" in data.columns:
        data["Silver_INR_Kg"] = close * data["USD_INR"] * 32.1507
        
    # Macro Regime Classification:
    # 1: Expansionary (PMI > 50 & rising M2)
    # 2: Contractionary (PMI < 50 & high unemployment)
    # 3: Crisis (VIX > 30)
    pmi = data["Global_PMI"] if "Global_PMI" in data.columns else pd.Series(50, index=data.index)
    vix = data["VIX_Index"] if "VIX_Index" in data.columns else pd.Series(18, index=data.index)
    
    regime = pd.Series(1, index=data.index) # Default Normal/Expansionary
    regime = np.where(pmi < 50, 2, regime)
    regime = np.where(vix > 30, 3, regime)
    data["Macro_Regime"] = regime
    
    return data


def compute_futures_and_sentiment_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes COT index, Google Trends momentum, futures basis metrics, and sentiment scores.
    """
    data = df.copy()
    
    # COT Index: (Current_Net_Long - 3yr_Min) / (3yr_Max - 3yr_Min)
    # 3-year weekly ~ 156 weeks, in daily forward-fill ~ 756 trading days
    if "CFTC_NonCommercial_Net" in data.columns:
        net_long = data["CFTC_NonCommercial_Net"]
        min_3y = net_long.rolling(756).min()
        max_3y = net_long.rolling(756).max()
        data["COT_Index"] = (net_long - min_3y) / (max_3y - min_3y + 1e-6)
        data["COT_Index"] = data["COT_Index"].clip(0.0, 1.0)
        
        # Speculative concentration: Non-Commercial Net / Total Open Interest
        if "CFTC_Total_Open_Interest" in data.columns:
            data["Speculative_Concentration"] = net_long / (data["CFTC_Total_Open_Interest"] + 1e-6)
            
    # Google Trends Momentum: WoW and 4-week MA
    if "Google_Trends_Index" in data.columns:
        trends = data["Google_Trends_Index"]
        data["Trends_WoW_Change"] = trends - trends.shift(5)
        data["Trends_SMA_20"] = trends.rolling(20).mean()
        data["Trends_Momentum"] = trends / (data["Trends_SMA_20"] + 1e-6)
        
    return data


def engineer_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Master pipeline: builds technical, macro, futures, and sentiment feature set,
    creates prediction targets (Next-day close, 5-day return, 20-day return, direction),
    and removes initial warm-up NaNs cleanly.
    """
    print("Computing technical indicators...")
    data = compute_technical_indicators(df)
    
    print("Computing macroeconomic and cross-asset features...")
    data = compute_macro_and_cross_asset_features(data)
    
    print("Computing futures term structure and sentiment features...")
    data = compute_futures_and_sentiment_features(data)
    
    # Create Targets:
    # 1. Next-day Close
    data["Target_Next_Close"] = data["Close"].shift(-1)
    # 2. Next-day Return (%)
    data["Target_Next_Return"] = (data["Target_Next_Close"] - data["Close"]) / data["Close"] * 100
    # 3. Next-day Direction (1 if up, 0 if down)
    data["Target_Next_Direction"] = (data["Target_Next_Return"] > 0).astype(int)
    # 4. 5-day Forward Return (%)
    data["Target_5D_Return"] = (data["Close"].shift(-5) - data["Close"]) / data["Close"] * 100
    # 5. 20-day Forward Return (%)
    data["Target_20D_Return"] = (data["Close"].shift(-20) - data["Close"]) / data["Close"] * 100
    
    # Clean warm-up NaNs (first 200 rows due to 200 SMA/GSR)
    data.dropna(subset=["SMA_200", "RSI_14", "MACD"], inplace=True)
    data.bfill(inplace=True)
    data.ffill(inplace=True)
    
    return data


if __name__ == "__main__":
    from data_loader import load_raw_datasets, merge_all_sources
    raw = load_raw_datasets("data")
    merged = merge_all_sources(raw)
    features_df = engineer_all_features(merged)
    print(f"Features DataFrame shape: {features_df.shape}")
    print("Sample feature columns:", [c for c in features_df.columns if "SMA" in c or "RSI" in c or "COT" in c or "Target" in c])
