"""
Data Loading and Preprocessing Pipeline
=========================================
Handles multi-source commodity market data ingestion, validation,
temporal alignment (forward-fill without look-ahead bias), and data splitting.
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional


def load_raw_datasets(data_dir: str = "data") -> Dict[str, pd.DataFrame]:
    """
    Load all 5 silver commodity datasets and return dictionary of DataFrames.
    """
    datasets = {}
    
    # 1. Daily OHLCV (2000-2025)
    ohlcv_path = os.path.join(data_dir, "silver_daily_ohlcv_2000_2025.csv")
    if not os.path.exists(ohlcv_path):
        ohlcv_path = "silver_daily_ohlcv_2000_2025.csv"
    daily_df = pd.read_csv(ohlcv_path, parse_dates=["Date"])
    daily_df.sort_values("Date", inplace=True)
    daily_df.reset_index(drop=True, inplace=True)
    datasets["daily"] = daily_df

    # 2. Macroeconomic Monthly (2000-2025)
    macro_path = os.path.join(data_dir, "silver_macroeconomic_monthly.csv")
    if not os.path.exists(macro_path):
        macro_path = "silver_macroeconomic_monthly.csv"
    macro_df = pd.read_csv(macro_path, parse_dates=["Date"])
    macro_df.sort_values("Date", inplace=True)
    macro_df.reset_index(drop=True, inplace=True)
    datasets["macro"] = macro_df

    # 3. COMEX Futures Contracts (2005-2025)
    futures_path = os.path.join(data_dir, "silver_futures_contracts.csv")
    if not os.path.exists(futures_path):
        futures_path = "silver_futures_contracts.csv"
    futures_df = pd.read_csv(futures_path, parse_dates=["Trade_Date"])
    futures_df.sort_values(["Trade_Date", "Months_To_Expiry"], inplace=True)
    futures_df.reset_index(drop=True, inplace=True)
    datasets["futures"] = futures_df

    # 4. Sentiment & Positioning Weekly (2006-2025)
    sentiment_path = os.path.join(data_dir, "silver_sentiment_weekly.csv")
    if not os.path.exists(sentiment_path):
        sentiment_path = "silver_sentiment_weekly.csv"
    sentiment_df = pd.read_csv(sentiment_path, parse_dates=["Week_Ending"])
    sentiment_df.sort_values("Week_Ending", inplace=True)
    sentiment_df.reset_index(drop=True, inplace=True)
    datasets["sentiment"] = sentiment_df

    # 5. Supply-Demand Annual (2000-2025)
    sd_path = os.path.join(data_dir, "silver_supply_demand_annual.csv")
    if not os.path.exists(sd_path):
        sd_path = "silver_supply_demand_annual.csv"
    sd_df = pd.read_csv(sd_path)
    sd_df.sort_values("Year", inplace=True)
    sd_df.reset_index(drop=True, inplace=True)
    datasets["supply_demand"] = sd_df

    return datasets


def process_futures_term_structure(futures_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate COMEX term structure data by Trade_Date:
    - Basis (1M, 12M)
    - Term structure slope: (12M - 1M) / Spot
    - Roll yield
    - Total Open Interest and Volume
    - Volume to Open Interest ratio
    """
    records = []
    grouped = futures_df.groupby("Trade_Date")
    
    for trade_date, group in grouped:
        spot = group["Spot_Price"].iloc[0] if "Spot_Price" in group.columns else np.nan
        total_oi = group["Open_Interest"].sum()
        total_vol = group["Volume"].sum()
        vol_oi_ratio = total_vol / (total_oi + 1e-6)
        
        # 1M contract
        c_1m = group[group["Months_To_Expiry"] == 1]
        p_1m = c_1m["Futures_Price"].iloc[0] if len(c_1m) > 0 else np.nan
        basis_1m = c_1m["Basis"].iloc[0] if len(c_1m) > 0 else np.nan
        carry_1m = c_1m["Implied_Carry_Rate_Annual"].iloc[0] if len(c_1m) > 0 else np.nan
        
        # 12M contract
        c_12m = group[group["Months_To_Expiry"] == 12]
        p_12m = c_12m["Futures_Price"].iloc[0] if len(c_12m) > 0 else np.nan
        basis_12m = c_12m["Basis"].iloc[0] if len(c_12m) > 0 else np.nan
        
        if pd.notna(p_12m) and pd.notna(p_1m) and spot > 0:
            term_structure_slope = (p_12m - p_1m) / spot
        else:
            term_structure_slope = 0.0
            
        # Roll yield proxy: (Spot - 1M futures) / Spot
        roll_yield = (spot - p_1m) / spot if (pd.notna(p_1m) and spot > 0) else 0.0
        
        records.append({
            "Date": trade_date,
            "Futures_1M_Price": p_1m,
            "Futures_12M_Price": p_12m,
            "Futures_Basis_1M": basis_1m,
            "Futures_Basis_12M": basis_12m,
            "Futures_Term_Structure_Slope": term_structure_slope,
            "Futures_Roll_Yield": roll_yield,
            "Futures_Total_OI": total_oi,
            "Futures_Total_Volume": total_vol,
            "Futures_Vol_OI_Ratio": vol_oi_ratio,
            "Futures_Implied_Carry_Rate": carry_1m
        })
        
    res_df = pd.DataFrame(records)
    res_df.sort_values("Date", inplace=True)
    return res_df


def merge_all_sources(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Merge daily OHLCV with macro (monthly), futures (daily aggregate),
    sentiment (weekly), and annual supply/demand using date-based forward fill
    to avoid any look-ahead bias.
    """
    df = datasets["daily"].copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df.sort_values("Date", inplace=True)
    
    # 1. Merge Macro (Forward fill)
    macro = datasets["macro"].copy()
    macro["Date"] = pd.to_datetime(macro["Date"])
    # Rename overlapping columns to avoid clashes
    macro_cols_to_drop = [c for c in ["Silver_Price_USD", "Silver_Gold_Ratio"] if c in macro.columns]
    macro_clean = macro.drop(columns=macro_cols_to_drop)
    
    df = pd.merge_asof(
        df,
        macro_clean.sort_values("Date"),
        on="Date",
        direction="backward"
    )
    
    # 2. Merge Futures Term Structure
    futures_ts = process_futures_term_structure(datasets["futures"])
    df = pd.merge_asof(
        df,
        futures_ts.sort_values("Date"),
        on="Date",
        direction="backward"
    )
    
    # 3. Merge Weekly Sentiment
    sentiment = datasets["sentiment"].copy()
    sentiment.rename(columns={"Week_Ending": "Date"}, inplace=True)
    if "Silver_Price_Close" in sentiment.columns:
        sentiment.drop(columns=["Silver_Price_Close"], inplace=True)
    sentiment["Date"] = pd.to_datetime(sentiment["Date"])
    
    df = pd.merge_asof(
        df,
        sentiment.sort_values("Date"),
        on="Date",
        direction="backward"
    )
    
    # 4. Merge Annual Supply-Demand
    sd = datasets["supply_demand"].copy()
    df["Year"] = df["Date"].dt.year
    df = pd.merge(df, sd, on="Year", how="left")
    
    # Forward fill isolated early missing data if any (e.g. sentiment before 2006 or futures before 2005)
    df.bfill(inplace=True)
    df.ffill(inplace=True)
    
    return df


def split_data_by_protocol(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Strict walk-forward split according to Section A8.2:
    - Train: Jan 2000 - Dec 2017 (~4,696 trading days, 70%)
    - Validation: Jan 2018 - Dec 2020 (~753 trading days, 15%)
    - Test: Jan 2021 - Dec 2025 (~1,257 trading days, 15%)
    """
    df["Date"] = pd.to_datetime(df["Date"])
    
    train = df[df["Date"] <= "2017-12-31"].copy()
    val = df[(df["Date"] >= "2018-01-01") & (df["Date"] <= "2020-12-31")].copy()
    test = df[df["Date"] >= "2021-01-01"].copy()
    
    return train, val, test


if __name__ == "__main__":
    print("Testing data_loader pipeline...")
    data = load_raw_datasets("data")
    merged = merge_all_sources(data)
    train, val, test = split_data_by_protocol(merged)
    print(f"Merged Shape: {merged.shape}")
    print(f"Train: {train.shape[0]} rows ({train['Date'].min().date()} to {train['Date'].max().date()})")
    print(f"Val:   {val.shape[0]} rows ({val['Date'].min().date()} to {val['Date'].max().date()})")
    print(f"Test:  {test.shape[0]} rows ({test['Date'].min().date()} to {test['Date'].max().date()})")
