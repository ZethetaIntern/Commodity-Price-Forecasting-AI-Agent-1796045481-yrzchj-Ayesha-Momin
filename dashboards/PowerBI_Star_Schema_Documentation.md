# Power BI Star Schema & Dashboard Architecture Documentation

## Enterprise Data Model Design

The Power BI reporting model is structured as an analytical **Star Schema** centered on a canonical date dimension (`Dim_Date`) with 4 fact tables and 1 annual dimension table.

```mermaid
erDiagram
    Dim_Date ||--o{ Fact_SilverDaily : "1:N on Date"
    Dim_Date ||--o{ Fact_MacroMonthly : "1:N on Month-End Date"
    Dim_Date ||--o{ Fact_Futures : "1:N on Trade_Date"
    Dim_Date ||--o{ Fact_Sentiment : "1:N on Week_Ending"
    Dim_SupplyDemand ||--o{ Fact_SilverDaily : "1:N on Year"

    Dim_Date {
        date Date PK
        int Year
        int Quarter
        string Month_Name
        int Month_Num
        int Week_Num
        int Day_Of_Week
        boolean Is_Weekend
        int Trading_Day_Index
    }

    Fact_SilverDaily {
        date Date FK
        float Open
        float High
        float Low
        float Close
        int Volume
        float VWAP
        float Log_Returns
        float Returns_Pct
        float Ensemble_Pred
        float ARIMA_Pred
        float Prophet_Pred
        float LSTM_Pred
        float XGB_Pred
    }

    Fact_MacroMonthly {
        date Date FK
        float Silver_Price_USD
        float Gold_Price_USD
        float Fed_Funds_Rate
        float US_10Y_Yield
        float US_CPI_Index
        float DXY_Index
        float Crude_Oil_WTI
        float VIX_Index
        float US_M2_Supply_Trillions
        float USD_INR
        float Global_PMI
    }

    Fact_Futures {
        date Trade_Date FK
        string Contract_Month
        int Months_To_Expiry
        float Spot_Price
        float Futures_Price
        float Basis
        int Open_Interest
        int Volume
    }

    Fact_Sentiment {
        date Week_Ending FK
        int CFTC_NonCommercial_Net
        int CFTC_Commercial_Net
        int CFTC_Total_Open_Interest
        float News_Sentiment_Score
        float Google_Trends_Index
        float Implied_Volatility_30D
    }

    Dim_SupplyDemand {
        int Year PK
        float Mine_Production_MOz
        float Total_Supply_MOz
        float Industrial_Demand_MOz
        float Solar_Panel_Demand_MOz
        float Total_Demand_MOz
        float Supply_Demand_Balance_MOz
    }
```

---

## 4-Page Executive Dashboard Specifications

### Page 1: Price Analytics & Technical Indicators
- **Visual 1 (Primary):** Candlestick Chart (Open, High, Low, Close) overlaid with 20-Day SMA, 50-Day SMA, 200-Day SMA, and VWAP line.
- **Visual 2:** Volume Bar Chart with color-coding (Green for up-days, Red for down-days) and 20-day Volume SMA overlay.
- **Visual 3:** 14-Day RSI Gauge with horizontal reference bands at 30 (Oversold) and 70 (Overbought).
- **Visual 4:** Average True Range (ATR 14) and Bollinger Band Width volatility indicators.
- **Slicers:** Date Range Slicer, Preset Period Buttons (1M, 3M, 6M, 1Y, 5Y, All).

### Page 2: Risk Analytics & Volatility
- **Visual 1:** Drawdown Waterfall Chart illustrating peak-to-trough drawdowns with annotations for the 2008 GFC, 2011 Bubble Burst (-72%), and March 2020 COVID Shock (-35%).
- **Visual 2:** Rolling 20-Day Annualized Volatility Heatmap by Month and Year (2000–2025).
- **Visual 3:** Value-at-Risk KPI Cards showing 1-Day 95% VaR, 1-Day 99% VaR, and Conditional VaR (Expected Shortfall).
- **Visual 4:** Rolling 60-Day Beta to Gold line chart displaying sensitivity fluctuations (1.2x to 1.8x).

### Page 3: Forecast Comparison & Model Benchmarks
- **Visual 1:** Multi-line Out-of-Sample Price Forecast Comparison (Actual Close vs ARIMA, Prophet, LSTM, XGBoost, and Dynamic Regime Ensemble).
- **Visual 2:** Single-Model Selector Slicer with dynamic confidence interval bands (80% and 95%).
- **Visual 3:** Forecast Error Distribution Histogram (Residuals $\hat{y} - y$).
- **Visual 4:** Summary Scorecard Table: Side-by-side RMSE, MAE, MAPE, Directional Accuracy, and Strategy Sharpe.

### Page 4: Macro Drivers & Alternative Sentiment
- **Visual 1:** Dual-Axis Chart: Silver Spot Price vs Gold/Silver Ratio (with mean-reversion boundary bands at 40 and 80).
- **Visual 2:** Real Interest Rate Overlay (Fed Funds minus CPI YoY) vs Silver Spot Price.
- **Visual 3:** CFTC COT Speculative Positioning Area Chart with automated Contrarian Extreme Zone shading.
- **Visual 4:** What-If Parameter Slider: "Fed Rate Policy Shock (+/- 200 bps)" displaying real-time projected portfolio valuation impact.

---

## Brand Theme & Palette
- **Primary Navy:** `#0F2240`
- **Secondary Blue:** `#1F4E79`
- **Precious Silver:** `#C0C0C0`
- **Bullish Up-Green:** `#228B22`
- **Bearish Down-Red:** `#CC0000`
- **Accent Gold:** `#D4A017`
