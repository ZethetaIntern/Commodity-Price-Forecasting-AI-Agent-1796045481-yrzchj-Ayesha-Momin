"""
Commodity Trading Arena - Gamified Simulation Platform (Part B)
================================================================
Engine for simulated trading desk at Argentum Capital Management ($2B AUM).
Implements the 6-tier progression system, 12 historical market crisis scenarios,
real-time scoring rules, position limits, margin requirements, and CIO evaluations.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional


SCENARIO_CATALOG = [
    {
        "id": 1,
        "name": "The Hunt Brothers Squeeze (1979-1980)",
        "dynamics": "Delivery squeeze, cornering of physical supply, Silver Rule 7 liquidation order.",
        "challenge": "Position limit analysis, COT concentration detection, avoiding catastrophic short squeeze.",
        "difficulty": "Extreme",
        "volatility_multiplier": 3.5,
        "base_price": 6.00,
        "target_price": 49.45
    },
    {
        "id": 2,
        "name": "2008 Global Financial Crisis",
        "dynamics": "Systemic liquidity crunch, Lehman collapse, cross-asset forced liquidation.",
        "challenge": "Correlation breakdown, liquidity stress test, tail risk hedging.",
        "difficulty": "Severe",
        "volatility_multiplier": 2.8,
        "base_price": 20.50,
        "target_price": 8.88
    },
    {
        "id": 3,
        "name": "2011 Parabolic Bubble & CME Margin Hikes",
        "dynamics": "Parabolic run to $49 followed by 5 CME margin hikes in 8 days causing 31% crash.",
        "challenge": "Bubble detection (LPPL), volume-price divergence, margin call liquidity.",
        "difficulty": "Severe",
        "volatility_multiplier": 3.0,
        "base_price": 30.00,
        "target_price": 48.70
    },
    {
        "id": 4,
        "name": "March 2020 COVID Liquidity Shock",
        "dynamics": "Global pandemic lockdown, dash for cash, silver-gold correlation collapse to near 0.",
        "challenge": "V-shaped recovery timing, rapid model recalibration, stimulus injection response.",
        "difficulty": "Severe",
        "volatility_multiplier": 3.2,
        "base_price": 18.00,
        "target_price": 11.77
    },
    {
        "id": 5,
        "name": "2021 Reddit WallStreetBets #SilverSqueeze",
        "dynamics": "Retail frenzy, viral social media coordination, $1.5B single-day ETF inflow.",
        "challenge": "Alternative data NLP integration, identifying rapid 4-day mean reversion.",
        "difficulty": "Moderate",
        "volatility_multiplier": 2.0,
        "base_price": 25.00,
        "target_price": 30.00
    },
    {
        "id": 6,
        "name": "Fed Aggressive Rate Hike Cycle (2022-2023)",
        "dynamics": "500bps Fed tightening, soaring real yields and strong USD headwind.",
        "challenge": "Macro sensitivity modelling, interest rate transmission lags.",
        "difficulty": "Moderate",
        "volatility_multiplier": 1.6,
        "base_price": 26.00,
        "target_price": 18.00
    },
    {
        "id": 7,
        "name": "Indian Festive & Wedding Season (Diwali / Dhanteras)",
        "dynamics": "Surging physical bullion imports into India, MCX premium widening.",
        "challenge": "Prophet seasonal decomposition, weekly pattern exploitation.",
        "difficulty": "Low",
        "volatility_multiplier": 1.2,
        "base_price": 22.00,
        "target_price": 24.50
    },
    {
        "id": 8,
        "name": "Solar Photovoltaic Industrial Demand Shock",
        "dynamics": "TOPCon & HJT cell adoption doubles silver loadings per GW.",
        "challenge": "Supply inelasticity, structural deficit pricing.",
        "difficulty": "Moderate",
        "volatility_multiplier": 1.5,
        "base_price": 23.00,
        "target_price": 28.50
    },
    {
        "id": 9,
        "name": "COMEX Registered Stocks Delivery Squeeze",
        "dynamics": "Exchange warehouse inventory plummets below 30M oz, backwardation steepens.",
        "challenge": "Futures term structure slope, roll yield capture.",
        "difficulty": "High",
        "volatility_multiplier": 2.2,
        "base_price": 24.00,
        "target_price": 31.00
    },
    {
        "id": 10,
        "name": "US Dollar Index (DXY) 15% Devaluation",
        "dynamics": "Macro regime shift away from USD, rapid monetary debasement hedge.",
        "challenge": "Currency beta modeling, commodity basket rebalancing.",
        "difficulty": "High",
        "volatility_multiplier": 2.0,
        "base_price": 21.00,
        "target_price": 27.50
    },
    {
        "id": 11,
        "name": "Major Producer Mining Strike & Supply Halt",
        "dynamics": "Extended strikes in Mexico and Peru shut down 15% of primary mine supply.",
        "challenge": "Supply shock half-life modeling, scrap elasticity response.",
        "difficulty": "Moderate",
        "volatility_multiplier": 1.8,
        "base_price": 22.50,
        "target_price": 26.80
    },
    {
        "id": 12,
        "name": "Geopolitical Conflict & Safe-Haven Flight",
        "dynamics": "Sudden escalation in the Middle East, VIX spikes >35, safe haven surge.",
        "challenge": "Flight-to-safety modeling, silver vs gold beta tracking.",
        "difficulty": "High",
        "volatility_multiplier": 2.4,
        "base_price": 23.50,
        "target_price": 29.00
    }
]

CAREER_LEVELS = [
    {"level": 1, "title": "Analyst Trainee", "points_req": 1000, "portfolio_aum": "$100,000 (Demo)"},
    {"level": 2, "title": "Junior Analyst", "points_req": 5000, "portfolio_aum": "$10,000,000"},
    {"level": 3, "title": "Analyst", "points_req": 15000, "portfolio_aum": "$50,000,000"},
    {"level": 4, "title": "Senior Analyst", "points_req": 30000, "portfolio_aum": "$200,000,000"},
    {"level": 5, "title": "Quant Strategist", "points_req": 50000, "portfolio_aum": "$500,000,000"},
    {"level": 6, "title": "Chief Quant", "points_req": 100000, "portfolio_aum": "$2,000,000,000"}
]


class TradingArenaEngine:
    """
    Simulation game engine scoring user forecasts and portfolio performance.
    """
    def __init__(self, initial_points: int = 1200):
        self.points = initial_points
        self.current_level = self._compute_level()
        self.trades = []

    def _compute_level(self) -> Dict[str, any]:
        for lvl in reversed(CAREER_LEVELS):
            if self.points >= lvl["points_req"]:
                return lvl
        return CAREER_LEVELS[0]

    def score_forecast(
        self,
        actual_price: float,
        pred_price: float,
        yesterday_price: float,
        actual_regime: str,
        user_regime: str
    ) -> Dict[str, any]:
        """
        Calculates points earned based on Section B2.1 rules.
        """
        pts_earned = 0
        details = []

        # 1. Directional Score (+50 if correct, -20 if wrong)
        actual_dir = np.sign(actual_price - yesterday_price)
        pred_dir = np.sign(pred_price - yesterday_price)
        if actual_dir == pred_dir:
            pts_earned += 50
            details.append(("Next-Day Direction", "+50 pts (CORRECT)"))
        else:
            pts_earned -= 20
            details.append(("Next-Day Direction", "-20 pts (INCORRECT)"))

        # 2. Continuous MAPE Score
        mape = abs(actual_price - pred_price) / actual_price * 100
        if mape < 1.0:
            mape_pts = 200
        elif mape < 2.0:
            mape_pts = 150
        elif mape < 5.0:
            mape_pts = 100
        else:
            mape_pts = 25
        pts_earned += mape_pts
        details.append((f"Price Accuracy (MAPE {mape:.2f}%)", f"+{mape_pts} pts"))

        # 3. Regime Detection (+500 pts)
        if user_regime.lower() == actual_regime.lower():
            pts_earned += 500
            details.append(("Regime Detection", "+500 pts (EXACT MATCH)"))
        else:
            details.append(("Regime Detection", "0 pts (MISSED REGIME)"))

        self.points = max(0, self.points + pts_earned)
        self.current_level = self._compute_level()

        return {
            "points_earned": pts_earned,
            "total_points": self.points,
            "current_level": self.current_level,
            "details": details
        }
