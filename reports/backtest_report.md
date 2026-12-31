# NCAA D-I CBB Calibration & Prediction-Market Backtest (`5.2-production`)
Generated: Dec 30, 2026 10:26 PM CST | OOS Games Evaluated: **6,824**

- **OOS Spread MAE:** `9.27` | **OOS Total MAE:** `13.44` | **LogLoss:** `0.5254` | **Brier:** `0.1789`

---

## 1. Win-Probability Reliability Curve (Critical for Binary 0–100¢ Contracts)

| Pred Prob Bin | Games | Mean Pred % | Actual Win % | Calibration Gap |
| :--- | :---: | :---: | :---: | :---: |
| 50–55% | 835 | 52.5% | 53.0% | +0.56% |
| 55–60% | 804 | 57.5% | 53.6% | -3.90% |
| 60–65% | 799 | 62.5% | 61.5% | -1.09% |
| 65–70% | 724 | 67.4% | 65.3% | -2.09% |
| 70–80% | 1,401 | 74.8% | 73.7% | -1.04% |
| 80–90% | 1,112 | 84.7% | 83.8% | -0.92% |
| 90–99% | 1,149 | 95.8% | 96.4% | +0.61% |

## 2. Out-of-Fold 6-Feature Sigma ($Z$-Score) Calibration
*(Target $Z$-score std = `1.000`; >1.05 means under-predicted variance, <0.95 means over-cautious.)*

| Volatility Tier | Games | Spread $\hat{\sigma}$ | Spread Emp $\sigma$ | Spread $Z$-Std | Reg Total $\hat{\sigma}$ | Reg Total Emp $\sigma$ | Total $Z$-Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Low Vol | 2,275 | 11.03 | 11.05 | **1.002** | 15.69 | 16.05 | **1.022** |
| Mid Vol | 2,274 | 11.65 | 12.10 | **1.039** | 16.04 | 15.91 | **0.992** |
| High Vol | 2,275 | 12.25 | 12.05 | **0.983** | 16.54 | 16.31 | **0.986** |

## 3. OT-Mixture Totals Calibration by Game Closeness

| Margin Tier | Games | Proj Mean | Actual Mean | Bias | Pred Over % | Actual Over % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Close (<5 pt) | 2,686 | 147.8 | 148.2 | +0.46 | 49.5% | 48.7% |
| Medium (5–15 pt) | 3,007 | 147.9 | 148.6 | +0.71 | 49.7% | 50.7% |
| Blowout (>15 pt) | 1,131 | 151.5 | 151.2 | -0.32 | 50.0% | 48.8% |

---

## 4. `5.2` Replay on Captured Pre-Game Lines (`data/historical_projections.csv`)
*(Strictly OOS Fold-7 model predictions without in-season refit, daily injuries, or steam guard.)*

| Segment | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sweet Spot Spreads (4.3–6.5, ≤14) | 46 | 19W–27L (0P) | 41.3% | -9.30u | **-20.2%** |
| All Spreads ATS | 46 | 19W–27L (0P) | 41.3% | -9.30u | **-20.2%** |
| OT-Mixture Totals | 50 | 29W–21L (0P) | 58.0% | +5.17u | **+10.3%** |
| Probit Moneylines | 1 | 1W–0L (0P) | 100.0% | +0.93u | **+93.5%** |

---

## 5. Multi-Season ESPN Historical Closing-Odds Backtest (5,997 OOS Games)
*(Note: Closing lines are sharper than morning openers and omit historical daily injury tags.)*

| Segment | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Active Spreads (Sweet Spot 4.3–6.5, ≤14) | 262 | 144W–118L (0P) | 55.0% | +13.06u | **+5.0%** |
| Shadow Excluded (>6.5 or >14) | 74 | 39W–35L (0P) | 52.7% | +0.22u | **+0.3%** |
| OT-Mixture Totals | 238 | 132W–106L (0P) | 55.5% | +13.87u | **+5.8%** |
| Probit Moneylines | 2 | 0W–2L (0P) | 0.0% | -2.00u | **-100.0%** |

### Spread Performance by Edge Bucket & Season Regime

| Bucket / Regime | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Edge 3.5–4.3 pts | 134 | 58W–76L (0P) | 43.3% | -21.27u | **-15.9%** |
| Edge 4.3–5.5 pts | 169 | 90W–79L (0P) | 53.3% | +3.15u | **+1.9%** |
| Edge 5.5–6.5 pts | 93 | 54W–39L (0P) | 58.1% | +9.91u | **+10.7%** |
| Edge 6.5–7.4 (Shadow) pts | 54 | 26W–28L (0P) | 48.1% | -4.65u | **-8.6%** |
| Regime: S2026 Early | 144 | 81W–63L (0P) | 56.2% | +10.84u | **+7.5%** |
| Regime: S2026 Late | 48 | 26W–22L (0P) | 54.2% | +1.32u | **+2.7%** |
| Regime: S2027 Active | 70 | 37W–33L (0P) | 52.9% | +0.91u | **+1.3%** |

### Kalshi & Polymarket Fee-Adjusted Binary Execution Simulation
*(Compares Poly US 0% Maker & Kalshi 0.0175x Maker vs. Kalshi 0.07x & Poly US App 0.11x Taker + 1¢ spread.)*

| Venue / Execution | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Poly US Maker (0% fee, Spread >=3.5%) | 262 | 144W–118L (0P) | 55.0% | +13.00u | **+9.9%** |
| Kalshi Maker (0.0175x, Spread >=3.5%) | 262 | 144W–118L (0P) | 55.0% | +11.85u | **+9.0%** |
| Kalshi Taker (0.07x, Spread >=3.5%) | 260 | 143W–117L (0P) | 55.0% | +5.85u | **+4.3%** |
| Poly US App Taker (0.11x, Spread >=3.5%) | 146 | 89W–57L (0P) | 61.0% | +10.53u | **+13.4%** |
| Poly US Maker (0% fee, ML Sweet Spot) | 113 | 57W–56L (0P) | 50.4% | +1.40u | **+2.5%** |
| Kalshi Maker (0.0175x, ML Sweet Spot) | 112 | 57W–55L (0P) | 50.9% | +1.60u | **+2.9%** |
| Kalshi Taker (0.07x, ML Sweet Spot) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
| Poly US App Taker (0.11x, ML Sweet Spot) | 0 | 0W–0L (0P) | — | +0.00u | **—** |

---

## 6. Settled Kalshi & Polymarket Pre-Tip Contract Replay
- **Fetched Contract Sides:** Kalshi `44` | Polymarket `0` | **Matched Verified Pre-Tip:** `0`

| Execution Mode | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Maker Limit (Venue Fee-Adjusted ≥3.5%) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
| Taker Market (After Venue Fees ≥3.0%) | 0 | 0W–0L (0P) | — | +0.00u | **—** |

---

## 7. Men's Full-Game Team Totals Research (`KXNCAAMBTEAMTOTAL` + 5,997 Derived Book Games)
- **Residual Covariance:** `Cov(Total_reg, Margin) = +3.96` (`corr = +0.021`)
- **Home TT:** MAE `8.30` | Pred $\hat{\sigma}$ `10.09` vs Emp `10.06` (**Z = `0.997`**) | Pred Over `49.8%` vs Actual `50.2%`
- **Away TT:** MAE `8.17` | Pred $\hat{\sigma}$ `9.77` vs Emp `9.86` (**Z = `1.008`**) | Pred Over `49.8%` vs Actual `50.5%`

### Derived Sportsbook Team Totals (`0.5 * (book_total ∓ book_spread)`, `-110` unless noted)

| Segment / Edge Bucket | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TT Edge 2.5–3.5 pts | 1028 | 528W–479L (21P) | 52.4% | +1.00u | **+0.1%** |
| TT Edge 3.5–4.5 pts | 385 | 187W–189L (9P) | 49.7% | -19.00u | **-5.1%** |
| TT Edge 4.5–5.5 pts | 185 | 100W–83L (2P) | 54.6% | +7.91u | **+4.3%** |
| TT Edge 5.5–6.5 pts | 60 | 31W–29L (0P) | 51.7% | -0.82u | **-1.4%** |
| TT Edge >6.5 (Shadow) pts | 55 | 26W–26L (3P) | 50.0% | -2.36u | **-4.5%** |
| Double-Aligned (3.5–6.5, ≤14) | 571 | 290W–271L (10P) | 51.7% | -7.36u | **-1.3%** |
| Standalone (3.5–6.5, ≤14) | 59 | 28W–30L (1P) | 48.3% | -4.55u | **-7.8%** |
| Realistic -115 Vig (3.5–6.5, ≤14) | 630 | 318W–301L (11P) | 51.4% | -24.48u | **-4.0%** |
| Buy-Game Shadow (3.5–6.5, >14) | 294 | 152W–139L (3P) | 52.2% | -0.82u | **-0.3%** |

### Team Totals Exchange Simulation (Maker vs Taker)

| Venue / Execution | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Poly US Maker (0%, 3.5–6.5) | 619 | 318W–301L (0P) | 51.4% | +8.50u | **+2.7%** |
| Kalshi Maker (0.0175x, 3.5–6.5) | 618 | 317W–301L (0P) | 51.3% | +5.28u | **+1.7%** |
| Kalshi Taker (0.07x, 3.5–6.5) | 462 | 244W–218L (0P) | 52.8% | +0.30u | **+0.1%** |
| Poly US Maker (0%, Double-Aligned 3.5+) | 561 | 290W–271L (0P) | 51.7% | +9.50u | **+3.4%** |
| Kalshi Maker (0.0175x, Double-Aligned 3.5+) | 561 | 290W–271L (0P) | 51.7% | +7.03u | **+2.5%** |

### Settled Kalshi `KXNCAAMBTEAMTOTAL` Pre-Tip Replay
- **Fetched Contract Sides:** `0` | **Matched Verified Pre-Tip:** `0`

| Execution Mode | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Kalshi Maker (0.0175x fee) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
| Kalshi Taker (0.07x fee) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
