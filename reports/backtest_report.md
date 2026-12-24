# NCAA D-I CBB Calibration & Prediction-Market Backtest (`5.2-production`)
Generated: Dec 24, 2026 5:11 PM CST | OOS Games Evaluated: **6,725**

- **OOS Spread MAE:** `9.27` | **OOS Total MAE:** `13.46` | **LogLoss:** `0.5282` | **Brier:** `0.1799`

---

## 1. Win-Probability Reliability Curve (Critical for Binary 0–100¢ Contracts)

| Pred Prob Bin | Games | Mean Pred % | Actual Win % | Calibration Gap |
| :--- | :---: | :---: | :---: | :---: |
| 50–55% | 829 | 52.5% | 53.1% | +0.58% |
| 55–60% | 796 | 57.5% | 53.6% | -3.86% |
| 60–65% | 793 | 62.5% | 61.4% | -1.13% |
| 65–70% | 715 | 67.4% | 65.3% | -2.11% |
| 70–80% | 1,383 | 74.8% | 73.8% | -1.02% |
| 80–90% | 1,098 | 84.7% | 83.6% | -1.11% |
| 90–99% | 1,111 | 95.8% | 96.3% | +0.51% |

## 2. Out-of-Fold 6-Feature Sigma ($Z$-Score) Calibration
*(Target $Z$-score std = `1.000`; >1.05 means under-predicted variance, <0.95 means over-cautious.)*

| Volatility Tier | Games | Spread $\hat{\sigma}$ | Spread Emp $\sigma$ | Spread $Z$-Std | Reg Total $\hat{\sigma}$ | Reg Total Emp $\sigma$ | Total $Z$-Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Low Vol | 2,242 | 11.03 | 11.04 | **1.001** | 15.69 | 16.07 | **1.023** |
| Mid Vol | 2,241 | 11.65 | 12.07 | **1.036** | 16.04 | 15.97 | **0.996** |
| High Vol | 2,242 | 12.26 | 12.07 | **0.985** | 16.54 | 16.25 | **0.982** |

## 3. OT-Mixture Totals Calibration by Game Closeness

| Margin Tier | Games | Proj Mean | Actual Mean | Bias | Pred Over % | Actual Over % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Close (<5 pt) | 2,662 | 147.8 | 148.3 | +0.49 | 49.5% | 48.7% |
| Medium (5–15 pt) | 2,968 | 147.9 | 148.6 | +0.70 | 49.7% | 50.6% |
| Blowout (>15 pt) | 1,095 | 151.4 | 151.2 | -0.29 | 50.0% | 48.8% |

---

## 4. `5.2` Replay on Captured Pre-Game Lines (`data/historical_projections.csv`)
*(Strictly OOS Fold-7 model predictions without in-season refit, daily injuries, or steam guard.)*

| Segment | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sweet Spot Spreads (4.3–6.5, ≤14) | 43 | 17W–26L (0P) | 39.5% | -10.11u | **-23.5%** |
| All Spreads ATS | 43 | 17W–26L (0P) | 39.5% | -10.11u | **-23.5%** |
| OT-Mixture Totals | 42 | 23W–19L (0P) | 54.8% | +1.68u | **+4.0%** |
| Probit Moneylines | 1 | 1W–0L (0P) | 100.0% | +0.93u | **+93.5%** |

---

## 5. Multi-Season ESPN Historical Closing-Odds Backtest (4,498 OOS Games)
*(Note: Closing lines are sharper than morning openers and omit historical daily injury tags.)*

| Segment | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Active Spreads (Sweet Spot 4.3–6.5, ≤14) | 186 | 102W–84L (0P) | 54.8% | +9.01u | **+4.8%** |
| Shadow Excluded (>6.5 or >14) | 56 | 31W–25L (0P) | 55.4% | +3.04u | **+5.4%** |
| OT-Mixture Totals | 174 | 100W–74L (0P) | 57.5% | +16.98u | **+9.8%** |
| Probit Moneylines | 1 | 0W–1L (0P) | 0.0% | -1.00u | **-100.0%** |

### Spread Performance by Edge Bucket & Season Regime

| Bucket / Regime | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Edge 3.5–4.3 pts | 106 | 48W–58L (0P) | 45.3% | -12.73u | **-12.0%** |
| Edge 4.3–5.5 pts | 125 | 68W–57L (0P) | 54.4% | +4.99u | **+4.0%** |
| Edge 5.5–6.5 pts | 61 | 34W–27L (0P) | 55.7% | +4.02u | **+6.6%** |
| Edge 6.5–7.4 (Shadow) pts | 40 | 21W–19L (0P) | 52.5% | -0.12u | **-0.3%** |
| Regime: S2026 Early | 100 | 56W–44L (0P) | 56.0% | +6.93u | **+6.9%** |
| Regime: S2026 Late | 39 | 21W–18L (0P) | 53.8% | +0.95u | **+2.4%** |
| Regime: S2027 Active | 47 | 25W–22L (0P) | 53.2% | +1.13u | **+2.4%** |

### Kalshi & Polymarket Fee-Adjusted Binary Execution Simulation
*(Compares Poly US 0% Maker & Kalshi 0.0175x Maker vs. Kalshi 0.07x & Poly US App 0.11x Taker + 1¢ spread.)*

| Venue / Execution | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Poly US Maker (0% fee, Spread >=3.5%) | 186 | 102W–84L (0P) | 54.8% | +9.00u | **+9.7%** |
| Kalshi Maker (0.0175x, Spread >=3.5%) | 186 | 102W–84L (0P) | 54.8% | +8.18u | **+8.7%** |
| Kalshi Taker (0.07x, Spread >=3.5%) | 184 | 101W–83L (0P) | 54.9% | +3.94u | **+4.1%** |
| Poly US App Taker (0.11x, Spread >=3.5%) | 102 | 63W–39L (0P) | 61.8% | +8.18u | **+14.9%** |
| Poly US Maker (0% fee, ML Sweet Spot) | 81 | 40W–41L (0P) | 49.4% | +0.63u | **+1.6%** |
| Kalshi Maker (0.0175x, ML Sweet Spot) | 80 | 40W–40L (0P) | 50.0% | +0.96u | **+2.5%** |
| Kalshi Taker (0.07x, ML Sweet Spot) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
| Poly US App Taker (0.11x, ML Sweet Spot) | 0 | 0W–0L (0P) | — | +0.00u | **—** |

---

## 6. Settled Kalshi & Polymarket Pre-Tip Contract Replay
- **Fetched Contract Sides:** Kalshi `908` | Polymarket `0` | **Matched Verified Pre-Tip:** `494`

| Execution Mode | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Maker Limit (Venue Fee-Adjusted ≥3.5%) | 3 | 2W–1L (0P) | 66.7% | +0.37u | **+22.5%** |
| Taker Market (After Venue Fees ≥3.0%) | 1 | 1W–0L (0P) | 100.0% | +0.32u | **+48.0%** |
