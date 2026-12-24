# NCAA D-I CBB Calibration & Prediction-Market Backtest (`5.2-production`)
Generated: Dec 24, 2026 4:29 PM CST | OOS Games Evaluated: **6,725**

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
*(Strictly OOS model predictions replayed on your captured Dec pre-game DraftKings lines.)*

| Segment | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sweet Spot Spreads (4.3–6.5) | 43 | 17W–26L (0P) | 39.5% | -10.11u | **-23.5%** |
| All Spreads ATS | 53 | 22W–31L (0P) | 41.5% | -10.69u | **-20.2%** |
| OT-Mixture Totals | 42 | 23W–19L (0P) | 54.8% | +1.68u | **+4.0%** |
| Probit Moneylines | 0 | 0W–0L (0P) | — | +0.00u | **—** |

---

## 5. Multi-Season ESPN Historical Closing-Odds Backtest (1,499 OOS Games)
*(Note: Closing lines are sharper than morning openers and omit historical daily injury tags.)*

| Segment | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sweet Spot Spreads (4.3–6.5) | 56 | 31W–25L (0P) | 55.4% | +3.23u | **+5.8%** |
| Outlier Spreads (>6.5 or >14) | 22 | 8W–14L (0P) | 36.4% | -6.73u | **-30.6%** |
| All Spreads ATS | 78 | 39W–39L (0P) | 50.0% | -3.50u | **-4.5%** |
| OT-Mixture Totals | 51 | 24W–27L (0P) | 47.1% | -5.06u | **-9.9%** |
| Probit Moneylines | 0 | 0W–0L (0P) | — | +0.00u | **—** |

### Spread Performance by Edge Bucket & Season Regime

| Bucket / Regime | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Edge 3.5–4.3 pts | 41 | 17W–24L (0P) | 41.5% | -7.95u | **-19.4%** |
| Edge 4.3–5.5 pts | 37 | 20W–17L (0P) | 54.1% | +1.44u | **+3.9%** |
| Edge 5.5–6.5 pts | 26 | 16W–10L (0P) | 61.5% | +4.41u | **+16.9%** |
| Edge 6.5–7.4 pts | 15 | 3W–12L (0P) | 20.0% | -9.34u | **-62.3%** |
| Regime: S2026 Early | 48 | 22W–26L (0P) | 45.8% | -5.93u | **-12.4%** |
| Regime: S2026 Late | 13 | 8W–5L (0P) | 61.5% | +2.18u | **+16.7%** |
| Regime: S2027 Active | 17 | 9W–8L (0P) | 52.9% | +0.26u | **+1.5%** |

### Kalshi & Polymarket Fee-Adjusted Binary Execution Simulation
*(Compares 0% Maker limit orders vs. Taker orders with Kalshi `0.07*p*(1-p)` & Polymarket US `0.0695*p*(1-p)` fees + 1¢ spread.)*

| Venue / Execution | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Maker 0% (Spread >=3.5%) | 78 | 39W–39L (0P) | 50.0% | +0.00u | **+0.0%** |
| Kalshi Taker (Spread >=3.5%) | 77 | 38W–39L (0P) | 49.4% | -2.62u | **-6.4%** |
| Poly US Taker (Spread >=3.5%) | 78 | 39W–39L (0P) | 50.0% | -2.14u | **-5.2%** |
| Maker 0% (ML >=2.5%) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
| Kalshi Taker (ML >=2.5%) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
| Poly US Taker (ML >=2.5%) | 0 | 0W–0L (0P) | — | +0.00u | **—** |

---

## 6. Settled Kalshi & Polymarket Pre-Tip Contract Replay
- **Fetched:** Kalshi `9` | Polymarket `0` | **Matched Verified Pre-Tip Contracts:** `0`

| Execution Mode | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Maker Limit (0% fee) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
| Taker Market (After Exchange Fees) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
