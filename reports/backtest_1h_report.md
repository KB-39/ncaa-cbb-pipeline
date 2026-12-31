# Men's NCAA D-I **1st Half (1H)** Research & Backtest Report
Generated: Dec 30, 2026 10:39 PM CST | Cached 1H Games: **13,781** | OOS 1H Games: **6,824**

## 1. Empirical 1H Structure & Naive Baseline vs. Dedicated 1H Model
- **Mean 1H Total:** `69.82` pts (**`47.34%`** of FG Regulation Total)
- **Empirical `H1 Margin / FG Margin` Slope:** `0.539` | **1H Tie Rate (3-way trap!):** **`4.19%`**
- **1H Spread MAE:** Naive (`0.54 × FG`) = `7.465` vs. **1H RidgeCV = `7.465`** (emp σ = `9.42`)
- **1H Total MAE:** Naive (`47.3% × FG Reg`) = `8.135` vs. **1H RidgeCV = `8.141`** (emp σ = `10.25`)
- **1H Totals Over %:** Actual `49.2%` vs. Expected `50.0%`

## 2. Derived Rule-of-Thumb 1H Lines (`5,997` Games w/ Real FG Closing Odds, `-110`)
*(Benchmark uses strictly pre-date `lg_h1_share` & training `slope` — NO hindsight bias.)*

### 1H Spreads (Competitive `|FG spread| ≤ 14` + Buy-Game Hypothesis Test)
| Bucket | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1H Spread Edge 2.0–2.8 pts | 561 | 283W–266L (12P) | 51.5% | -8.73u | **-1.6%** |
| 1H Spread Edge 2.8–3.5 pts | 179 | 106W–69L (4P) | 60.6% | +27.36u | **+15.6%** |
| 1H Spread Edge 3.5–4.5 pts | 84 | 41W–41L (2P) | 50.0% | -3.73u | **-4.5%** |
| 1H Spread Edge >4.5 pts | 43 | 18W–25L (0P) | 41.9% | -8.64u | **-20.1%** |
| **Buy-Game 1H Spread (`|FG|>14`, Edge 2.8–4.5)** | 128 | 69W–55L (4P) | 55.6% | +7.73u | **+6.2%** |

### 1H Totals
| Bucket | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1H Total Edge 2.5–3.5 pts | 552 | 282W–254L (16P) | 52.6% | +2.36u | **+0.4%** |
| 1H Total Edge 3.5–4.5 pts | 184 | 105W–78L (1P) | 57.4% | +17.45u | **+9.5%** |
| 1H Total Edge 4.5–6.0 pts | 94 | 44W–47L (3P) | 48.4% | -7.00u | **-7.7%** |
| 1H Total Edge >6.0 pts | 26 | 11W–14L (1P) | 44.0% | -4.00u | **-16.0%** |

## 3. Real Settled Kalshi `KXNCAAMB1HSPREAD` & `KXNCAAMB1HTOTAL` Pre-Tip Replay
- **Fetched Contract Sides:** `7162` | **Matched Verified Pre-Tip (30–70¢):** `0`

| Market / Mode | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1H Spread — Kalshi Maker (0.0175x) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
| 1H Spread — Kalshi Taker (0.07x) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
| 1H Total — Kalshi Maker (0.0175x) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
| 1H Total — Kalshi Taker (0.07x) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
