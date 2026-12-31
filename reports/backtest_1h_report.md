# Men's NCAA D-I **1st Half (1H)** Research & Backtest Report (Diagnostic v2)
Generated: Dec 30, 2026 11:01 PM CST | Cached 1H Games: **13,781** | OOS 1H Games: **6,824**

## 1. Empirical 1H Structure & Naive Scaling vs. Dedicated 1H RidgeCV
- **Mean 1H Total:** `69.82` pts (**`47.34%`** of FG Regulation Total)
- **Unclipped `H1 Margin / FG Margin` Slopes:** Overall **`0.539`** | Close (`|FG|≤14`) **`0.536`** | Buy-Games (`|FG|>14`) **`0.535`**
- **1H Tie Rate (3-way trap!):** **`4.19%`**
- **1H Spread MAE:** Naive (`0.54 × FG`) = **`7.465`** vs. 1H RidgeCV = `7.465` (emp σ = `9.41`)
- **1H Total MAE:** Naive (`47.3% × FG Reg`) = **`8.135`** vs. 1H RidgeCV = `8.141` (emp σ = `10.23`)
- **1H Totals Over %:** Actual `48.9%` vs. Expected `50.0%`

## 2. Derived Rule-of-Thumb 1H Lines (`5,997` Games, Naive Scaled, `-110`)

### 1H Spreads (Competitive `|FG| ≤ 14` + Buy-Game Slope Test)
| Bucket / Regime | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1H Spread Edge 2.0–2.8 pts | 440 | 213W–218L (9P) | 49.4% | -24.36u | **-5.7%** |
| 1H Spread Edge 2.8–3.5 pts | 150 | 79W–68L (3P) | 53.7% | +3.82u | **+2.6%** |
| 1H Spread Edge 3.5–4.5 pts | 89 | 40W–48L (1P) | 45.5% | -11.64u | **-13.2%** |
| 1H Spread Edge >4.5 pts | 37 | 19W–18L (0P) | 51.4% | -0.73u | **-2.0%** |
| Edge 2.8–3.5 Regime: S2026 Early | 93 | 48W–43L (2P) | 52.7% | +0.64u | **+0.7%** |
| Edge 2.8–3.5 Regime: S2026 Late | 22 | 14W–7L (1P) | 66.7% | +5.73u | **+27.3%** |
| Edge 2.8–3.5 Regime: S2027 Active | 35 | 17W–18L (0P) | 48.6% | -2.55u | **-7.3%** |
| **Buy-Game 1H (`|FG|>14`, Edge 2.8–3.5 vs slope)** | 58 | 30W–27L (1P) | 52.6% | +0.27u | **+0.5%** |
| **Blind Buy-Game Fav vs `0.50 × FG` (`|FG|>14`)** | 944 | 479W–431L (34P) | 52.6% | +4.45u | **+0.5%** |

### 1H Totals
| Bucket / Regime | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1H Total Edge 2.5–3.5 pts | 314 | 166W–143L (5P) | 53.7% | +7.91u | **+2.6%** |
| 1H Total Edge 3.5–4.5 pts | 99 | 51W–45L (3P) | 53.1% | +1.36u | **+1.4%** |
| 1H Total Edge 4.5–6.0 pts | 31 | 10W–20L (1P) | 33.3% | -10.91u | **-36.4%** |
| 1H Total Edge >6.0 pts | 11 | 5W–6L (0P) | 45.5% | -1.45u | **-13.2%** |
| Edge 3.5–4.5 Regime: S2026 Early | 62 | 32W–28L (2P) | 53.3% | +1.09u | **+1.8%** |
| Edge 3.5–4.5 Regime: S2026 Late | 5 | 4W–1L (0P) | 80.0% | +2.64u | **+52.7%** |
| Edge 3.5–4.5 Regime: S2027 Active | 32 | 15W–16L (1P) | 48.4% | -2.36u | **-7.6%** |

## 3. Real Settled Kalshi `KXNCAAMB1HSPREAD` & `KXNCAAMB1HTOTAL` Pre-Tip Replay
- **Funnel:** Fetched `7162` → In OOS `0` → Tickers Queried `0` → Candles OK `0` → Matched (25–75¢) **`0`**
- **Kalshi-Implied `1H Spread / FG Spread` Median Ratio:** n/a

| Market / Mode | Bets | Record | Win % | Net Units | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1H Spread — Kalshi Maker (0.0175x) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
| 1H Spread — Kalshi Taker (0.07x) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
| 1H Total — Kalshi Maker (0.0175x) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
| 1H Total — Kalshi Taker (0.07x) | 0 | 0W–0L (0P) | — | +0.00u | **—** |
