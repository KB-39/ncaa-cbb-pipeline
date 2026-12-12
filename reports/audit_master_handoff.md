# NCAA D-I CBB Quant Pipeline — Master Handoff & Audit Guide
Generated: Dec 12, 2026 12:59 AM CST · Model Version: `4.0-production`

## 1. Project Background & System Architecture
- **Target:** Automated prediction of NCAA Division I Men's Basketball Spreads, Dedicated Totals, and +EV Moneylines.
- **Data Source:** Free, unblocked ESPN Public API (`site.api.espn.com`) capturing all ~362 D-I programs (`groups=50&limit=400`).
- **Automation:** Fully autonomous cloud execution via GitHub Actions (`.github/workflows/cbb_pipeline.yml`).

## 2. Key Mathematical Specifications
- **Regulation Math:** 40.0 minutes regulation (200.0 team minutes), 2 halves. Overtime adds 25 team minutes per period (`team_min = 200 + max(0, periods - 2) * 25`).
- **Possessions & Pace:** `POSS = 0.96 * (FGA - OREB + TOV + 0.475 * FTA)`. Pace normalized to 40 minutes.
- **Opponent-Adjusted Efficiency (SOS):** 10-pass Point-in-Time HCA-Neutralized Iterative KenPom solver (`_solve_sos_state`) strictly enforcing `date < game_date`.
- **Tempo SOS:** Damped additive inverse (`game_pace + 0.75 * (game_pace - opp_pace)`).
- **Blowout Soft-Cap:** Garbage-time margins damped above 32.0 points inside SOS solver.
- **Prior Season Carryover:** `0.25` decay (calibrated for high roster turnover in the NIL / transfer-portal era).
- **Symmetric Margin Model:** Single `model_margin.pkl` trained directly on `target_home_margin` using symmetric differential features (`kenpom_margin`, `maturity_x_kenpom`, `anch_ortg_diff`, `anch_drtg_diff`, Four Factors differentials).
- **Dedicated Totals Model:** `model_total.pkl` trained on `target_total_pts` with `45% Season + 35% 10G + 20% 5G` feature horizon.
- **Validation Engine:** 5-Fold Regime-Pure Rolling Walk-Forward CV (Folds 1–4 within S2026, Fold 5 within S2027; zero folds cross the offseason).
- **Residual Calibration:** Separate `spread_resid_mean` and `spread_resid_std` stored and applied to normal-CDF win and cover probabilities.
- **Moneyline Risk Controls:** 55% Model / 45% Market no-vig probability blend, max chalk odds `-165`, min win prob `50%`, strictly de-correlated from spread picks.
- **Injury & DNP Detection:** ESPN `/injuries`, summary headers, and per-team `/injuries` endpoints + Competitive-Game Rotation DNP Detector (`>=20 MPG`, `>=8 PPG`, missed last competitive game). Ghost Player filter sets chronic absences (`0m in 14d`) to 0.0 impact.
- **Integrity & Grading:** Source-first coherent odds selection (no cross-sportsbook mixing; no `.american` line fallback), runtime guard assertions (`audit_active_picks`), team-name-keyed grading (resilient to neutral-site competitor swaps), and Closing Line Value (`CLV`) tracking.

## 3. Master Audit Prompt for Auditor AI
```text
Act as an elite Quantitative Sports Betting Researcher, Senior Statistician, and Principal Python Engineer.
Audit this production-grade NCAA D-I Men's Basketball quantitative prediction pipeline brutally and honestly.

Check every single item below across the provided files:
1. Data Integrity & Leakage: Verify .shift(1), point-in-time SOS solver parity (_solve_sos_state), trailing league baselines, and regime-pure 5-fold walk-forward validation. Confirm zero lookahead bias or train-serve skew.
2. Mathematical Formulation: Verify 40-min/2-half/OT possession formulas, HCA-neutralized SOS, damped additive tempo adjustment, symmetric margin model, Four Factors differential features, and probability calibration.
3. Odds & Risk Guards: Verify source-first odds selection, line bounds [-65, 65] / [90, 220], buy-game caps (>18 pt), divergence caps (>8.5 pt), de-vigged ML blending, de-correlation rules, and automated runtime guard assertions.
4. Execution & Grading: Verify sticky pre-game lines, CLV tracking, team-name-keyed grading (neutral-site resilience), and append-only snapshot audit trail.
5. Remaining Vulnerabilities: Identify any remaining mathematical flaws, unhedged risks, or high-ROI feature opportunities.
```

## 4. File Manifest for Audit
- `reports/audit_part1_ingestion.md`: Config & Data Ingestion (`config.py`, `data_fetcher.py`).
- `reports/audit_part2_math.md`: Feature Engineering & Walk-Forward Models (`features.py`, `models.py`).
- `reports/audit_part3_execution.md`: Prediction, Risk Guards, Forward Log & Pipeline (`predict.py`, `forward_log.py`, `run_pipeline.py`).
- `reports/audit_part4_ui_and_data.md`: Dashboard UI, 5-Fold CV Metadata JSON & Graded CSV Logs (`signals.py`, `model_meta.pkl`, `historical_projections.csv`).
