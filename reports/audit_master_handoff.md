# NCAA D-I CBB Quant Pipeline — Master Handoff & Audit Guide
Generated: Dec 12, 2026 10:58 AM CST · Model Version: `4.1-production`

## 1. Project Background & System Architecture
- **Target:** Automated prediction of NCAA Division I Men's Basketball Spreads, Dedicated Totals, and +EV Moneylines.
- **Data Source:** Free, unblocked ESPN Public API (`site.api.espn.com`) capturing all ~362 D-I programs (`groups=50&limit=400`).
- **Automation:** Fully autonomous cloud execution via GitHub Actions (`.github/workflows/cbb_pipeline.yml`).

## 2. Key Mathematical Specifications
- **Regulation Math:** 40.0 minutes regulation (200.0 team minutes), 2 halves. Overtime adds 25 team minutes per period.
- **Possessions & Pace:** `POSS = 0.96 * (FGA - OREB + TOV + 0.475 * FTA)`. Pace normalized to 40 minutes.
- **Opponent-Adjusted Efficiency & Four Factors (SOS):** 10-pass Point-in-Time HCA-Neutralized Iterative KenPom solver + 6-pass SOS Four Factors strictly enforcing `date < game_date`.
- **Tempo SOS:** Damped additive inverse (`game_pace + 0.85 * (game_pace - opp_pace)`).
- **Blowout Soft-Cap:** Garbage-time margins damped above 32.0 points inside SOS solver.
- **Prior Season Carryover:** `0.42` efficiency decay with `5.5` prior games weight.
- **Anti-Symmetric Margin Model:** Single `model_margin.pkl` (`fit_intercept=False`, `with_mean=False`) trained directly on `target_home_margin` with multiplicative KenPom, SOS-adjusted Four Factors, and FTA-weighted `ft_pct_diff`.
- **Dedicated Totals Model:** `model_total.pkl` trained on `target_total_pts` with `45% Season + 35% 10G + 20% 5G` feature horizon.
- **Validation Engine:** Regime-Pure Nested Walk-Forward CV across S2026 Early, S2026 Late, and S2027 Active (zero folds cross the offseason).
- **Calibration & Heteroscedastic Sigma:** Home-court vs. neutral residual bias (`0.0` forced on neutral courts) + out-of-fold Ridge variance estimator.
- **Spread & Total Guards:** Spread edge >= `4.3` pts (`0.36 * sigma`), max divergence `7.4` pts, buy-game cap `18.0` pts, juice-adjusted edge >= `3.5%`; Totals edge >= `5.0` pts & >= `1.5%`.
- **Moneyline Risk Controls:** `55%` Model / `45%` Market no-vig blend, max chalk odds `-165`, min win prob `50%`, divergence-guarded & de-correlated from spread picks.
- **Injury & DNP Watch:** ESPN summary, `/teams/{id}/injuries`, and global `/injuries` with active-return clearance, Ghost filter (`>= 3` games), multi-game decay (`0.72`), and Rotation DNP Watch (`>=20 MPG`, `>=8 PPG`, impact mult `0.00`).
- **Integrity & Grading:** Source-first coherent odds selection, immutable locked pre-game triggers, runtime guard assertions (`audit_active_picks`), ID/name-keyed grading, and Closing Line Value (`CLV`) tracking.

## 3. Master Audit Prompt for Auditor AI
```text
Act as an elite Quantitative Sports Betting Researcher, Senior Statistician, and Principal Python Engineer.
Audit this production-grade NCAA D-I Men's Basketball quantitative prediction pipeline brutally and honestly.

Check every single item below across the provided files:
1. Data Integrity & Leakage: Verify .shift(1), point-in-time SOS solver parity (_solve_sos_state), trailing league baselines, and regime-pure nested walk-forward validation. Confirm zero lookahead bias or train-serve skew.
2. Mathematical Formulation: Verify 40-min/2-half/OT possession formulas, HCA-neutralized SOS, tempo adjustment, opponent-adjusted Four Factors, anti-symmetric margin model, heteroscedastic sigma, and probability calibration.
3. Odds & Risk Guards: Verify source-first odds selection, line bounds [-65, 65] / [90, 220], buy-game caps (>18 pt), divergence caps, juice-adjusted edge floors, de-vigged ML blending, de-correlation rules, and runtime guard assertions.
4. Execution & Grading: Verify sticky pre-game lines, immutable locked signals, CLV tracking, ID/team-keyed grading (neutral-site resilience), and append-only snapshot audit trail.
5. Remaining Vulnerabilities: Identify any remaining mathematical flaws, unhedged risks, or high-ROI feature opportunities.
```

## 4. File Manifest for Audit
- `reports/audit_part1_ingestion.md`: Config & Data Ingestion (`config.py`, `data_fetcher.py`).
- `reports/audit_part2_math.md`: Feature Engineering & Walk-Forward Models (`features.py`, `models.py`).
- `reports/audit_part3_execution.md`: Prediction, Risk Guards, Forward Log & Pipeline (`predict.py`, `forward_log.py`, `run_pipeline.py`).
- `reports/audit_part4_ui_and_data.md`: Dashboard UI, CV Metadata JSON & Graded CSV Logs (`signals.py`, `model_meta.pkl`, `historical_projections.csv`).
