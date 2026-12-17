# NCAA D-I CBB Quant Pipeline — Master Handoff & Audit Guide
Generated: Dec 17, 2026 12:53 PM CST · Model Version: `4.5-production`

## 1. Project Background & System Architecture
- **Target:** Automated prediction of NCAA Division I Men's Basketball Spreads, Dedicated Totals, and +EV Moneylines.
- **Data Source:** Free, unblocked ESPN Public API (`site.api.espn.com`) capturing all ~362 D-I programs (`groups=50&limit=400`).
- **Automation:** Fully autonomous cloud execution via GitHub Actions (`.github/workflows/cbb_pipeline.yml`).

## 2. Key Mathematical Specifications
- **Regulation Math:** 40.0 minutes regulation (200.0 team minutes), 2 halves. Overtime adds 25 team minutes per period.
- **Possessions & Pace:** `POSS = 0.96 * (FGA - OREB + TOV + 0.475 * FTA)`. Pace normalized to 40 minutes.
- **Recency-Weighted SOS & Shot Quality:** 10-pass Point-in-Time HCA-Neutralized Iterative KenPom solver + 6-pass SOS Four Factors (including 2P%, 3PA rate, steal rate, foul rate) with exponential decay (`half_life=0d`) and `0.00` 3PT luck damping strictly enforcing `date < game_date`.
- **Shot-Quality & 3P% Luck Regression:** Separates sticky 2P% and 3PA rate from Bayesian-shrunk 3P% (`off_prior=220`, `def_prior=420`) to expose offensive/defensive luck gaps.
- **Tempo SOS & Fatigue:** Damped additive inverse (`game_pace + 0.85 * (game_pace - opp_pace)`), tempo mismatch spread, and pre-game 7-day workload density.
- **Blowout Soft-Cap & Transition Priors:** Garbage-time margins damped above 32.0 points inside SOS solver; zero-history D-I transition schools penalized `-7.0/+7.0` pts/100 poss.
- **Prior Season Carryover:** `0.42` efficiency decay with `5.5` prior games weight.
- **Anti-Symmetric Margin Model:** `model_margin.pkl` (`fit_intercept=False`, `with_mean=False`, unclipped RidgeCV + odd-augmented HGBR) enforcing exact `f(A, B) = -f(B, A)` on neutral courts.
- **Margin-Coupled Swap-Invariant Totals:** `model_total.pkl` trained on `target_total_pts` with `60% Season + 25% 10G + 15% 5G` horizon, `abs_est_margin` blowout slowdown, and `close_game_intensity` fouling/OT curve.
- **Validation Engine:** Regime-Pure Nested Walk-Forward CV across S2026 Early, S2026 Late, and S2027 Active (zero folds cross the offseason).
- **Calibration & Heteroscedastic Sigma:** Home-court vs. neutral residual bias (`0.0` forced on neutral courts) + 5-feature out-of-fold Ridge variance estimator.
- **Spread & Total Guards:** Spread edge >= `4.3` pts (`0.36 * sigma`), max divergence `7.4` pts, buy-game cap `16.5` pts, juice-adjusted edge >= `3.5%`; Totals edge >= `7.0` pts (`0.42 * sigma`) & >= `4.0%`.
- **Moneyline Risk Controls:** `45%` Model / `55%` Market no-vig blend, bounds `[-135, +220]`, min win prob `42%`, min edge `4.5%`, spread gap `>= 3.0`, divergence-guarded & de-correlated from spread picks.
- **Injury & DNP Watch:** ESPN summary, `/teams/{id}/injuries`, and global `/injuries` with active-return clearance, Ghost filter (`>= 3` games), multi-game decay (`0.72`), and Rotation DNP Watch (`>=20 MPG`, `>=8 PPG`, impact mult `0.35`).
- **Integrity & Grading:** Source-first coherent odds selection, immutable locked pre-game triggers, runtime guard assertions (`audit_active_picks`), ID/name-keyed grading, and Closing Line Value (`CLV`) tracking.

## 3. Master Audit Prompt for Auditor AI
```text
Act as an elite Quantitative Sports Betting Researcher, Senior Statistician, and Principal Python Engineer.
Audit this production-grade NCAA D-I Men's Basketball quantitative prediction pipeline brutally and honestly.

Check every single item below across the provided files:
1. Data Integrity & Leakage: Verify .shift(1), point-in-time SOS solver parity (_solve_sos_state), trailing league baselines, 7-day schedule fatigue, and regime-pure nested walk-forward validation. Confirm zero lookahead bias or train-serve skew.
2. Mathematical Formulation: Verify 40-min/2-half/OT possession formulas, HCA-neutralized & recency-weighted SOS, shot-quality eFG% & 3PT% luck regression, transitioning D-I priors, anti-symmetric Margin QuantBlend, margin-coupled swap-invariant Totals, 5-feature heteroscedastic sigma, and probability calibration.
3. Odds & Risk Guards: Verify source-first odds selection, line bounds [-65, 65] / [90, 220], buy-game caps (>16.5 pt), divergence caps, juice-adjusted edge floors, de-vigged ML sniping bounds, de-correlation rules, and runtime guard assertions.
4. Execution & Grading: Verify sticky pre-game lines, immutable locked signals, CLV tracking, ID/team-keyed grading (neutral-site resilience), and append-only snapshot audit trail.
5. Remaining Vulnerabilities: Identify any remaining mathematical flaws, unhedged risks, or high-ROI feature opportunities.
```

## 4. File Manifest for Audit
- `reports/audit_part1_ingestion.md`: Config & Data Ingestion (`config.py`, `data_fetcher.py`).
- `reports/audit_part2_math.md`: Feature Engineering & Walk-Forward Models (`features.py`, `models.py`).
- `reports/audit_part3_execution.md`: Prediction, Risk Guards, Forward Log & Pipeline (`predict.py`, `forward_log.py`, `run_pipeline.py`).
- `reports/audit_part4_ui_and_data.md`: Dashboard UI, CV Metadata JSON & Graded CSV Logs (`signals.py`, `model_meta.pkl`, `historical_projections.csv`).
