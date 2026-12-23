# NCAA D-I CBB Quant Pipeline — Master Handoff & Audit Guide
Generated: Dec 23, 2026 12:20 AM CST · Model Version: `5.2-production`

## 1. Project Background & System Architecture
- **Target:** Automated prediction of NCAA Division I Men's Basketball Spreads, Dedicated Totals, and +EV Moneylines.
- **Data Source:** Free, unblocked ESPN Public API (`site.api.espn.com`) capturing all ~362 D-I programs (`groups=50&limit=400`), plus fail-safe CBS Sports / Covers injury fallbacks and Google News RSS Watch.
- **Automation:** Fully autonomous cloud execution via GitHub Actions (`.github/workflows/cbb_pipeline.yml`, 5 scheduled CST runs + manual dispatch).

## 2. Key Mathematical Specifications
- **Regulation Math:** 40.0 minutes regulation (200.0 team minutes), 2 halves. Overtime adds 25 team minutes per period.
- **Possessions & Pace:** `POSS = 0.96 * (FGA - OREB + TOV + 0.475 * FTA)`. Pace normalized to 40 minutes.
- **SOS & Shot Quality:** 10-pass Point-in-Time HCA-Neutralized Iterative KenPom solver + 6-pass SOS Four Factors (including 2P%, 3PA rate, steal rate, foul rate) strictly enforcing `date < game_date`.
- **Shot-Quality & 3P% Luck Regression:** Separates sticky 2P% and 3PA rate from Bayesian-shrunk 3P% (`off_prior=220`, `def_prior=420`) to expose offensive/defensive luck gaps.
- **Contextual Features & Schedule Strength:** Point-in-time opponent SOS differential (`opp_sos_diff`), early-season uncertainty schedule interaction (`early_unc_x_sos_diff`), and empirical venue HCA residual bonus (`home_venue_hca_bonus`).
- **Team Volatility & 6-Feature Sigma:** Tracks shrunk empirical team-level error volatility (`team_vol_mean`), driving the 6-feature heteroscedastic sigma model.
- **Blowout Soft-Cap & Transition Priors:** Garbage-time margins damped above 32.0 points inside SOS solver; zero-history D-I transition schools penalized `-7.0/+7.0` pts/100 poss.
- **Prior Season Carryover:** `0.42` efficiency decay with `5.5` prior games weight.
- **Anti-Symmetric Margin Model & Concave Precision:** `model_margin.pkl` (`fit_intercept=False`, `with_mean=False`, RidgeCV) enforcing exact `f(A, B) = -f(B, A)` on neutral courts with smooth concave saturation (`tanh(edge / 7.5)`) on large outlier edges.
- **Toxic Steam Guards:** Rejects picks if sharp market money moves >= `1.5` pts (spreads) or >= `2.0` pts (totals) against our position from open to current.
- **Era-Centered Regulation Totals & OT Mixture:** `model_total.pkl` trains on `target_reg_total_pts - lg_tot_base` with decoupled horizons (`70/30` efficiency, `60/25/15` pace), `abs_est_margin` blowout slowdown, and exact 2-component Regulation+OT mixture (`base_p=0.085`, `scale=10.0`, `avg_ot=16.5`, `extra_sig=6.5`).
- **Validation Engine:** Regime-Pure Walk-Forward CV across S2026 Early, S2026 Late, and S2027 Active (zero folds cross the offseason).
- **Calibration & Heteroscedastic Sigma:** `apply_cv_resid_bias_live=False` (no double-counted CV lag drift on full refits) + 6-feature out-of-fold Ridge variance estimator.
- **Spread & Total Guards:** Spread edge >= `4.3` pts (`0.36 * sigma`), max divergence `7.4` pts, buy-game cap `16.5` pts, juice-adjusted edge >= `3.5%`; Totals edge >= `6.0` pts (`0.38 * sigma_reg`) & >= `3.0%` via OT-Mixture CDF.
- **Moneyline Risk Controls:** Power-method de-vigging + Probit Bayesian updating (`w=0.22`) centered on juice-adjusted fair spread, bounds `[-220, +300]`, min win prob `35%`, min edge `2.5%`, spread gap `>= 3.0`, divergence-guarded, de-correlated from spreads, with `0.25x` Kelly sizing (cap `1.00u`).
- **Multi-Source Injuries & Full-Season DNP Tracking:** ESPN summary + `/teams/{id}/injuries` + global `/injuries` + CBS Sports & Covers fallback scrapers + full-season player minutes/assists (`share_in_rating` decay, Ghost filter `>= 3`g, 2-tier DNP `0.40x` 1g / `1.00x` 2+g, `>=18 MPG`, `>=7.5 PPG` or `>=3.5 APG`, cap `5.0p`) + `48h` Google News RSS Watch on active plays.
- **Integrity & Grading:** Source-first coherent odds selection, immutable locked pre-game triggers, runtime guard assertions (`audit_active_picks`), ID/name-keyed grading, and Closing Line Value (`CLV`) tracking.

## 3. Master Audit Prompt for Auditor AI
```text
Act as an elite Quantitative Sports Betting Researcher, Senior Statistician, and Principal Python Engineer.
Audit this production-grade NCAA D-I Men's Basketball quantitative prediction pipeline brutally and honestly.

Check every single item below across the provided files:
1. Data Integrity & Leakage: Verify .shift(1), point-in-time SOS solver parity (_solve_sos_state), trailing league baselines, 7-day schedule fatigue, open/current odds extraction, and regime-pure walk-forward validation. Confirm zero lookahead bias or train-serve skew.
2. Mathematical Formulation: Verify 40-min/2-half/OT possession formulas, HCA-neutralized SOS, shot-quality & 3PT% luck regression, transitioning D-I priors, schedule-strength interaction, venue-specific HCA, team volatility tracking, anti-symmetric Margin RidgeCV with concave precision shrinkage, era-centered 40-min regulation Totals with decoupled pace/efficiency horizons, 2-component Regulation+OT mixture CDF, Power-method de-vigging, Probit Bayesian ML updating, and 6-feature heteroscedastic sigma.
3. Injury & Availability Coverage: Verify full-season player minutes + AST extraction, share_in_rating decay vs multi-game unlisted DNPs, CBS/Covers/ESPN team-endpoint merging with exact athlete_id resolution, and Google News RSS News Watch alerts.
4. Odds & Risk Guards: Verify source-first odds selection, line bounds [-65, 65] / [90, 220], buy-game caps (>16.5 pt), divergence caps, toxic adverse-steam guards (spread & total), juice-adjusted edge floors, de-correlation rules, fractional Kelly sizing, and runtime guard assertions.
5. Execution & Grading: Verify sticky pre-game lines, immutable locked signals, CLV tracking, ID/team-keyed grading (neutral-site resilience), and append-only snapshot audit trail.
```

## 4. File Manifest for Audit
- `reports/audit_part1_ingestion.md`: Config & Data Ingestion (`config.py`, `data_fetcher.py`).
- `reports/audit_part2_math.md`: Feature Engineering & Walk-Forward Models (`features.py`, `models.py`).
- `reports/audit_part3_execution.md`: Prediction, Risk Guards, Forward Log & Pipeline (`predict.py`, `forward_log.py`, `run_pipeline.py`).
- `reports/audit_part4_ui_and_data.md`: Dashboard UI, CV Metadata JSON & Graded CSV Logs (`signals.py`, `model_meta.pkl`, `historical_projections.csv`).
