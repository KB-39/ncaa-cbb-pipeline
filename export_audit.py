"""Export compact multi-part audit files and complete project handoff guide."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd

import config
from data_fetcher import get_central_now_str

logger = logging.getLogger(__name__)

AUDIT_HANDOFF_FILE = config.REPORTS_DIR / "audit_master_handoff.md"
AUDIT_PART1_FILE = config.REPORTS_DIR / "audit_part1_ingestion.md"
AUDIT_PART2_FILE = config.REPORTS_DIR / "audit_part2_math.md"
AUDIT_PART3_FILE = config.REPORTS_DIR / "audit_part3_execution.md"
AUDIT_PART4_FILE = config.REPORTS_DIR / "audit_part4_ui_and_data.md"
AUDIT_INDEX_FILE = config.REPORTS_DIR / "deepseek_audit_bundle.md"

AUDIT_PROMPT = """Act as an elite Quantitative Sports Betting Researcher, Senior Statistician, and Principal Python Engineer.
Audit this production-grade NCAA D-I Men's Basketball quantitative prediction pipeline brutally and honestly.

Check every single item below across the provided files:
1. Data Integrity & Leakage: Verify .shift(1), point-in-time SOS solver parity (_solve_sos_state), trailing league baselines, 7-day schedule fatigue, open/current odds extraction, and regime-pure walk-forward validation. Confirm zero lookahead bias or train-serve skew.
2. Mathematical Formulation: Verify 40-min/2-half/OT possession formulas, HCA-neutralized SOS, shot-quality & 3PT% luck regression, transitioning D-I priors, schedule-strength interaction, venue-specific HCA, team volatility tracking, anti-symmetric Margin RidgeCV with concave precision shrinkage, era-centered 40-min regulation Totals with decoupled pace/efficiency horizons, 2-component Regulation+OT mixture CDF, Power-method de-vigging, Probit Bayesian ML updating, and 6-feature heteroscedastic sigma.
3. Injury & Availability Coverage: Verify full-season player minutes + AST extraction, share_in_rating decay vs multi-game unlisted DNPs, CBS/Covers/ESPN team-endpoint merging with exact athlete_id resolution, and Google News RSS News Watch alerts.
4. Odds & Risk Guards: Verify source-first odds selection, line bounds [-65, 65] / [90, 220], buy-game caps (>16.5 pt), divergence caps, toxic adverse-steam guards (spread & total), juice-adjusted edge floors, de-correlation rules, fractional Kelly sizing, and runtime guard assertions.
5. Execution & Grading: Verify sticky pre-game lines, immutable locked signals, CLV tracking, ID/team-keyed grading (neutral-site resilience), and append-only snapshot audit trail."""


def _render_code_section(files: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for fname in files:
        fpath = config.BASE_DIR / fname
        out.append(f"### File: `{fname}`")
        if fpath.exists():
            out.append("```python")
            out.append(fpath.read_text(encoding="utf-8").rstrip())
            out.append("```")
        else:
            out.append(f"_Missing: {fname}_")
        out.append("")
    return out


def export_audit_bundle(max_csv_rows: int = 60) -> Path:
    """
    Generate compact Markdown audit files and a master handoff document
    reflecting active pipeline constants and validation outputs.
    """
    config.ensure_directories()
    now_ct = get_central_now_str()

    # 1. Master Handoff Guide
    handoff_lines = [
        "# NCAA D-I CBB Quant Pipeline — Master Handoff & Audit Guide",
        f"Generated: {now_ct} · Model Version: `{config.MODEL_VERSION}`",
        "",
        "## 1. Project Background & System Architecture",
        "- **Target:** Automated prediction of NCAA Division I Men's Basketball Spreads, Dedicated Totals, and +EV Moneylines.",
        "- **Data Source:** Free, unblocked ESPN Public API (`site.api.espn.com`) capturing all ~362 D-I programs (`groups=50&limit=400`), plus fail-safe CBS Sports / Covers injury fallbacks and Google News RSS Watch.",
        "- **Automation:** Fully autonomous cloud execution via GitHub Actions (`.github/workflows/cbb_pipeline.yml`, 5 scheduled CST runs + manual dispatch).",
        "",
        "## 2. Key Mathematical Specifications",
        f"- **Regulation Math:** {config.REGULATION_GAME_MINUTES:.1f} minutes regulation ({config.REGULATION_TEAM_MINUTES:.1f} team minutes), {config.REGULATION_HALF_COUNT} halves. Overtime adds {config.OT_PERIOD_TEAM_MINUTES:.0f} team minutes per period.",
        f"- **Possessions & Pace:** `POSS = {config.POSSESSION_COEFFICIENT:.2f} * (FGA - OREB + TOV + {config.FTA_POSSESSION_WEIGHT:.3f} * FTA)`. Pace normalized to 40 minutes.",
        f"- **SOS & Shot Quality:** {config.SOS_ITERATIONS}-pass Point-in-Time HCA-Neutralized Iterative KenPom solver + {config.FOUR_FACTOR_SOS_ITERATIONS}-pass SOS Four Factors (including 2P%, 3PA rate, steal rate, foul rate) strictly enforcing `date < game_date`.",
        f"- **Shot-Quality & 3P% Luck Regression:** Separates sticky 2P% and 3PA rate from Bayesian-shrunk 3P% (`off_prior={config.PRIOR_OFF_FG3A_WEIGHT:.0f}`, `def_prior={config.PRIOR_DEF_FG3A_WEIGHT:.0f}`) to expose offensive/defensive luck gaps.",
        "- **Contextual Features & Schedule Strength:** Point-in-time opponent SOS differential (`opp_sos_diff`), early-season uncertainty schedule interaction (`early_unc_x_sos_diff`), and empirical venue HCA residual bonus (`home_venue_hca_bonus`).",
        "- **Team Volatility & 6-Feature Sigma:** Tracks shrunk empirical team-level error volatility (`team_vol_mean`), driving the 6-feature heteroscedastic sigma model.",
        f"- **Blowout Soft-Cap & Transition Priors:** Garbage-time margins damped above {config.BLOWOUT_CAP_MARGIN:.1f} points inside SOS solver; zero-history D-I transition schools penalized `-{config.TRANSITION_DI_ORTG_PENALTY:.1f}/+{config.TRANSITION_DI_DRTG_PENALTY:.1f}` pts/100 poss.",
        f"- **Prior Season Carryover:** `{config.PRIOR_SEASON_CARRYOVER_DECAY:.2f}` efficiency decay with `{config.PRIOR_GAMES_WEIGHT:.1f}` prior games weight.",
        f"- **Anti-Symmetric Margin Model & Concave Precision:** `model_margin.pkl` (`fit_intercept=False`, `with_mean=False`, RidgeCV) enforcing exact `f(A, B) = -f(B, A)` on neutral courts with smooth concave saturation (`tanh(edge / {config.SPREAD_CONCAVE_SCALE:.1f})`) on large outlier edges.",
        f"- **Toxic Steam Guards:** Rejects picks if sharp market money moves >= `{config.MAX_ADVERSE_SPREAD_STEAM_PTS:.1f}` pts (spreads) or >= `{config.MAX_ADVERSE_TOTAL_STEAM_PTS:.1f}` pts (totals) against our position from open to current.",
        f"- **Era-Centered Regulation Totals & OT Mixture:** `model_total.pkl` trains on `target_reg_total_pts - lg_tot_base` with decoupled horizons (`{int(config.TOTAL_EFF_SEASON_WEIGHT * 100)}/{int(config.TOTAL_EFF_RECENT10_WEIGHT * 100)}` efficiency, `{int(config.TOTAL_PACE_SEASON_WEIGHT * 100)}/{int(config.TOTAL_PACE_RECENT10_WEIGHT * 100)}/{int(config.TOTAL_PACE_RECENT5_WEIGHT * 100)}` pace), `abs_est_margin` blowout slowdown, and exact 2-component Regulation+OT mixture (`base_p={config.OT_BASE_PROB_CLOSE:.3f}`, `scale={config.OT_PROB_SCALE_MARGIN:.1f}`, `avg_ot={config.OT_AVG_ADDED_PTS:.1f}`, `extra_sig={config.OT_EXTRA_SIGMA:.1f}`).",
        "- **Validation Engine:** Regime-Pure Walk-Forward CV across S2026 Early, S2026 Late, and S2027 Active (zero folds cross the offseason).",
        f"- **Calibration & Heteroscedastic Sigma:** `apply_cv_resid_bias_live={config.APPLY_CV_RESID_BIAS_LIVE}` (no double-counted CV lag drift on full refits) + 6-feature out-of-fold Ridge variance estimator.",
        f"- **Spread & Total Guards:** Spread edge >= `{config.SPREAD_EDGE_THRESHOLD:.1f}` pts (`{config.SPREAD_EDGE_SIGMA_MULT:.2f} * sigma`), max divergence `{config.SPREAD_MAX_SANE_EDGE:.1f}` pts, buy-game cap `{config.MAX_ACTIVE_BOOK_SPREAD:.1f}` pts, juice-adjusted edge >= `{config.MIN_SPREAD_EDGE_PCT:.1f}%`; Totals edge >= `{config.TOTAL_EDGE_THRESHOLD:.1f}` pts (`{config.TOTAL_EDGE_SIGMA_MULT:.2f} * sigma_reg`) & >= `{config.MIN_TOTAL_EDGE_PCT:.1f}%` via OT-Mixture CDF.",
        f"- **Moneyline Risk Controls:** Power-method de-vigging + Probit Bayesian updating (`w={config.ML_POSTERIOR_WEIGHT:.2f}`) centered on juice-adjusted fair spread, bounds `[{config.ML_MAX_CHALK_ODDS}, +{config.ML_MAX_DOG_ODDS}]`, min win prob `{config.ML_MIN_WIN_PROB:.0%}`, min edge `{config.ML_EDGE_THRESHOLD:.1%}`, spread gap `>= {config.ML_MIN_SPREAD_GAP:.1f}`, divergence-guarded, de-correlated from spreads, with `{config.KELLY_FRACTION:.2f}x` Kelly sizing (cap `{config.MAX_STAKE_UNITS:.2f}u`).",
        f"- **Multi-Source Injuries & Full-Season DNP Tracking:** ESPN summary + `/teams/{{id}}/injuries` + global `/injuries` + CBS Sports & Covers fallback scrapers + full-season player minutes/assists (`share_in_rating` decay, Ghost filter `>= {config.INJURY_GHOST_MIN_TEAM_GAMES}`g, 2-tier DNP `{config.RECENT_DNP_1G_MULT:.2f}x` 1g / `{config.RECENT_DNP_MULTI_MULT:.2f}x` 2+g, `>={config.RECENT_DNP_MIN_MPG:.0f} MPG`, `>={config.RECENT_DNP_MIN_PPG:.1f} PPG` or `>={config.RECENT_DNP_MIN_APG:.1f} APG`, cap `{config.INJURY_MAX_GAME_IMPACT_PTS:.1f}p`) + `{config.NEWS_WATCH_LOOKBACK_HOURS:.0f}h` Google News RSS Watch on active plays.",
        "- **Integrity & Grading:** Source-first coherent odds selection, immutable locked pre-game triggers, runtime guard assertions (`audit_active_picks`), ID/name-keyed grading, and Closing Line Value (`CLV`) tracking.",
        "",
        "## 3. Master Audit Prompt for Auditor AI",
        "```text",
        AUDIT_PROMPT,
        "```",
        "",
        "## 4. File Manifest for Audit",
        "- `reports/audit_part1_ingestion.md`: Config & Data Ingestion (`config.py`, `data_fetcher.py`).",
        "- `reports/audit_part2_math.md`: Feature Engineering & Walk-Forward Models (`features.py`, `models.py`).",
        "- `reports/audit_part3_execution.md`: Prediction, Risk Guards, Forward Log & Pipeline (`predict.py`, `forward_log.py`, `run_pipeline.py`).",
        "- `reports/audit_part4_ui_and_data.md`: Dashboard UI, CV Metadata JSON & Graded CSV Logs (`signals.py`, `model_meta.pkl`, `historical_projections.csv`).",
    ]
    handoff_text = "\n".join(handoff_lines).strip() + "\n"
    AUDIT_HANDOFF_FILE.write_text(handoff_text, encoding="utf-8")

    # 2. Part 1: Prompt + config.py + data_fetcher.py
    p1_lines = [
        f"# Audit Part 1 — Config & ESPN Ingestion (`{config.MODEL_VERSION}`)",
        f"Generated: {now_ct}",
        "",
        "## Audit Prompt",
        "```text",
        AUDIT_PROMPT,
        "```",
        "",
        *_render_code_section(("config.py", "data_fetcher.py")),
    ]
    p1_text = "\n".join(p1_lines).strip() + "\n"
    AUDIT_PART1_FILE.write_text(p1_text, encoding="utf-8")

    # 3. Part 2: features.py + models.py
    p2_lines = [
        "# Audit Part 2 — Feature Engineering & Walk-Forward Models",
        f"Generated: {now_ct}",
        "",
        *_render_code_section(("features.py", "models.py")),
    ]
    p2_text = "\n".join(p2_lines).strip() + "\n"
    AUDIT_PART2_FILE.write_text(p2_text, encoding="utf-8")

    # 4. Part 3: predict.py + forward_log.py + run_pipeline.py
    p3_lines = [
        "# Audit Part 3 — Inference, Guards, Forward Log & Orchestrator",
        f"Generated: {now_ct}",
        "",
        *_render_code_section(("predict.py", "forward_log.py", "run_pipeline.py")),
    ]
    p3_text = "\n".join(p3_lines).strip() + "\n"
    AUDIT_PART3_FILE.write_text(p3_text, encoding="utf-8")

    # 5. Part 4: signals.py + model_meta.pkl + compact latest CSV
    p4_lines = [
        "# Audit Part 4 — Dashboard UI, CV Metadata & Graded CSV",
        f"Generated: {now_ct}",
        "",
        *_render_code_section(("signals.py",)),
        "## Model Metadata & Regime-Pure Nested Walk-Forward CV (`models/model_meta.pkl`)",
    ]
    if config.MODEL_META_FILE.exists():
        try:
            meta = joblib.load(config.MODEL_META_FILE)
            p4_lines.append("```json")
            p4_lines.append(json.dumps(meta, indent=2, default=str))
            p4_lines.append("```")
        except Exception as exc:
            p4_lines.append(f"_Failed to load model_meta.pkl: {exc}_")
    else:
        p4_lines.append("_model_meta.pkl not found._")
    p4_lines.append("")

    p4_lines.append("## Forward Projections & Graded Logs (`data/historical_projections.csv`)")
    if config.PROJECTIONS_LOG_FILE.exists():
        try:
            df = pd.read_csv(config.PROJECTIONS_LOG_FILE, dtype={"game_id": str})
            compact_cols = [
                c
                for c in (
                    "game_date",
                    "model_version",
                    "game_state",
                    "away_team_name",
                    "home_team_name",
                    "proj_home_margin",
                    "proj_total_pts",
                    "book_spread",
                    "book_total",
                    "odds_provider",
                    "lines_captured",
                    "spread_pick_side",
                    "spread_pick_line",
                    "spread_edge_pts",
                    "spread_cover_prob",
                    "spread_edge_pct",
                    "is_sweet_spot",
                    "total_pick_side",
                    "total_pick_line",
                    "total_edge_pts",
                    "total_cover_prob",
                    "total_edge_pct",
                    "ml_pick_side",
                    "ml_pick_odds",
                    "ml_edge_pct",
                    "ml_model_prob",
                    "actual_away_pts",
                    "actual_home_pts",
                    "spread_result",
                    "spread_units",
                    "spread_cover_margin",
                    "total_result",
                    "total_units",
                    "total_cover_margin",
                    "ml_result",
                    "ml_units",
                    "ml_win_margin",
                    "spread_clv",
                    "total_clv",
                    "ml_clv",
                    "graded",
                )
                if c in df.columns
            ]
            sub = df[compact_cols].tail(max_csv_rows)
            p4_lines.append(f"Total logged rows: {len(df)} (showing latest {len(sub)})")
            p4_lines.append("```csv")
            p4_lines.append(sub.to_csv(index=False).strip())
            p4_lines.append("```")
        except Exception as exc:
            p4_lines.append(f"_Failed to read historical_projections.csv: {exc}_")
    else:
        p4_lines.append("_historical_projections.csv not created yet._")

    p4_text = "\n".join(p4_lines).strip() + "\n"
    AUDIT_PART4_FILE.write_text(p4_text, encoding="utf-8")

    index_text = (
        "# DeepSeek & External AI Audit Files\n\n"
        f"Updated: {now_ct}\n\n"
        "Files available for full audit:\n"
        f"0. `reports/audit_master_handoff.md` ({len(handoff_text) / 1024.0:.1f} KB — Master Project Overview & Historical Context)\n"
        f"1. `reports/audit_part1_ingestion.md` ({len(p1_text) / 1024.0:.1f} KB — Config & Data Ingestion)\n"
        f"2. `reports/audit_part2_math.md` ({len(p2_text) / 1024.0:.1f} KB — Features & Walk-Forward Models)\n"
        f"3. `reports/audit_part3_execution.md` ({len(p3_text) / 1024.0:.1f} KB — Inference, Guards & Forward Log)\n"
        f"4. `reports/audit_part4_ui_and_data.md` ({len(p4_text) / 1024.0:.1f} KB — Dashboard UI, CV JSON & Graded CSV)\n"
    )
    AUDIT_INDEX_FILE.write_text(index_text, encoding="utf-8")
    logger.info("Exported master handoff and 4 audit files successfully.")
    return AUDIT_HANDOFF_FILE
