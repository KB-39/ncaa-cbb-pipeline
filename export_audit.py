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
1. Data Integrity & Leakage: Verify .shift(1), point-in-time SOS solver parity (_solve_sos_state), trailing league baselines, and regime-pure 5-fold walk-forward validation. Confirm zero lookahead bias or train-serve skew.
2. Mathematical Formulation: Verify 40-min/2-half/OT possession formulas, HCA-neutralized SOS, damped additive tempo adjustment, symmetric margin model, Four Factors differential features, and probability calibration.
3. Odds & Risk Guards: Verify source-first odds selection, line bounds [-65, 65] / [90, 220], buy-game caps (>18 pt), divergence caps (>8.5 pt), de-vigged ML blending, de-correlation rules, and automated runtime guard assertions.
4. Execution & Grading: Verify sticky pre-game lines, CLV tracking, team-name-keyed grading (neutral-site resilience), and append-only snapshot audit trail.
5. Remaining Vulnerabilities: Identify any remaining mathematical flaws, unhedged risks, or high-ROI feature opportunities."""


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
    Generate compact Markdown audit files (~25-30 KB each) and a master handoff
    document so any external LLM ingests 100% of context, code, and validation data.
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
        "- **Data Source:** Free, unblocked ESPN Public API (`site.api.espn.com`) capturing all ~362 D-I programs (`groups=50&limit=400`).",
        "- **Automation:** Fully autonomous cloud execution via GitHub Actions (`.github/workflows/cbb_pipeline.yml`).",
        "",
        "## 2. Key Mathematical Specifications",
        "- **Regulation Math:** 40.0 minutes regulation (200.0 team minutes), 2 halves. Overtime adds 25 team minutes per period (`team_min = 200 + max(0, periods - 2) * 25`).",
        "- **Possessions & Pace:** `POSS = 0.96 * (FGA - OREB + TOV + 0.475 * FTA)`. Pace normalized to 40 minutes.",
        "- **Opponent-Adjusted Efficiency (SOS):** 10-pass Point-in-Time HCA-Neutralized Iterative KenPom solver (`_solve_sos_state`) strictly enforcing `date < game_date`.",
        "- **Tempo SOS:** Damped additive inverse (`game_pace + 0.75 * (game_pace - opp_pace)`).",
        "- **Blowout Soft-Cap:** Garbage-time margins damped above 32.0 points inside SOS solver.",
        "- **Prior Season Carryover:** `0.25` decay (calibrated for high roster turnover in the NIL / transfer-portal era).",
        "- **Symmetric Margin Model:** Single `model_margin.pkl` trained directly on `target_home_margin` using symmetric differential features (`kenpom_margin`, `maturity_x_kenpom`, `anch_ortg_diff`, `anch_drtg_diff`, Four Factors differentials).",
        "- **Dedicated Totals Model:** `model_total.pkl` trained on `target_total_pts` with `45% Season + 35% 10G + 20% 5G` feature horizon.",
        "- **Validation Engine:** 5-Fold Regime-Pure Rolling Walk-Forward CV (Folds 1–4 within S2026, Fold 5 within S2027; zero folds cross the offseason).",
        "- **Residual Calibration:** Separate `spread_resid_mean` and `spread_resid_std` stored and applied to normal-CDF win and cover probabilities.",
        "- **Moneyline Risk Controls:** 55% Model / 45% Market no-vig probability blend, max chalk odds `-165`, min win prob `50%`, strictly de-correlated from spread picks.",
        "- **Injury & DNP Detection:** ESPN `/injuries`, summary headers, and per-team `/injuries` endpoints + Competitive-Game Rotation DNP Detector (`>=20 MPG`, `>=8 PPG`, missed last competitive game). Ghost Player filter sets chronic absences (`0m in 14d`) to 0.0 impact.",
        "- **Integrity & Grading:** Source-first coherent odds selection (no cross-sportsbook mixing; no `.american` line fallback), runtime guard assertions (`audit_active_picks`), team-name-keyed grading (resilient to neutral-site competitor swaps), and Closing Line Value (`CLV`) tracking.",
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
        "- `reports/audit_part4_ui_and_data.md`: Dashboard UI, 5-Fold CV Metadata JSON & Graded CSV Logs (`signals.py`, `model_meta.pkl`, `historical_projections.csv`).",
    ]
    handoff_text = "\n".join(handoff_lines).strip() + "\n"
    AUDIT_HANDOFF_FILE.write_text(handoff_text, encoding="utf-8")

    # 2. Part 1: Prompt + config.py + data_fetcher.py
    p1_lines = [
        "# Audit Part 1 — Config & ESPN Ingestion (`v3.4-verified`)",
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
