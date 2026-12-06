"""Export 4 compact (~28 KB) audit files so DeepSeek reads 100% without truncation."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd

import config
from data_fetcher import get_central_now_str

logger = logging.getLogger(__name__)

AUDIT_PART1_FILE = config.REPORTS_DIR / "audit_part1_ingestion.md"
AUDIT_PART2_FILE = config.REPORTS_DIR / "audit_part2_math.md"
AUDIT_PART3_FILE = config.REPORTS_DIR / "audit_part3_execution.md"
AUDIT_PART4_FILE = config.REPORTS_DIR / "audit_part4_ui_and_data.md"
AUDIT_INDEX_FILE = config.REPORTS_DIR / "deepseek_audit_bundle.md"

AUDIT_PROMPT = """Act as an institutional Quantitative Sports Betting Researcher and Senior Python Engineer.
Audit this upgraded v3.3-hardened NCAA D-I Men's Basketball pipeline brutally and honestly.

Four compact files are provided (~28 KB each, 100% untruncated):
- audit_part1_ingestion.md: Audit prompt + config.py + data_fetcher.py
- audit_part2_math.md: features.py + models.py
- audit_part3_execution.md: predict.py + forward_log.py + run_pipeline.py
- audit_part4_ui_and_data.md: signals.py + model_meta.pkl CV JSON + latest historical_projections.csv rows

Verify all P0/P1/P2 fixes and check for ANY remaining defects:
1. Odds & Scraping: Verify source-first odds priority (no scoreboard/pickcenter mixing), removal of alternateDisplayValue fallback, strict [90,220] / [-65,65] / abs>=100 bounds, and multi-source injury + competitive-game DNP logging.
2. SOS & Train-Serve Parity: Verify _solve_sos_state parity (< snapshot_before_date), Four Factors on Margin & Totals, regime-pure nested walk-forward CV (no offseason-spanning fold), wider Ridge grid, and separate resid_mean / resid_std.
3. Execution & Guards: Verify OOD PASS (<3g), strict same-side spread+ML de-correlation, runtime guard assertions (audit_active_picks), append-only pick_history_snapshots.csv, and ML skip telemetry.
4. Remaining Risks: Identify any remaining structural flaws or quantitative risks."""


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
    Generate 4 compact Markdown audit files (~25-30 KB each) so external LLMs
    ingest 100% of source code, CV metrics, and live logs without hitting size limits.
    """
    config.ensure_directories()
    now_ct = get_central_now_str()

    # Part 1: Prompt + config.py + data_fetcher.py
    p1_lines = [
        "# Audit Part 1 — Config & ESPN Ingestion (`v3.3-hardened`)",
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

    # Part 2: features.py + models.py
    p2_lines = [
        "# Audit Part 2 — Feature Engineering & Walk-Forward Models",
        f"Generated: {now_ct}",
        "",
        *_render_code_section(("features.py", "models.py")),
    ]
    p2_text = "\n".join(p2_lines).strip() + "\n"
    AUDIT_PART2_FILE.write_text(p2_text, encoding="utf-8")

    # Part 3: predict.py + forward_log.py + run_pipeline.py
    p3_lines = [
        "# Audit Part 3 — Inference, Guards, Forward Log & Orchestrator",
        f"Generated: {now_ct}",
        "",
        *_render_code_section(("predict.py", "forward_log.py", "run_pipeline.py")),
    ]
    p3_text = "\n".join(p3_lines).strip() + "\n"
    AUDIT_PART3_FILE.write_text(p3_text, encoding="utf-8")

    # Part 4: signals.py + model_meta.pkl + compact latest CSV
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
                    "is_sweet_spot",
                    "total_pick_side",
                    "total_pick_line",
                    "total_edge_pts",
                    "ml_pick_side",
                    "ml_pick_odds",
                    "ml_edge_pct",
                    "ml_model_prob",
                    "actual_away_pts",
                    "actual_home_pts",
                    "spread_result",
                    "spread_units",
                    "total_result",
                    "total_units",
                    "ml_result",
                    "ml_units",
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
        "# DeepSeek Audit Files (4-Part Compact Split)\n\n"
        f"Updated: {now_ct}\n\n"
        "Upload these 4 compact files together into DeepSeek (all <=30 KB each):\n"
        f"1. `reports/audit_part1_ingestion.md` ({len(p1_text) / 1024.0:.1f} KB — Prompt, `config.py`, `data_fetcher.py`)\n"
        f"2. `reports/audit_part2_math.md` ({len(p2_text) / 1024.0:.1f} KB — `features.py`, `models.py`)\n"
        f"3. `reports/audit_part3_execution.md` ({len(p3_text) / 1024.0:.1f} KB — `predict.py`, `forward_log.py`, `run_pipeline.py`)\n"
        f"4. `reports/audit_part4_ui_and_data.md` ({len(p4_text) / 1024.0:.1f} KB — `signals.py`, CV JSON, graded CSV)\n"
    )
    AUDIT_INDEX_FILE.write_text(index_text, encoding="utf-8")
    logger.info(
        "Exported 4-part DeepSeek audit files (%.1f / %.1f / %.1f / %.1f KB).",
        len(p1_text) / 1024.0,
        len(p2_text) / 1024.0,
        len(p3_text) / 1024.0,
        len(p4_text) / 1024.0,
    )
    return AUDIT_PART1_FILE
