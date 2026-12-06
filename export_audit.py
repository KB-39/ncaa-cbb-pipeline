"""Export compact 2-part audit files so DeepSeek reads 100% of code and data."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd

import config
from data_fetcher import get_central_now_str

logger = logging.getLogger(__name__)

AUDIT_CODE_FILE = config.REPORTS_DIR / "audit_part1_code.md"
AUDIT_DATA_FILE = config.REPORTS_DIR / "audit_part2_data.md"
AUDIT_INDEX_FILE = config.REPORTS_DIR / "deepseek_audit_bundle.md"

SOURCE_FILES = (
    "config.py",
    "data_fetcher.py",
    "features.py",
    "models.py",
    "predict.py",
    "forward_log.py",
    "signals.py",
    "run_pipeline.py",
    "export_audit.py",
)

AUDIT_PROMPT = """Act as an institutional Quantitative Sports Betting Researcher and Senior Python Engineer.
Audit this complete NCAA Division I Men's Basketball pipeline brutally and honestly.

Two files are provided:
- audit_part1_code.md: 100% of all Python source modules (zero truncation).
- audit_part2_data.md: 5-fold date-strict walk-forward CV metrics, live metadata, and graded historical_projections.csv.

Check every single item below against the actual code and data:
1. Data & Leakage Audit: Verify .shift(1), point-in-time iterative SOS (strictly date < game_date), trailing league baselines, Four Factors, and 5-fold date-strict rolling-origin CV.
2. Basketball & Spread/Totals Math: Verify 40-min/2-half/OT possession formulas, HCA-neutralized SOS, damped additive pace adjustment, direct symmetric margin + total reconstruction, and absence of artificial tail compression.
3. Odds, EV & Grading Audit: Verify coherent single-book extraction (no .american line fallback), abs(val)>=100 guard, sticky pre-game lines, conditional maturity-scaled uncertainty, de-vigged blended ML EV, de-correlated spread/ML rules, and grading/push/unit math.
4. Concrete Remaining Risks: Identify any remaining structural flaws or feature gaps and propose mathematical improvements (no bandaids)."""


def export_audit_bundle(max_csv_rows: int = 120) -> Path:
    """
    Generate reports/audit_part1_code.md and reports/audit_part2_data.md
    so external LLMs (DeepSeek) can read 100% of the codebase without truncation.
    """
    config.ensure_directories()
    now_ct = get_central_now_str()

    # 1. Part 1: Prompt + 100% of Python Source Code
    code_parts: list[str] = [
        "# NCAA D-I CBB Quant Pipeline — Audit Part 1 (Complete Source Code)",
        f"Generated: {now_ct}",
        "",
        "## Audit Prompt",
        "```text",
        AUDIT_PROMPT,
        "```",
        "",
        "## Complete Python Source Code",
        "",
    ]
    for fname in SOURCE_FILES:
        fpath = config.BASE_DIR / fname
        code_parts.append(f"### File: `{fname}`")
        if fpath.exists():
            code_parts.append("```python")
            code_parts.append(fpath.read_text(encoding="utf-8").rstrip())
            code_parts.append("```")
        else:
            code_parts.append(f"_Missing: {fname}_")
        code_parts.append("")

    code_text = "\n".join(code_parts).strip() + "\n"
    AUDIT_CODE_FILE.write_text(code_text, encoding="utf-8")

    # 2. Part 2: Model Metadata + Compact Graded History
    data_parts: list[str] = [
        "# NCAA D-I CBB Quant Pipeline — Audit Part 2 (Metrics & Graded Logs)",
        f"Generated: {now_ct}",
        "",
        "## 1. Model Metadata & 5-Fold Walk-Forward CV (`models/model_meta.pkl`)",
    ]
    if config.MODEL_META_FILE.exists():
        try:
            meta = joblib.load(config.MODEL_META_FILE)
            data_parts.append("```json")
            data_parts.append(json.dumps(meta, indent=2, default=str))
            data_parts.append("```")
        except Exception as exc:
            data_parts.append(f"_Failed to load model_meta.pkl: {exc}_")
    else:
        data_parts.append("_model_meta.pkl not found._")
    data_parts.append("")

    data_parts.append("## 2. Forward Projections & Graded Results (`data/historical_projections.csv`)")
    if config.PROJECTIONS_LOG_FILE.exists():
        try:
            df = pd.read_csv(config.PROJECTIONS_LOG_FILE, dtype={"game_id": str})
            compact_cols = [
                c
                for c in (
                    "game_date",
                    "game_state",
                    "away_team_name",
                    "home_team_name",
                    "proj_home_margin",
                    "proj_total_pts",
                    "book_spread",
                    "book_total",
                    "odds_provider",
                    "spread_pick_side",
                    "spread_pick_line",
                    "spread_pick_juice",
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
            data_parts.append(f"Total logged rows: {len(df)} (showing latest {len(sub)})")
            data_parts.append("```csv")
            data_parts.append(sub.to_csv(index=False).strip())
            data_parts.append("```")
        except Exception as exc:
            data_parts.append(f"_Failed to read historical_projections.csv: {exc}_")
    else:
        data_parts.append("_historical_projections.csv not created yet._")

    data_text = "\n".join(data_parts).strip() + "\n"
    AUDIT_DATA_FILE.write_text(data_text, encoding="utf-8")

    # 3. Lightweight Index File
    index_text = (
        "# DeepSeek Audit Files (2-Part Split)\n\n"
        f"Updated: {now_ct}\n\n"
        "Upload **both** files below into DeepSeek so nothing gets truncated:\n"
        f"1. `reports/audit_part1_code.md` ({len(code_text) / 1024.0:.1f} KB — 100% of Python code + audit prompt)\n"
        f"2. `reports/audit_part2_data.md` ({len(data_text) / 1024.0:.1f} KB — 5-fold CV metadata + graded CSV)\n"
    )
    AUDIT_INDEX_FILE.write_text(index_text, encoding="utf-8")
    logger.info(
        "Exported 2-part DeepSeek audit files: part1=%.1f KB, part2=%.1f KB.",
        len(code_text) / 1024.0,
        len(data_text) / 1024.0,
    )
    return AUDIT_CODE_FILE
