"""Export a single self-contained Markdown audit bundle for DeepSeek / external review."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd

import config
from data_fetcher import get_central_now_str

logger = logging.getLogger(__name__)

AUDIT_BUNDLE_FILE = config.REPORTS_DIR / "deepseek_audit_bundle.md"

SOURCE_FILES = (
    "config.py",
    "data_fetcher.py",
    "features.py",
    "models.py",
    "predict.py",
    "forward_log.py",
    "signals.py",
    "run_pipeline.py",
)

AUDIT_PROMPT = """Act as an institutional Quantitative Sports Betting Researcher and Senior Python Engineer.
Audit this complete NCAA Division I Men's Basketball pipeline brutally and honestly—do NOT sugarcoat anything.

Check every single item below against the actual code, model metadata, and graded results included below:
1. Data & Leakage Audit: Verify whether .shift(1), point-in-time iterative KenPom SOS, trailing league averages, Four Factors, or chronological walk-forward validation have ANY subtle look-ahead leakage or train-serve skew.
2. Basketball & Spread/Totals Math: Verify the 40-min/2-half/OT possession formulas, HCA-neutralized SOS math, damped additive tempo inverse, symmetric spread shrinkage, and whether RidgeCV + HistGradientBoostingRegressor compresses extreme spreads or introduces OVER/UNDER bias.
3. Odds, EV & Grading Audit: Verify ESPN odds extraction, abs(val)>=100 guard, sticky pre-game lines, market-blended ML EV math, de-correlated spread/ML rules, and historical_projections.csv grading and payout units.
4. Root-Cause Diagnosis: Given the live graded results in historical_projections.csv and today's slate, identify structural flaws, missing features (e.g., team-roster injuries, rotation DNPs, momentum deltas, HGBR extrapolation limits), and propose concrete mathematical improvements (no bandaids)."""


def export_audit_bundle(max_csv_rows: int = 160) -> Path:
    """
    Generate reports/deepseek_audit_bundle.md containing the audit prompt,
    model metadata, recent forward-logged projections CSV, and full source code.
    """
    config.ensure_directories()
    parts: list[str] = [
        "# NCAA D-I CBB Quant Pipeline — Complete Audit Bundle",
        f"Generated: {get_central_now_str()}",
        "",
        "## Audit Prompt (Paste or Reference This)",
        "```text",
        AUDIT_PROMPT,
        "```",
        "",
    ]

    # 1. Model Metadata
    parts.append("## 1. Model Metadata (`models/model_meta.pkl`)")
    if config.MODEL_META_FILE.exists():
        try:
            meta = joblib.load(config.MODEL_META_FILE)
            parts.append("```json")
            parts.append(json.dumps(meta, indent=2, default=str))
            parts.append("```")
        except Exception as exc:
            parts.append(f"_Failed to load model_meta.pkl: {exc}_")
    else:
        parts.append("_model_meta.pkl not found yet._")
    parts.append("")

    # 2. Forward Projections & Graded Results CSV
    parts.append("## 2. Forward Log & Graded History (`data/historical_projections.csv`)")
    if config.PROJECTIONS_LOG_FILE.exists():
        try:
            df = pd.read_csv(config.PROJECTIONS_LOG_FILE, dtype={"game_id": str})
            parts.append(f"Total logged rows: {len(df)} (showing latest {min(len(df), max_csv_rows)})")
            parts.append("```csv")
            parts.append(df.tail(max_csv_rows).to_csv(index=False).strip())
            parts.append("```")
        except Exception as exc:
            parts.append(f"_Failed to read historical_projections.csv: {exc}_")
    else:
        parts.append("_historical_projections.csv not created yet._")
    parts.append("")

    # 3. Complete Python Codebase
    parts.append("## 3. Complete Python Source Code")
    parts.append("")
    for fname in SOURCE_FILES:
        fpath = config.BASE_DIR / fname
        parts.append(f"### File: `{fname}`")
        if fpath.exists():
            parts.append("```python")
            parts.append(fpath.read_text(encoding="utf-8").rstrip())
            parts.append("```")
        else:
            parts.append(f"_Missing: {fname}_")
        parts.append("")

    bundle_text = "\n".join(parts).strip() + "\n"
    AUDIT_BUNDLE_FILE.write_text(bundle_text, encoding="utf-8")
    logger.info("Exported single-file DeepSeek audit bundle to %s (%.1f KB).", AUDIT_BUNDLE_FILE, len(bundle_text) / 1024.0)
    return AUDIT_BUNDLE_FILE
