"""End-to-end orchestrator for the NCAA Division I Men's Basketball Quant Pipeline."""

from __future__ import annotations

import argparse
import logging

import pandas as pd

import config
from data_fetcher import (
    fetch_di_teams,
    fetch_injuries,
    fetch_todays_slate,
    get_eastern_today,
    sync_historical_games,
)
from export_audit import export_audit_bundle
from forward_log import grade_historical_projections, upsert_todays_projections
from models import models_need_retrain, train_and_evaluate_models
from predict import generate_slate_predictions
from signals import render_dashboard

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main(force_retrain: bool = False, force_backfill: bool = False) -> None:
    """Execute full daily CBB data sync, training, grading, inference, and reporting."""
    config.ensure_directories()
    today_et = get_eastern_today().isoformat()
    logger.info("Starting NCAA CBB Quantitative Pipeline for %s (ET)...", today_et)

    # 1. Authoritative D-I team directory (numeric ESPN team_id keyed)
    di_teams = fetch_di_teams()

    # 2. Real historical completed games backfill / incremental update
    hist_df = sync_historical_games(di_teams=di_teams, force_full=force_backfill)
    if hist_df.empty:
        raise RuntimeError("Historical ESPN dataset is empty; cannot train or predict.")

    # 3. Train / refresh models if artifacts missing, version changed, or new games arrived
    if force_retrain or models_need_retrain(hist_df):
        train_and_evaluate_models(hist_df)
    else:
        logger.info("Using up-to-date persisted models (%s).", config.MODEL_META_FILE)

    # 4. Grade any completed prior forward-logged picks
    log_df = grade_historical_projections(hist_df)

    # 5. Fetch today's Eastern D-I slate + parallel pickcenter fallback & injuries
    slate_df, summary_injuries = fetch_todays_slate(target_date=today_et, di_teams=di_teams)

    if slate_df.empty:
        inj_df = pd.DataFrame()
        pred_df = pd.DataFrame()
        logger.info("No D-I games on today's slate (%s).", today_et)
    else:
        slate_team_ids = set(slate_df["home_team_id"].astype(str)) | set(
            slate_df["away_team_id"].astype(str)
        )
        inj_df = fetch_injuries(
            slate_team_ids=slate_team_ids,
            summary_injuries=summary_injuries,
        )
        pred_df = generate_slate_predictions(hist_df, slate_df, inj_df=inj_df)
        log_df = upsert_todays_projections(pred_df, hist_df)

    # 6. Render mobile-first dashboard simultaneously to README.md & reports/cbb_signals.md
    render_dashboard(pred_df=pred_df, log_df=log_df, inj_df=inj_df, slate_date_et=today_et)

    # 7. Export self-contained DeepSeek audit bundle (non-fatal if skipped)
    try:
        export_audit_bundle()
    except Exception as exc:
        logger.warning("Audit bundle export failed: %s", exc)

    logger.info("NCAA CBB Quantitative Pipeline completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NCAA CBB Quant Pipeline")
    parser.add_argument("--retrain", action="store_true", help="Force model retraining")
    parser.add_argument("--backfill", action="store_true", help="Force full historical resync")
    args = parser.parse_args()
    main(force_retrain=args.retrain, force_backfill=args.backfill)
