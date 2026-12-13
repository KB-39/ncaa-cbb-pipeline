"""End-to-end orchestrator for the NCAA Division I Men's Basketball Quant Pipeline."""

from __future__ import annotations

import argparse
import logging
import time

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
    t_total = time.perf_counter()
    config.ensure_directories()
    today_et = get_eastern_today().isoformat()
    logger.info("Starting NCAA CBB Quantitative Pipeline for %s (ET)...", today_et)

    di_teams = fetch_di_teams()

    t0 = time.perf_counter()
    hist_df = sync_historical_games(di_teams=di_teams, force_full=force_backfill)
    if hist_df.empty:
        raise RuntimeError("Historical ESPN dataset is empty; cannot train or predict.")
    t_sync = time.perf_counter() - t0

    t0 = time.perf_counter()
    if force_retrain or models_need_retrain(hist_df):
        train_and_evaluate_models(hist_df)
    else:
        logger.info("Using up-to-date persisted models (%s).", config.MODEL_META_FILE)
    t_train = time.perf_counter() - t0

    log_df = grade_historical_projections(hist_df)

    t0 = time.perf_counter()
    slate_df, summary_injuries = fetch_todays_slate(target_date=today_et, di_teams=di_teams)
    t_slate = time.perf_counter() - t0

    t_inj = 0.0
    t_pred = 0.0
    pipeline_alert: str | None = None
    if slate_df.empty:
        inj_df = pd.DataFrame()
        pred_df = pd.DataFrame()
        logger.info("No D-I games on today's slate (%s).", today_et)
    else:
        slate_team_ids = set(slate_df["home_team_id"].astype(str)) | set(
            slate_df["away_team_id"].astype(str)
        )
        t0 = time.perf_counter()
        inj_df = fetch_injuries(
            slate_team_ids=slate_team_ids,
            summary_injuries=summary_injuries,
            hist_df=hist_df,
        )
        t_inj = time.perf_counter() - t0

        t0 = time.perf_counter()
        try:
            pred_df = generate_slate_predictions(hist_df, slate_df, inj_df=inj_df)
            log_df = upsert_todays_projections(pred_df, hist_df)
        except RuntimeError as exc:
            logger.critical("Guard audit failure: %s", exc)
            pipeline_alert = f"Guard Audit Alert: {exc}"
            pred_df = pd.DataFrame()
        t_pred = time.perf_counter() - t0

    render_dashboard(
        pred_df=pred_df,
        log_df=log_df,
        inj_df=inj_df,
        slate_date_et=today_et,
        pipeline_alert=pipeline_alert,
    )

    try:
        export_audit_bundle()
    except Exception as exc:
        logger.warning("Audit bundle export failed: %s", exc)

    logger.info(
        "Pipeline completed in %.1fs (sync=%.1fs, train=%.1fs, slate=%.1fs, inj=%.1fs, pred=%.1fs).",
        time.perf_counter() - t_total,
        t_sync,
        t_train,
        t_slate,
        t_inj,
        t_pred,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NCAA CBB Quant Pipeline")
    parser.add_argument("--retrain", action="store_true", help="Force model retraining")
    parser.add_argument("--backfill", action="store_true", help="Force full historical resync")
    args = parser.parse_args()
    main(force_retrain=args.retrain, force_backfill=args.backfill)
