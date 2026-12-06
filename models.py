"""Hybrid RidgeCV + HistGradientBoosting ensemble training & walk-forward CV."""

from __future__ import annotations

import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

import config
from data_fetcher import get_central_now_str
from features import (
    SPREAD_FEATURE_COLS,
    TOTAL_FEATURE_COLS,
    build_historical_matchup_frame,
)

logger = logging.getLogger(__name__)

_RIDGE_ALPHAS = np.logspace(-1.0, 4.0, 35)


class QuantBlendModel:
    """
    Stacked 55% StandardScaler+RidgeCV / 45% HistGradientBoostingRegressor ensemble
    supporting recency sample weights cleanly without Pipeline metadata routing traps.
    """

    def __init__(self, ridge_weight: float = 0.55) -> None:
        self.ridge_weight = float(ridge_weight)
        self.scaler = StandardScaler()
        self.ridge = RidgeCV(alphas=_RIDGE_ALPHAS)
        self.hgbr = HistGradientBoostingRegressor(
            max_iter=220,
            max_depth=4,
            learning_rate=0.045,
            min_samples_leaf=45,
            l2_regularization=2.5,
            random_state=42,
        )

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "QuantBlendModel":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        X_scaled = self.scaler.fit_transform(X_arr)
        self.ridge.fit(X_scaled, y_arr, sample_weight=sample_weight)
        self.hgbr.fit(X_arr, y_arr, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        X_scaled = self.scaler.transform(X_arr)
        p_ridge = self.ridge.predict(X_scaled)
        p_hgbr = self.hgbr.predict(X_arr)
        return self.ridge_weight * p_ridge + (1.0 - self.ridge_weight) * p_hgbr

    def predict_ridge_only(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        return self.ridge.predict(self.scaler.transform(X_arr))


def apply_spread_shrinkage(
    raw_home_pts: np.ndarray | pd.Series | float,
    raw_away_pts: np.ndarray | pd.Series | float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply symmetric Bayesian shrinkage only on extreme D-I spread gaps (> 26.0 pts).
    Preserves mean total and guarantees:
        proj_home_pts - proj_away_pts == proj_home_margin == -proj_spread
    """
    h = np.asarray(raw_home_pts, dtype=float)
    a = np.asarray(raw_away_pts, dtype=float)

    raw_margin = h - a
    abs_margin = np.abs(raw_margin)
    thresh = float(config.SPREAD_SHRINKAGE_THRESHOLD)
    factor = float(config.SPREAD_SHRINKAGE_FACTOR)

    excess = np.maximum(0.0, abs_margin - thresh)
    shrunk_abs = np.where(abs_margin > thresh, thresh + factor * excess, abs_margin)
    reduction = np.maximum(0.0, abs_margin - shrunk_abs)
    signed_adj = np.sign(raw_margin) * 0.5 * reduction

    proj_home = h - signed_adj
    proj_away = a + signed_adj
    return proj_home, proj_away


def _compute_recency_weights(dates: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(dates)
    days_ago = (dt.max() - dt).dt.days.to_numpy(dtype=float)
    return np.exp(-days_ago / float(config.RECENCY_HALF_LIFE_DAYS))


def train_and_evaluate_models(hist_df: pd.DataFrame) -> dict[str, Any]:
    """
    Train Spread (Home/Away) and Dedicated Totals ensembles on real ESPN D-I history.
    Evaluates strictly out-of-sample via chronological time-ordered split before
    refitting production models on all completed games.
    """
    config.ensure_directories()
    matchups = build_historical_matchup_frame(hist_df)
    if matchups.empty:
        raise ValueError("Cannot train models: historical matchup dataset is empty.")

    train_df = matchups[
        (matchups["home_n_prev"] >= config.MIN_TRAINING_GAMES_PLAYED)
        & (matchups["away_n_prev"] >= config.MIN_TRAINING_GAMES_PLAYED)
    ].copy()

    required_cols = list(
        set(SPREAD_FEATURE_COLS)
        | set(TOTAL_FEATURE_COLS)
        | {"target_home_pts", "target_away_pts", "target_total_pts", "target_home_margin"}
    )
    train_df = train_df.dropna(subset=required_cols).sort_values(
        ["game_date", "tipoff_utc", "game_id"]
    ).reset_index(drop=True)

    if len(train_df) < 100:
        raise ValueError(f"Insufficient completed training games ({len(train_df)} rows).")

    # Chronological 75% / 25% walk-forward validation split (zero future leakage)
    split_idx = int(len(train_df) * 0.75)
    cv_train = train_df.iloc[:split_idx]
    cv_val = train_df.iloc[split_idx:]
    cv_weights = _compute_recency_weights(cv_train["game_date"])

    cv_home = QuantBlendModel().fit(
        cv_train[SPREAD_FEATURE_COLS], cv_train["target_home_pts"], sample_weight=cv_weights
    )
    cv_away = QuantBlendModel().fit(
        cv_train[SPREAD_FEATURE_COLS], cv_train["target_away_pts"], sample_weight=cv_weights
    )
    cv_total = QuantBlendModel().fit(
        cv_train[TOTAL_FEATURE_COLS], cv_train["target_total_pts"], sample_weight=cv_weights
    )

    val_raw_h = cv_home.predict(cv_val[SPREAD_FEATURE_COLS])
    val_raw_a = cv_away.predict(cv_val[SPREAD_FEATURE_COLS])
    val_proj_h, val_proj_a = apply_spread_shrinkage(val_raw_h, val_raw_a)
    val_proj_margin = val_proj_h - val_proj_a
    val_proj_total = cv_total.predict(cv_val[TOTAL_FEATURE_COLS])

    actual_margin = cv_val["target_home_margin"].to_numpy(dtype=float)
    actual_total = cv_val["target_total_pts"].to_numpy(dtype=float)
    actual_h = cv_val["target_home_pts"].to_numpy(dtype=float)
    actual_a = cv_val["target_away_pts"].to_numpy(dtype=float)

    spread_mae = float(mean_absolute_error(actual_margin, val_proj_margin))
    spread_sigma = float(np.clip(root_mean_squared_error(actual_margin, val_proj_margin), 8.5, 14.5))
    total_mae = float(mean_absolute_error(actual_total, val_proj_total))
    total_sigma = float(np.clip(root_mean_squared_error(actual_total, val_proj_total), 10.0, 17.5))

    ridge_margin = cv_home.predict_ridge_only(cv_val[SPREAD_FEATURE_COLS]) - cv_away.predict_ridge_only(
        cv_val[SPREAD_FEATURE_COLS]
    )
    ridge_spread_mae = float(mean_absolute_error(actual_margin, ridge_margin))

    non_tie = actual_margin != 0.0
    winner_acc = float(
        np.mean((val_proj_margin[non_tie] > 0.0) == (actual_margin[non_tie] > 0.0))
    ) if non_tie.any() else 0.0

    # Production refit on 100% of completed historical games with recency weighting
    full_weights = _compute_recency_weights(train_df["game_date"])
    model_home = QuantBlendModel().fit(
        train_df[SPREAD_FEATURE_COLS], train_df["target_home_pts"], sample_weight=full_weights
    )
    model_away = QuantBlendModel().fit(
        train_df[SPREAD_FEATURE_COLS], train_df["target_away_pts"], sample_weight=full_weights
    )
    model_total = QuantBlendModel().fit(
        train_df[TOTAL_FEATURE_COLS], train_df["target_total_pts"], sample_weight=full_weights
    )

    meta: dict[str, Any] = {
        "model_version": config.MODEL_VERSION,
        "n_train_games": int(len(train_df)),
        "n_val_games": int(len(cv_val)),
        "latest_game_date": str(train_df["game_date"].max()),
        "trained_at_ct": get_central_now_str(),
        "spread_feature_cols": SPREAD_FEATURE_COLS,
        "total_feature_cols": TOTAL_FEATURE_COLS,
        "spread_sigma": round(spread_sigma, 4),
        "total_sigma": round(total_sigma, 4),
        "cv_metrics": {
            "val_start_date": str(cv_val["game_date"].min()),
            "val_end_date": str(cv_val["game_date"].max()),
            "home_mae": round(float(mean_absolute_error(actual_h, val_proj_h)), 2),
            "away_mae": round(float(mean_absolute_error(actual_a, val_proj_a)), 2),
            "spread_mae": round(spread_mae, 2),
            "ridge_only_spread_mae": round(ridge_spread_mae, 2),
            "total_mae": round(total_mae, 2),
            "winner_acc": round(winner_acc, 4),
        },
        "ridge_alphas": {
            "home": float(model_home.ridge.alpha_),
            "away": float(model_away.ridge.alpha_),
            "total": float(model_total.ridge.alpha_),
        },
    }

    joblib.dump(model_home, config.MODEL_HOME_FILE)
    joblib.dump(model_away, config.MODEL_AWAY_FILE)
    joblib.dump(model_total, config.MODEL_TOTAL_FILE)
    joblib.dump(meta, config.MODEL_META_FILE)

    logger.info(
        "Trained CBB ensemble (%s) on %d games | Val Spread MAE=%.2f (Ridge-only=%.2f, sigma=%.2f) | Val Total MAE=%.2f | Winner=%.1f%%",
        config.MODEL_VERSION,
        len(train_df),
        spread_mae,
        ridge_spread_mae,
        spread_sigma,
        total_mae,
        winner_acc * 100.0,
    )
    return meta


def load_models() -> tuple[QuantBlendModel, QuantBlendModel, QuantBlendModel, dict[str, Any]]:
    """Load persisted Home, Away, Dedicated Total ensemble models and metadata."""
    model_home = joblib.load(config.MODEL_HOME_FILE)
    model_away = joblib.load(config.MODEL_AWAY_FILE)
    model_total = joblib.load(config.MODEL_TOTAL_FILE)
    meta = joblib.load(config.MODEL_META_FILE)
    return model_home, model_away, model_total, meta


def models_need_retrain(hist_df: pd.DataFrame) -> bool:
    """Return True if artifacts missing, model version upgraded, or new games exist."""
    required = (
        config.MODEL_HOME_FILE,
        config.MODEL_AWAY_FILE,
        config.MODEL_TOTAL_FILE,
        config.MODEL_META_FILE,
    )
    if any(not p.exists() for p in required):
        return True
    try:
        meta = joblib.load(config.MODEL_META_FILE)
        if meta.get("model_version") != config.MODEL_VERSION:
            return True
        latest_hist = str(hist_df["game_date"].max()) if not hist_df.empty else ""
        return latest_hist > str(meta.get("latest_game_date", ""))
    except Exception:
        return True
