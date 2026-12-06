"""Symmetric Margin + Totals models with 5-Fold Date-Strict Walk-Forward CV."""

from __future__ import annotations

import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler

import config
from data_fetcher import get_central_now_str
from features import (
    MARGIN_FEATURE_COLS,
    TOTAL_FEATURE_COLS,
    build_historical_matchup_frame,
)

logger = logging.getLogger(__name__)

_RIDGE_ALPHAS = np.logspace(0.0, 4.0, 35)


class QuantBlendModel:
    """
    Configurable StandardScaler+RidgeCV / HistGradientBoostingRegressor blend
    supporting recency sample weights without Pipeline metadata routing traps.
    """

    def __init__(self, ridge_weight: float = 1.0) -> None:
        self.ridge_weight = float(ridge_weight)
        self.scaler = StandardScaler()
        self.ridge = RidgeCV(alphas=_RIDGE_ALPHAS)
        self.hgbr = HistGradientBoostingRegressor(
            max_iter=200,
            max_depth=4,
            learning_rate=0.045,
            min_samples_leaf=45,
            l2_regularization=3.0,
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
        if self.ridge_weight < 1.0:
            self.hgbr.fit(X_arr, y_arr, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        p_ridge = self.ridge.predict(self.scaler.transform(X_arr))
        if self.ridge_weight >= 1.0:
            return p_ridge
        p_hgbr = self.hgbr.predict(X_arr)
        return self.ridge_weight * p_ridge + (1.0 - self.ridge_weight) * p_hgbr


def apply_spread_shrinkage(
    raw_home_pts: np.ndarray | pd.Series | float,
    raw_away_pts: np.ndarray | pd.Series | float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Symmetric spread adjustment preserving exact mean total and:
        proj_home_pts - proj_away_pts == proj_home_margin == -proj_spread
    When SPREAD_SHRINKAGE_FACTOR == 1.0, acts as an exact identity transform.
    """
    h = np.asarray(raw_home_pts, dtype=float)
    a = np.asarray(raw_away_pts, dtype=float)

    factor = float(config.SPREAD_SHRINKAGE_FACTOR)
    if factor >= 1.0:
        return h, a

    raw_margin = h - a
    abs_margin = np.abs(raw_margin)
    thresh = float(config.SPREAD_SHRINKAGE_THRESHOLD)

    excess = np.maximum(0.0, abs_margin - thresh)
    shrunk_abs = np.where(abs_margin > thresh, thresh + factor * excess, abs_margin)
    reduction = np.maximum(0.0, abs_margin - shrunk_abs)
    signed_adj = np.sign(raw_margin) * 0.5 * reduction
    return h - signed_adj, a + signed_adj


def _compute_recency_weights(dates: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(dates)
    days_ago = (dt.max() - dt).dt.days.to_numpy(dtype=float)
    return np.exp(-days_ago / float(config.RECENCY_HALF_LIFE_DAYS))


def _evaluate_rolling_walk_forward(
    train_df: pd.DataFrame,
    n_folds: int = 5,
) -> dict[str, Any]:
    """
    Date-strict rolling-origin walk-forward CV across the second half of history.
    Zero same-day overlap between train (< fold_start) and val (>= fold_start).
    """
    unique_dates = sorted(train_df["game_date"].unique().tolist())
    n_dates = len(unique_dates)
    eval_start_idx = max(10, n_dates // 2)
    eval_dates = unique_dates[eval_start_idx:]
    fold_chunks = np.array_split(eval_dates, n_folds)

    weight_grid = (1.0, 0.85, 0.55)
    margin_preds: dict[float, list[np.ndarray]] = {w: [] for w in weight_grid}
    total_preds: dict[float, list[np.ndarray]] = {w: [] for w in weight_grid}
    actual_margins: list[np.ndarray] = []
    actual_totals: list[np.ndarray] = []
    fold_summaries: list[dict[str, Any]] = []

    for f_idx, f_dates in enumerate(fold_chunks, start=1):
        if len(f_dates) == 0:
            continue
        f_start = str(f_dates[0])
        f_end = str(f_dates[-1])

        f_tr = train_df[train_df["game_date"] < f_start]
        f_val = train_df[(train_df["game_date"] >= f_start) & (train_df["game_date"] <= f_end)]
        if len(f_tr) < 100 or len(f_val) == 0:
            continue

        sw = _compute_recency_weights(f_tr["game_date"])
        X_tr_m, y_tr_m = f_tr[MARGIN_FEATURE_COLS].to_numpy(float), f_tr["target_home_margin"].to_numpy(float)
        X_val_m, y_val_m = f_val[MARGIN_FEATURE_COLS].to_numpy(float), f_val["target_home_margin"].to_numpy(float)

        X_tr_t, y_tr_t = f_tr[TOTAL_FEATURE_COLS].to_numpy(float), f_tr["target_total_pts"].to_numpy(float)
        X_val_t, y_val_t = f_val[TOTAL_FEATURE_COLS].to_numpy(float), f_val["target_total_pts"].to_numpy(float)

        scaler_m = StandardScaler().fit(X_tr_m)
        ridge_m = RidgeCV(alphas=_RIDGE_ALPHAS).fit(scaler_m.transform(X_tr_m), y_tr_m, sample_weight=sw)
        hgbr_m = HistGradientBoostingRegressor(
            max_iter=200, max_depth=4, learning_rate=0.045, min_samples_leaf=45, l2_regularization=3.0, random_state=42
        ).fit(X_tr_m, y_tr_m, sample_weight=sw)
        pm_r = ridge_m.predict(scaler_m.transform(X_val_m))
        pm_h = hgbr_m.predict(X_val_m)

        scaler_t = StandardScaler().fit(X_tr_t)
        ridge_t = RidgeCV(alphas=_RIDGE_ALPHAS).fit(scaler_t.transform(X_tr_t), y_tr_t, sample_weight=sw)
        hgbr_t = HistGradientBoostingRegressor(
            max_iter=200, max_depth=4, learning_rate=0.045, min_samples_leaf=45, l2_regularization=3.0, random_state=42
        ).fit(X_tr_t, y_tr_t, sample_weight=sw)
        pt_r = ridge_t.predict(scaler_t.transform(X_val_t))
        pt_h = hgbr_t.predict(X_val_t)

        for w in weight_grid:
            margin_preds[w].append(w * pm_r + (1.0 - w) * pm_h)
            total_preds[w].append(w * pt_r + (1.0 - w) * pt_h)

        actual_margins.append(y_val_m)
        actual_totals.append(y_val_t)

        fold_summaries.append(
            {
                "fold": f_idx,
                "start_date": f_start,
                "end_date": f_end,
                "n_train": int(len(f_tr)),
                "n_val": int(len(f_val)),
                "ridge_spread_mae": round(float(mean_absolute_error(y_val_m, pm_r)), 2),
                "ridge_total_mae": round(float(mean_absolute_error(y_val_t, pt_r)), 2),
                "blend55_total_mae": round(float(mean_absolute_error(y_val_t, 0.55 * pt_r + 0.45 * pt_h)), 2),
            }
        )

    y_m_all = np.concatenate(actual_margins)
    y_t_all = np.concatenate(actual_totals)

    margin_maes = {w: float(mean_absolute_error(y_m_all, np.concatenate(margin_preds[w]))) for w in weight_grid}
    total_maes = {w: float(mean_absolute_error(y_t_all, np.concatenate(total_preds[w]))) for w in weight_grid}

    best_w_m = min(weight_grid, key=lambda w: margin_maes[w])
    best_w_t = min(weight_grid, key=lambda w: total_maes[w])

    best_pm = np.concatenate(margin_preds[best_w_m])
    best_pt = np.concatenate(total_preds[best_w_t])

    spread_mae = float(margin_maes[best_w_m])
    spread_rmse = float(root_mean_squared_error(y_m_all, best_pm))
    spread_sigma = float(np.clip(spread_rmse, 8.5, 14.5))

    total_mae = float(total_maes[best_w_t])
    total_rmse = float(root_mean_squared_error(y_t_all, best_pt))
    total_sigma = float(np.clip(total_rmse, 10.0, 17.5))

    non_tie = y_m_all != 0.0
    y_bin = (y_m_all[non_tie] > 0.0).astype(int)
    p_win = np.clip(norm.cdf(best_pm[non_tie] / spread_sigma), 0.01, 0.99)
    winner_acc = float(np.mean((best_pm[non_tie] > 0.0) == (y_m_all[non_tie] > 0.0)))
    oos_log_loss = float(log_loss(y_bin, p_win, labels=[0, 1]))
    oos_brier = float(brier_score_loss(y_bin, p_win))

    return {
        "best_margin_ridge_weight": float(best_w_m),
        "best_total_ridge_weight": float(best_w_t),
        "spread_sigma": round(spread_sigma, 4),
        "total_sigma": round(total_sigma, 4),
        "cv_metrics": {
            "n_oos_games": int(len(y_m_all)),
            "val_start_date": fold_summaries[0]["start_date"],
            "val_end_date": fold_summaries[-1]["end_date"],
            "spread_mae": round(spread_mae, 2),
            "spread_rmse": round(spread_rmse, 2),
            "ridge_only_spread_mae": round(margin_maes[1.0], 2),
            "total_mae": round(total_mae, 2),
            "total_rmse": round(total_rmse, 2),
            "ridge_only_total_mae": round(total_maes[1.0], 2),
            "winner_acc": round(winner_acc, 4),
            "log_loss": round(oos_log_loss, 4),
            "brier_score": round(oos_brier, 4),
        },
        "cv_folds": fold_summaries,
    }


def train_and_evaluate_models(hist_df: pd.DataFrame) -> dict[str, Any]:
    """
    Evaluate 5-fold date-strict walk-forward CV, select optimal Ridge vs Ensemble
    weights per target, and refit production models on all real completed games.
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
        set(MARGIN_FEATURE_COLS)
        | set(TOTAL_FEATURE_COLS)
        | {"target_home_pts", "target_away_pts", "target_total_pts", "target_home_margin"}
    )
    train_df = train_df.dropna(subset=required_cols).sort_values(
        ["game_date", "tipoff_utc", "game_id"]
    ).reset_index(drop=True)

    if len(train_df) < 150:
        raise ValueError(f"Insufficient completed training games ({len(train_df)} rows).")

    cv_info = _evaluate_rolling_walk_forward(train_df, n_folds=5)
    w_m = cv_info["best_margin_ridge_weight"]
    w_t = cv_info["best_total_ridge_weight"]

    full_weights = _compute_recency_weights(train_df["game_date"])
    model_margin = QuantBlendModel(ridge_weight=w_m).fit(
        train_df[MARGIN_FEATURE_COLS], train_df["target_home_margin"], sample_weight=full_weights
    )
    model_total = QuantBlendModel(ridge_weight=w_t).fit(
        train_df[TOTAL_FEATURE_COLS], train_df["target_total_pts"], sample_weight=full_weights
    )

    meta: dict[str, Any] = {
        "model_version": config.MODEL_VERSION,
        "n_train_games": int(len(train_df)),
        "latest_game_date": str(train_df["game_date"].max()),
        "trained_at_ct": get_central_now_str(),
        "margin_feature_cols": MARGIN_FEATURE_COLS,
        "total_feature_cols": TOTAL_FEATURE_COLS,
        "margin_ridge_weight": w_m,
        "total_ridge_weight": w_t,
        "spread_sigma": cv_info["spread_sigma"],
        "total_sigma": cv_info["total_sigma"],
        "cv_metrics": cv_info["cv_metrics"],
        "cv_folds": cv_info["cv_folds"],
        "ridge_alphas": {
            "margin": float(model_margin.ridge.alpha_),
            "total": float(model_total.ridge.alpha_),
        },
    }

    joblib.dump(model_margin, config.MODEL_MARGIN_FILE)
    joblib.dump(model_total, config.MODEL_TOTAL_FILE)
    joblib.dump(meta, config.MODEL_META_FILE)

    cvm = cv_info["cv_metrics"]
    logger.info(
        "Trained CBB (%s) on %d games | 5-Fold OOS Spread MAE=%.2f (w_ridge=%.2f, sigma=%.2f) | Total MAE=%.2f (w_ridge=%.2f) | SU=%.1f%% | LogLoss=%.4f",
        config.MODEL_VERSION,
        len(train_df),
        cvm["spread_mae"],
        w_m,
        cv_info["spread_sigma"],
        cvm["total_mae"],
        w_t,
        cvm["winner_acc"] * 100.0,
        cvm["log_loss"],
    )
    return meta


def load_models() -> tuple[QuantBlendModel, QuantBlendModel, dict[str, Any]]:
    """Load persisted symmetric Margin model, Dedicated Total model, and metadata."""
    model_margin = joblib.load(config.MODEL_MARGIN_FILE)
    model_total = joblib.load(config.MODEL_TOTAL_FILE)
    meta = joblib.load(config.MODEL_META_FILE)
    return model_margin, model_total, meta


def models_need_retrain(hist_df: pd.DataFrame) -> bool:
    """Return True if artifacts missing, model version upgraded, or new games exist."""
    required = (
        config.MODEL_MARGIN_FILE,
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
