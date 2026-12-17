"""Anti-Symmetric Ridge/HGBR QuantBlend + Full-Regime Walk-Forward CV & Heteroscedastic Sigma."""

from __future__ import annotations

import logging
import math
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, RidgeCV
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
    compute_sigma_features,
)

logger = logging.getLogger(__name__)

_RIDGE_ALPHAS = np.logspace(-1.0, 4.5, 56)
_MODEL_SCHEMA_REV = 8


class QuantBlendModel:
    """
    Configurable StandardScaler+RidgeCV / Anti-Symmetric HistGradientBoostingRegressor blend.

    When fit_intercept=False (Margin model), uses StandardScaler(with_mean=False) and
    RidgeCV(fit_intercept=False), while wrapping HGBR via anti-symmetric augmentation
    0.5 * (hgbr(X) - hgbr(-X)) so neutral-site matchups satisfy exact f(A, B) = -f(B, A).
    """

    def __init__(self, ridge_weight: float = 1.0, fit_intercept: bool = True) -> None:
        self.fit_intercept = bool(fit_intercept)
        self.ridge_weight = float(ridge_weight)
        self.scaler = StandardScaler(with_mean=self.fit_intercept)
        self.ridge = RidgeCV(alphas=_RIDGE_ALPHAS, fit_intercept=self.fit_intercept)
        self.hgbr = HistGradientBoostingRegressor(
            max_iter=150,
            max_depth=3,
            learning_rate=0.045,
            min_samples_leaf=60,
            l2_regularization=5.0,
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
        X_scaled = self.scaler.fit_transform(X_arr, sample_weight=sample_weight)
        self.ridge.fit(X_scaled, y_arr, sample_weight=sample_weight)
        if self.ridge_weight < 1.0:
            if not self.fit_intercept:
                X_aug = np.vstack([X_arr, -X_arr])
                y_aug = np.concatenate([y_arr, -y_arr])
                sw_aug = (
                    np.concatenate([sample_weight, sample_weight])
                    if sample_weight is not None
                    else None
                )
                self.hgbr.fit(X_aug, y_aug, sample_weight=sw_aug)
            else:
                self.hgbr.fit(X_arr, y_arr, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        p_ridge = self.ridge.predict(self.scaler.transform(X_arr))
        if self.ridge_weight >= 1.0:
            return p_ridge
        if not self.fit_intercept:
            p_hgbr = 0.5 * (self.hgbr.predict(X_arr) - self.hgbr.predict(-X_arr))
        else:
            p_hgbr = self.hgbr.predict(X_arr)
        return self.ridge_weight * p_ridge + (1.0 - self.ridge_weight) * p_hgbr


def apply_spread_shrinkage(
    raw_home_pts: np.ndarray | pd.Series | float,
    raw_away_pts: np.ndarray | pd.Series | float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Symmetric spread adjustment preserving exact mean total and:
        proj_home_pts - proj_away_pts == proj_home_margin == -proj_spread
    When SPREAD_SHRINKAGE_FACTOR >= 1.0, acts as an exact identity transform.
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


def _build_regime_pure_folds(train_df: pd.DataFrame) -> list[tuple[int, str, str, str]]:
    """
    Build chronological walk-forward folds strictly within single seasons so NO
    validation fold ever spans the offseason, evaluating both early & late regimes.
    """
    seasons = sorted(train_df["season"].unique().tolist())
    folds: list[tuple[int, str, str, str]] = []
    fold_num = 1

    for s_idx, s_yr in enumerate(seasons):
        s_dates = sorted(train_df.loc[train_df["season"] == s_yr, "game_date"].unique().tolist())
        if len(s_dates) < 10:
            continue
        if s_idx == 0 and len(seasons) >= 2:
            continue

        if s_idx < len(seasons) - 1:
            mid = len(s_dates) // 2
            early_slice = s_dates[:mid]
            late_slice = s_dates[mid:]
            for chunk in np.array_split(early_slice, 2):
                if len(chunk) > 0:
                    folds.append((fold_num, f"S{s_yr} Early", str(chunk[0]), str(chunk[-1])))
                    fold_num += 1
            for chunk in np.array_split(late_slice, 4):
                if len(chunk) > 0:
                    folds.append((fold_num, f"S{s_yr} Late", str(chunk[0]), str(chunk[-1])))
                    fold_num += 1
        else:
            n_sub = 2 if len(s_dates) >= 60 else 1
            for chunk in np.array_split(s_dates, n_sub):
                if len(chunk) > 0:
                    folds.append((fold_num, f"S{s_yr} Active", str(chunk[0]), str(chunk[-1])))
                    fold_num += 1

    if not folds:
        all_dates = sorted(train_df["game_date"].unique().tolist())
        eval_slice = all_dates[max(10, len(all_dates) // 2) :]
        for idx, chunk in enumerate(np.array_split(eval_slice, 4), start=1):
            if len(chunk) > 0:
                folds.append((idx, "SingleSeason", str(chunk[0]), str(chunk[-1])))
    return folds


def _fit_sigma_model(
    X_sig: np.ndarray,
    resid: np.ndarray,
    lo: float,
    hi: float,
) -> dict[str, Any]:
    """Fit positive heteroscedastic sigma estimator E[|r|]*sqrt(pi/2) via regularized Ridge."""
    scale_target = np.abs(resid) * math.sqrt(math.pi / 2.0)
    reg = Ridge(alpha=300.0).fit(X_sig, scale_target)
    return {
        "intercept": round(float(reg.intercept_), 5),
        "coef": [round(float(c), 5) for c in reg.coef_],
        "lo": float(lo),
        "hi": float(hi),
    }


def predict_sigma_from_meta(
    X_sig: np.ndarray,
    sigma_meta: dict[str, Any] | None,
    fallback_std: float,
    lo: float,
    hi: float,
) -> np.ndarray:
    """Evaluate heteroscedastic game sigma vector from persisted meta coefficients."""
    n = len(X_sig)
    if not sigma_meta or "coef" not in sigma_meta or "intercept" not in sigma_meta:
        return np.full(n, float(np.clip(fallback_std, lo, hi)), dtype=float)
    coef = np.asarray(sigma_meta["coef"], dtype=float)
    if X_sig.shape[1] != len(coef):
        return np.full(n, float(np.clip(fallback_std, lo, hi)), dtype=float)
    raw = float(sigma_meta["intercept"]) + X_sig @ coef
    return np.clip(raw, float(sigma_meta.get("lo", lo)), float(sigma_meta.get("hi", hi)))


def _evaluate_nested_walk_forward(train_df: pd.DataFrame) -> dict[str, Any]:
    """
    Regime-pure nested walk-forward CV:
    - Outer fold k evaluates strictly on games < f_start.
    - Margin model strictly enforces anti-symmetry (fit_intercept=False & odd HGBR).
    - Calibrates home-court residual bias separately from neutral sites (always 0.0).
    - Estimates 5-feature heteroscedastic spread/total sigma on OOS absolute residuals.
    """
    folds = _build_regime_pure_folds(train_df)
    weight_grid = (1.0, 0.80, 0.65)

    ridge_m_preds, ridge_t_preds = [], []
    nested_m_preds, nested_t_preds = [], []
    actual_margins, actual_totals = [], []
    is_hc_oos, x_sig_oos = [], []

    hist_m_by_w: dict[float, list[np.ndarray]] = {w: [] for w in weight_grid}
    hist_t_by_w: dict[float, list[np.ndarray]] = {w: [] for w in weight_grid}
    hist_m_true: list[np.ndarray] = []
    hist_t_true: list[np.ndarray] = []

    fold_summaries: list[dict[str, Any]] = []

    for f_idx, regime_lbl, f_start, f_end in folds:
        f_tr = train_df[train_df["game_date"] < f_start]
        f_val = train_df[(train_df["game_date"] >= f_start) & (train_df["game_date"] <= f_end)]
        if len(f_tr) < 150 or len(f_val) == 0:
            continue

        w_m_inner = 1.0
        if hist_m_true:
            y_prior_m = np.concatenate(hist_m_true)
            mae_prior_m = {w: float(mean_absolute_error(y_prior_m, np.concatenate(hist_m_by_w[w]))) for w in weight_grid}
            best_m = min(weight_grid, key=lambda w: mae_prior_m[w])
            if mae_prior_m[best_m] <= mae_prior_m[1.0] - 0.015:
                w_m_inner = best_m

        w_t_inner = 1.0
        if hist_t_true:
            y_prior_t = np.concatenate(hist_t_true)
            mae_prior_t = {w: float(mean_absolute_error(y_prior_t, np.concatenate(hist_t_by_w[w]))) for w in weight_grid}
            best_t = min(weight_grid, key=lambda w: mae_prior_t[w])
            if mae_prior_t[best_t] <= mae_prior_t[1.0] - 0.015:
                w_t_inner = best_t

        sw = _compute_recency_weights(f_tr["game_date"])
        X_tr_m, y_tr_m = f_tr[MARGIN_FEATURE_COLS].to_numpy(float), f_tr["target_home_margin"].to_numpy(float)
        X_val_m, y_val_m = f_val[MARGIN_FEATURE_COLS].to_numpy(float), f_val["target_home_margin"].to_numpy(float)

        X_tr_t, y_tr_t = f_tr[TOTAL_FEATURE_COLS].to_numpy(float), f_tr["target_total_pts"].to_numpy(float)
        X_val_t, y_val_t = f_val[TOTAL_FEATURE_COLS].to_numpy(float), f_val["target_total_pts"].to_numpy(float)

        # Anti-Symmetric Margin Ridge + Anti-Symmetric HGBR
        scaler_m = StandardScaler(with_mean=False).fit(X_tr_m, sample_weight=sw)
        ridge_m = RidgeCV(alphas=_RIDGE_ALPHAS, fit_intercept=False).fit(
            scaler_m.transform(X_tr_m), y_tr_m, sample_weight=sw
        )
        hgbr_m = HistGradientBoostingRegressor(
            max_iter=150, max_depth=3, learning_rate=0.045, min_samples_leaf=60, l2_regularization=5.0, random_state=42
        ).fit(np.vstack([X_tr_m, -X_tr_m]), np.concatenate([y_tr_m, -y_tr_m]), sample_weight=np.concatenate([sw, sw]))
        pm_r = ridge_m.predict(scaler_m.transform(X_val_m))
        pm_h = 0.5 * (hgbr_m.predict(X_val_m) - hgbr_m.predict(-X_val_m))
        pm_nested = w_m_inner * pm_r + (1.0 - w_m_inner) * pm_h

        # Totals Ridge + Invariant HGBR
        scaler_t = StandardScaler(with_mean=True).fit(X_tr_t, sample_weight=sw)
        ridge_t = RidgeCV(alphas=_RIDGE_ALPHAS, fit_intercept=True).fit(
            scaler_t.transform(X_tr_t), y_tr_t, sample_weight=sw
        )
        hgbr_t = HistGradientBoostingRegressor(
            max_iter=150, max_depth=3, learning_rate=0.045, min_samples_leaf=60, l2_regularization=5.0, random_state=42
        ).fit(X_tr_t, y_tr_t, sample_weight=sw)
        pt_r = ridge_t.predict(scaler_t.transform(X_val_t))
        pt_h = hgbr_t.predict(X_val_t)
        pt_nested = w_t_inner * pt_r + (1.0 - w_t_inner) * pt_h

        ridge_m_preds.append(pm_r)
        nested_m_preds.append(pm_nested)
        ridge_t_preds.append(pt_r)
        nested_t_preds.append(pt_nested)
        actual_margins.append(y_val_m)
        actual_totals.append(y_val_t)
        is_hc_oos.append(f_val["is_home_court"].to_numpy(float))
        x_sig_oos.append(compute_sigma_features(f_val))

        for w in weight_grid:
            hist_m_by_w[w].append(w * pm_r + (1.0 - w) * pm_h)
            hist_t_by_w[w].append(w * pt_r + (1.0 - w) * pt_h)
        hist_m_true.append(y_val_m)
        hist_t_true.append(y_val_t)

        fold_summaries.append(
            {
                "fold": f_idx,
                "regime": regime_lbl,
                "start_date": f_start,
                "end_date": f_end,
                "n_train": int(len(f_tr)),
                "n_val": int(len(f_val)),
                "inner_w_m": w_m_inner,
                "inner_w_t": w_t_inner,
                "ridge_spread_mae": round(float(mean_absolute_error(y_val_m, pm_r)), 2),
                "nested_spread_mae": round(float(mean_absolute_error(y_val_m, pm_nested)), 2),
                "ridge_total_mae": round(float(mean_absolute_error(y_val_t, pt_r)), 2),
                "nested_total_mae": round(float(mean_absolute_error(y_val_t, pt_nested)), 2),
            }
        )

    y_m_all = np.concatenate(actual_margins)
    y_t_all = np.concatenate(actual_totals)
    is_hc_all = np.concatenate(is_hc_oos)
    X_sig_all = np.vstack(x_sig_oos)

    pm_ridge_all = np.concatenate(ridge_m_preds)
    pm_nested_all = np.concatenate(nested_m_preds)
    pt_ridge_all = np.concatenate(ridge_t_preds)
    pt_nested_all = np.concatenate(nested_t_preds)

    ridge_s_mae = float(mean_absolute_error(y_m_all, pm_ridge_all))
    nested_s_mae = float(mean_absolute_error(y_m_all, pm_nested_all))
    ridge_t_mae = float(mean_absolute_error(y_t_all, pt_ridge_all))
    nested_t_mae = float(mean_absolute_error(y_t_all, pt_nested_all))

    agg_m_maes = {w: float(mean_absolute_error(y_m_all, np.concatenate(hist_m_by_w[w]))) for w in weight_grid}
    best_agg_m = min(weight_grid, key=lambda w: agg_m_maes[w])
    prod_w_m = best_agg_m if (nested_s_mae <= ridge_s_mae - 0.015 and agg_m_maes[best_agg_m] <= agg_m_maes[1.0] - 0.015) else 1.0
    eval_pm = pm_nested_all if prod_w_m < 1.0 else pm_ridge_all

    agg_t_maes = {w: float(mean_absolute_error(y_t_all, np.concatenate(hist_t_by_w[w]))) for w in weight_grid}
    best_agg_t = min(weight_grid, key=lambda w: agg_t_maes[w])
    prod_w_t = best_agg_t if (nested_t_mae <= ridge_t_mae - 0.015 and agg_t_maes[best_agg_t] <= agg_t_maes[1.0] - 0.015) else 1.0
    eval_pt = pt_nested_all if prod_w_t < 1.0 else pt_ridge_all

    # Home-court vs Neutral residual bias calibration (neutral strictly 0.0 for symmetry)
    m_resid = y_m_all - eval_pm
    hc_mask = is_hc_all == 1.0
    m_resid_mean_home = float(np.mean(m_resid[hc_mask])) if np.any(hc_mask) else 0.0
    m_resid_mean_global = float(np.mean(m_resid))
    eval_pm_cal = eval_pm + np.where(hc_mask, m_resid_mean_home, 0.0)
    m_cal_resid = y_m_all - eval_pm_cal

    m_resid_std = float(np.std(m_cal_resid, ddof=1))
    m_rmse_raw = float(root_mean_squared_error(y_m_all, eval_pm_cal))
    spread_sigma = float(np.clip(m_resid_std, 9.0, 15.5))

    t_resid = y_t_all - eval_pt
    t_resid_mean = float(np.mean(t_resid))
    eval_pt_cal = eval_pt + t_resid_mean
    t_cal_resid = y_t_all - eval_pt_cal

    t_resid_std = float(np.std(t_cal_resid, ddof=1))
    t_rmse_raw = float(root_mean_squared_error(y_t_all, eval_pt_cal))
    total_sigma = float(np.clip(t_resid_std, 12.0, 20.5))

    spread_sigma_model = _fit_sigma_model(X_sig_all, m_cal_resid, lo=9.0, hi=15.5)
    total_sigma_model = _fit_sigma_model(X_sig_all, t_cal_resid, lo=12.0, hi=20.5)
    oos_spread_sigmas = predict_sigma_from_meta(X_sig_all, spread_sigma_model, spread_sigma, 9.0, 15.5)

    non_tie = y_m_all != 0.0
    y_bin = (y_m_all[non_tie] > 0.0).astype(int)
    p_win = np.clip(norm.cdf(eval_pm_cal[non_tie] / oos_spread_sigmas[non_tie]), 0.01, 0.99)
    winner_acc = float(np.mean((eval_pm_cal[non_tie] > 0.0) == (y_m_all[non_tie] > 0.0)))
    oos_log_loss = float(log_loss(y_bin, p_win, labels=[0, 1]))
    oos_brier = float(brier_score_loss(y_bin, p_win))

    return {
        "best_margin_ridge_weight": float(prod_w_m),
        "best_total_ridge_weight": float(prod_w_t),
        "spread_resid_mean": round(m_resid_mean_home, 4),
        "spread_resid_mean_home": round(m_resid_mean_home, 4),
        "spread_resid_mean_neutral": 0.0,
        "spread_resid_mean_global": round(m_resid_mean_global, 4),
        "spread_resid_std": round(m_resid_std, 4),
        "spread_rmse_raw": round(m_rmse_raw, 4),
        "spread_sigma": round(spread_sigma, 4),
        "spread_sigma_model": spread_sigma_model,
        "total_resid_mean": round(t_resid_mean, 4),
        "total_resid_std": round(t_resid_std, 4),
        "total_rmse_raw": round(t_rmse_raw, 4),
        "total_sigma": round(total_sigma, 4),
        "total_sigma_model": total_sigma_model,
        "cv_metrics": {
            "n_oos_games": int(len(y_m_all)),
            "val_start_date": fold_summaries[0]["start_date"],
            "val_end_date": fold_summaries[-1]["end_date"],
            "spread_mae": round(float(mean_absolute_error(y_m_all, eval_pm_cal)), 2),
            "ridge_only_spread_mae": round(ridge_s_mae, 2),
            "nested_spread_mae": round(nested_s_mae, 2),
            "total_mae": round(float(mean_absolute_error(y_t_all, eval_pt_cal)), 2),
            "ridge_only_total_mae": round(ridge_t_mae, 2),
            "nested_total_mae": round(nested_t_mae, 2),
            "winner_acc": round(winner_acc, 4),
            "log_loss": round(oos_log_loss, 4),
            "brier_score": round(oos_brier, 4),
        },
        "cv_folds": fold_summaries,
    }


def train_and_evaluate_models(hist_df: pd.DataFrame) -> dict[str, Any]:
    """
    Evaluate regime-pure nested walk-forward CV, select optimal Ridge vs Blend
    weights strictly by aggregate OOS improvement, and refit on all completed D-I games.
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

    cv_info = _evaluate_nested_walk_forward(train_df)
    w_m = cv_info["best_margin_ridge_weight"]
    w_t = cv_info["best_total_ridge_weight"]

    full_weights = _compute_recency_weights(train_df["game_date"])
    model_margin = QuantBlendModel(ridge_weight=w_m, fit_intercept=False).fit(
        train_df[MARGIN_FEATURE_COLS], train_df["target_home_margin"], sample_weight=full_weights
    )
    model_total = QuantBlendModel(ridge_weight=w_t, fit_intercept=True).fit(
        train_df[TOTAL_FEATURE_COLS], train_df["target_total_pts"], sample_weight=full_weights
    )

    meta: dict[str, Any] = {
        "schema_rev": _MODEL_SCHEMA_REV,
        "model_version": config.MODEL_VERSION,
        "n_train_games": int(len(train_df)),
        "latest_game_date": str(train_df["game_date"].max()),
        "trained_at_ct": get_central_now_str(),
        "margin_feature_cols": MARGIN_FEATURE_COLS,
        "total_feature_cols": TOTAL_FEATURE_COLS,
        "margin_ridge_weight": w_m,
        "total_ridge_weight": w_t,
        "spread_resid_mean": cv_info["spread_resid_mean"],
        "spread_resid_mean_home": cv_info["spread_resid_mean_home"],
        "spread_resid_mean_neutral": cv_info["spread_resid_mean_neutral"],
        "spread_resid_mean_global": cv_info["spread_resid_mean_global"],
        "spread_resid_std": cv_info["spread_resid_std"],
        "spread_rmse_raw": cv_info["spread_rmse_raw"],
        "spread_sigma": cv_info["spread_sigma"],
        "spread_sigma_model": cv_info["spread_sigma_model"],
        "total_resid_mean": cv_info["total_resid_mean"],
        "total_resid_std": cv_info["total_resid_std"],
        "total_rmse_raw": cv_info["total_rmse_raw"],
        "total_sigma": cv_info["total_sigma"],
        "total_sigma_model": cv_info["total_sigma_model"],
        "cv_metrics": cv_info["cv_metrics"],
        "cv_folds": cv_info["cv_folds"],
        "ridge_alpha_grid": {
            "min_alpha": float(_RIDGE_ALPHAS[0]),
            "max_alpha": float(_RIDGE_ALPHAS[-1]),
            "n_grid": int(len(_RIDGE_ALPHAS)),
            "sample_alphas": [round(float(x), 4) for x in _RIDGE_ALPHAS[::8]],
            "margin": round(float(model_margin.ridge.alpha_), 4),
            "total": round(float(model_total.ridge.alpha_), 4),
        },
    }

    joblib.dump(model_margin, config.MODEL_MARGIN_FILE)
    joblib.dump(model_total, config.MODEL_TOTAL_FILE)
    joblib.dump(meta, config.MODEL_META_FILE)

    cvm = cv_info["cv_metrics"]
    logger.info(
        "Trained CBB (%s, schema=%d) on %d games | OOS Spread MAE=%.2f (w=%.2f, resid_std=%.2f) | Total MAE=%.2f (w=%.2f) | SU=%.1f%% | LogLoss=%.4f",
        config.MODEL_VERSION,
        _MODEL_SCHEMA_REV,
        len(train_df),
        cvm["spread_mae"],
        w_m,
        cv_info["spread_resid_std"],
        cvm["total_mae"],
        w_t,
        cvm["winner_acc"] * 100.0,
        cvm["log_loss"],
    )
    return meta


def load_models() -> tuple[QuantBlendModel, QuantBlendModel, dict[str, Any]]:
    """Load persisted anti-symmetric Margin model, Dedicated Total model, and metadata."""
    model_margin = joblib.load(config.MODEL_MARGIN_FILE)
    model_total = joblib.load(config.MODEL_TOTAL_FILE)
    meta = joblib.load(config.MODEL_META_FILE)
    return model_margin, model_total, meta


def models_need_retrain(hist_df: pd.DataFrame) -> bool:
    """Return True if artifacts missing, schema_rev/version/features changed, or new games exist."""
    required = (
        config.MODEL_MARGIN_FILE,
        config.MODEL_TOTAL_FILE,
        config.MODEL_META_FILE,
    )
    if any(not p.exists() for p in required):
        return True
    try:
        meta = joblib.load(config.MODEL_META_FILE)
        if int(meta.get("schema_rev", 0)) != _MODEL_SCHEMA_REV:
            return True
        if str(meta.get("model_version", "")) != str(config.MODEL_VERSION):
            return True
        if list(meta.get("margin_feature_cols", [])) != list(MARGIN_FEATURE_COLS):
            return True
        if list(meta.get("total_feature_cols", [])) != list(TOTAL_FEATURE_COLS):
            return True
        latest_hist = str(hist_df["game_date"].max()) if not hist_df.empty else ""
        return str(latest_hist) > str(meta.get("latest_game_date", ""))
    except Exception:
        return True
