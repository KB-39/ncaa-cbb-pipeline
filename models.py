"""Era-centered regulation Totals + Anti-Symmetric Margin RidgeCV & 6-feature Sigma."""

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

# Floored at alpha ~ 3.16 to prevent collinear overfitting while unclipping old 10.0 bound
_RIDGE_ALPHAS = np.logspace(0.5, 4.5, 49)
_MODEL_SCHEMA_REV = 11
_TOTAL_TARGET_MODE = "reg_era_centered"
_SIGMA_FEATURE_DIM = 6


def compute_ot_prob(est_margin: np.ndarray | float) -> np.ndarray:
    """Empirical NCAA D-I overtime probability as a smooth function of expected margin."""
    base_p = float(getattr(config, "OT_BASE_PROB_CLOSE", 0.085))
    scale = max(1.0, float(getattr(config, "OT_PROB_SCALE_MARGIN", 10.0)))
    m = np.asarray(est_margin, dtype=float)
    return np.clip(base_p * np.exp(-((m / scale) ** 2)), 0.0, 0.20)


def mixture_over_prob(
    line: np.ndarray | float,
    mu_reg: np.ndarray | float,
    sigma_reg: np.ndarray | float,
    p_ot: np.ndarray | float,
) -> np.ndarray:
    """Exact two-component Regulation + Overtime mixture P(Total > line)."""
    ot_pts = float(getattr(config, "OT_AVG_ADDED_PTS", 16.5))
    ot_extra_sig = float(getattr(config, "OT_EXTRA_SIGMA", 6.5))
    l_arr = np.asarray(line, dtype=float)
    mu = np.asarray(mu_reg, dtype=float)
    sig_r = np.maximum(1.0, np.asarray(sigma_reg, dtype=float))
    sig_ot = np.sqrt(sig_r ** 2 + ot_extra_sig ** 2)
    pot = np.asarray(p_ot, dtype=float)
    p_over_reg = 1.0 - norm.cdf((l_arr - mu) / sig_r)
    p_over_ot = 1.0 - norm.cdf((l_arr - (mu + ot_pts)) / sig_ot)
    return np.clip((1.0 - pot) * p_over_reg + pot * p_over_ot, 0.01, 0.99)


class QuantBlendModel:
    """
    Configurable StandardScaler+RidgeCV / Anti-Symmetric HistGradientBoostingRegressor blend.

    When fit_intercept=False (Margin model), uses StandardScaler(with_mean=False) and
    RidgeCV(fit_intercept=False), ensuring neutral-site matchups satisfy exact f(A, B) = -f(B, A).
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
    Regime-pure walk-forward CV:
    - Margin model strictly enforces anti-symmetry (fit_intercept=False).
    - Total model trains on era-centered 40-min regulation totals (target_reg_total_rel).
    - OOS Total MAE/RMSE are evaluated against TRUE un-normalized final scores (incl. OT)
      using the exact two-component Regulation + OT expected total.
    - Estimates 6-feature heteroscedastic sigma including empirical team volatility.
    """
    folds = _build_regime_pure_folds(train_df)
    ot_pts = float(getattr(config, "OT_AVG_ADDED_PTS", 16.5))

    ridge_m_preds = []
    ridge_t_reg_preds, ridge_t_final_preds = [], []
    actual_margins, actual_totals, actual_reg_totals = [], [], []
    is_hc_oos, x_sig_oos = [], []
    fold_summaries: list[dict[str, Any]] = []

    for f_idx, regime_lbl, f_start, f_end in folds:
        f_tr = train_df[train_df["game_date"] < f_start]
        f_val = train_df[(train_df["game_date"] >= f_start) & (train_df["game_date"] <= f_end)]
        if len(f_tr) < 150 or len(f_val) == 0:
            continue

        sw = _compute_recency_weights(f_tr["game_date"])
        X_tr_m, y_tr_m = f_tr[MARGIN_FEATURE_COLS].to_numpy(float), f_tr["target_home_margin"].to_numpy(float)
        X_val_m, y_val_m = f_val[MARGIN_FEATURE_COLS].to_numpy(float), f_val["target_home_margin"].to_numpy(float)

        X_tr_t, y_tr_t_rel = f_tr[TOTAL_FEATURE_COLS].to_numpy(float), f_tr["target_reg_total_rel"].to_numpy(float)
        X_val_t = f_val[TOTAL_FEATURE_COLS].to_numpy(float)
        lg_base_val = f_val["lg_tot_base"].to_numpy(float)
        y_val_t_final = f_val["target_total_pts"].to_numpy(float)
        y_val_t_reg = f_val["target_reg_total_pts"].to_numpy(float)

        scaler_m = StandardScaler(with_mean=False).fit(X_tr_m, sample_weight=sw)
        ridge_m = RidgeCV(alphas=_RIDGE_ALPHAS, fit_intercept=False).fit(
            scaler_m.transform(X_tr_m), y_tr_m, sample_weight=sw
        )
        pm_r = ridge_m.predict(scaler_m.transform(X_val_m))

        scaler_t = StandardScaler(with_mean=True).fit(X_tr_t, sample_weight=sw)
        ridge_t = RidgeCV(alphas=_RIDGE_ALPHAS, fit_intercept=True).fit(
            scaler_t.transform(X_tr_t), y_tr_t_rel, sample_weight=sw
        )
        pt_reg = lg_base_val + ridge_t.predict(scaler_t.transform(X_val_t))
        p_ot_val = compute_ot_prob(pm_r)
        pt_final = pt_reg + p_ot_val * ot_pts

        ridge_m_preds.append(pm_r)
        ridge_t_reg_preds.append(pt_reg)
        ridge_t_final_preds.append(pt_final)
        actual_margins.append(y_val_m)
        actual_totals.append(y_val_t_final)
        actual_reg_totals.append(y_val_t_reg)
        is_hc_oos.append(f_val["is_home_court"].to_numpy(float))
        x_sig_oos.append(compute_sigma_features(f_val))

        s_mae_f = round(float(mean_absolute_error(y_val_m, pm_r)), 2)
        t_mae_f = round(float(mean_absolute_error(y_val_t_final, pt_final)), 2)
        fold_summaries.append(
            {
                "fold": f_idx,
                "regime": regime_lbl,
                "start_date": f_start,
                "end_date": f_end,
                "n_train": int(len(f_tr)),
                "n_val": int(len(f_val)),
                "inner_w_m": 1.0,
                "inner_w_t": 1.0,
                "ridge_spread_mae": s_mae_f,
                "nested_spread_mae": s_mae_f,
                "ridge_total_mae": t_mae_f,
                "nested_total_mae": t_mae_f,
            }
        )

    y_m_all = np.concatenate(actual_margins)
    y_t_final_all = np.concatenate(actual_totals)
    y_t_reg_all = np.concatenate(actual_reg_totals)
    is_hc_all = np.concatenate(is_hc_oos)
    X_sig_all = np.vstack(x_sig_oos)

    eval_pm = np.concatenate(ridge_m_preds)
    eval_pt_reg = np.concatenate(ridge_t_reg_preds)
    eval_pt_final = np.concatenate(ridge_t_final_preds)

    ridge_s_mae = float(mean_absolute_error(y_m_all, eval_pm))
    ridge_t_mae = float(mean_absolute_error(y_t_final_all, eval_pt_final))

    # Diagnostics: un-adjusted OOS residual means (live uses 0.0 when APPLY_CV_RESID_BIAS_LIVE=False)
    m_resid = y_m_all - eval_pm
    hc_mask = is_hc_all == 1.0
    m_resid_mean_home = float(np.mean(m_resid[hc_mask])) if np.any(hc_mask) else 0.0
    m_resid_mean_global = float(np.mean(m_resid))
    m_resid_std = float(np.std(m_resid, ddof=1))
    m_rmse_raw = float(root_mean_squared_error(y_m_all, eval_pm))
    spread_sigma = float(np.clip(m_resid_std, 9.0, 15.5))

    t_reg_resid = y_t_reg_all - eval_pt_reg
    t_reg_resid_mean = float(np.mean(t_reg_resid))
    t_reg_resid_std = float(np.std(t_reg_resid, ddof=1))
    total_sigma = float(np.clip(t_reg_resid_std, 11.5, 19.5))

    t_final_resid = y_t_final_all - eval_pt_final
    t_final_resid_mean = float(np.mean(t_final_resid))
    t_final_rmse_raw = float(root_mean_squared_error(y_t_final_all, eval_pt_final))

    spread_sigma_model = _fit_sigma_model(X_sig_all, m_resid, lo=9.0, hi=15.5)
    total_sigma_model = _fit_sigma_model(X_sig_all, t_reg_resid, lo=11.5, hi=19.5)
    oos_spread_sigmas = predict_sigma_from_meta(X_sig_all, spread_sigma_model, spread_sigma, 9.0, 15.5)

    non_tie = y_m_all != 0.0
    y_bin = (y_m_all[non_tie] > 0.0).astype(int)
    p_win = np.clip(norm.cdf(eval_pm[non_tie] / oos_spread_sigmas[non_tie]), 0.01, 0.99)
    winner_acc = float(np.mean((eval_pm[non_tie] > 0.0) == (y_m_all[non_tie] > 0.0)))
    oos_log_loss = float(log_loss(y_bin, p_win, labels=[0, 1]))
    oos_brier = float(brier_score_loss(y_bin, p_win))

    return {
        "best_margin_ridge_weight": 1.0,
        "best_total_ridge_weight": 1.0,
        "spread_resid_mean": round(m_resid_mean_home, 4),
        "spread_resid_mean_home": round(m_resid_mean_home, 4),
        "spread_resid_mean_neutral": 0.0,
        "spread_resid_mean_global": round(m_resid_mean_global, 4),
        "spread_resid_std": round(m_resid_std, 4),
        "spread_rmse_raw": round(m_rmse_raw, 4),
        "spread_sigma": round(spread_sigma, 4),
        "spread_sigma_model": spread_sigma_model,
        "total_resid_mean": round(t_final_resid_mean, 4),
        "total_reg_resid_mean": round(t_reg_resid_mean, 4),
        "total_resid_std": round(t_reg_resid_std, 4),
        "total_rmse_raw": round(t_final_rmse_raw, 4),
        "total_sigma": round(total_sigma, 4),
        "total_sigma_model": total_sigma_model,
        "cv_metrics": {
            "n_oos_games": int(len(y_m_all)),
            "val_start_date": fold_summaries[0]["start_date"],
            "val_end_date": fold_summaries[-1]["end_date"],
            "spread_mae": round(ridge_s_mae, 2),
            "ridge_only_spread_mae": round(ridge_s_mae, 2),
            "nested_spread_mae": round(ridge_s_mae, 2),
            "total_mae": round(ridge_t_mae, 2),
            "ridge_only_total_mae": round(ridge_t_mae, 2),
            "nested_total_mae": round(ridge_t_mae, 2),
            "total_reg_mae": round(float(mean_absolute_error(y_t_reg_all, eval_pt_reg)), 2),
            "total_final_bias": round(t_final_resid_mean, 3),
            "total_reg_bias": round(t_reg_resid_mean, 3),
            "winner_acc": round(winner_acc, 4),
            "log_loss": round(oos_log_loss, 4),
            "brier_score": round(oos_brier, 4),
        },
        "cv_folds": fold_summaries,
    }


def train_and_evaluate_models(hist_df: pd.DataFrame) -> dict[str, Any]:
    """
    Evaluate regime-pure walk-forward CV and refit anti-symmetric Margin and
    era-centered regulation Total RidgeCV models on all completed D-I games.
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
        | {
            "lg_tot_base",
            "tot_exp_pace",
            "team_vol_mean",
            "target_home_pts",
            "target_away_pts",
            "target_total_pts",
            "target_reg_total_pts",
            "target_reg_total_rel",
            "target_home_margin",
        }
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
        train_df[TOTAL_FEATURE_COLS], train_df["target_reg_total_rel"], sample_weight=full_weights
    )

    meta: dict[str, Any] = {
        "schema_rev": _MODEL_SCHEMA_REV,
        "model_version": config.MODEL_VERSION,
        "total_target_mode": _TOTAL_TARGET_MODE,
        "n_sigma_features": _SIGMA_FEATURE_DIM,
        "apply_cv_resid_bias_live": bool(getattr(config, "APPLY_CV_RESID_BIAS_LIVE", False)),
        "ot_model": {
            "base_prob": float(getattr(config, "OT_BASE_PROB_CLOSE", 0.085)),
            "scale_margin": float(getattr(config, "OT_PROB_SCALE_MARGIN", 10.0)),
            "avg_added_pts": float(getattr(config, "OT_AVG_ADDED_PTS", 16.5)),
            "extra_sigma": float(getattr(config, "OT_EXTRA_SIGMA", 6.5)),
        },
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
        "total_reg_resid_mean": cv_info["total_reg_resid_mean"],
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
        "Trained CBB (%s, schema=%d) on %d games | OOS Spread MAE=%.2f (sigma=%.2f) | Total MAE=%.2f (reg_sigma=%.2f, bias=%.3f) | SU=%.1f%% | LogLoss=%.4f",
        config.MODEL_VERSION,
        _MODEL_SCHEMA_REV,
        len(train_df),
        cvm["spread_mae"],
        cv_info["spread_resid_std"],
        cvm["total_mae"],
        cv_info["total_resid_std"],
        cvm["total_final_bias"],
        cvm["winner_acc"] * 100.0,
        cvm["log_loss"],
    )
    return meta


def load_models() -> tuple[QuantBlendModel, QuantBlendModel, dict[str, Any]]:
    """Load persisted anti-symmetric Margin model, Regulation Total model, and metadata."""
    model_margin = joblib.load(config.MODEL_MARGIN_FILE)
    model_total = joblib.load(config.MODEL_TOTAL_FILE)
    meta = joblib.load(config.MODEL_META_FILE)
    return model_margin, model_total, meta


def models_need_retrain(hist_df: pd.DataFrame) -> bool:
    """Return True if artifacts missing, schema_rev/version/features/mode changed, or new games exist."""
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
        if str(meta.get("total_target_mode", "")) != _TOTAL_TARGET_MODE:
            return True
        if int(meta.get("n_sigma_features", 0)) != _SIGMA_FEATURE_DIM:
            return True
        if list(meta.get("margin_feature_cols", [])) != list(MARGIN_FEATURE_COLS):
            return True
        if list(meta.get("total_feature_cols", [])) != list(TOTAL_FEATURE_COLS):
            return True
        latest_hist = str(hist_df["game_date"].max()) if not hist_df.empty else ""
        return str(latest_hist) > str(meta.get("latest_game_date", ""))
    except Exception:
        return True
