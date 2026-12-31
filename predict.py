"""Live slate predictions, adverse-steam guard, concave precision & OT-mixture Totals."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

import config
from data_fetcher import safe_float
from features import (
    MARGIN_FEATURE_COLS,
    TOTAL_FEATURE_COLS,
    build_slate_features,
    compute_sigma_features,
)
from models import (
    apply_spread_shrinkage,
    compute_ot_prob,
    load_models,
    mixture_over_prob,
    predict_sigma_from_meta,
    train_and_evaluate_models,
)

logger = logging.getLogger(__name__)

# Market-precision fallback for Totals cover probability
_TOTAL_COVER_PRECISION_WEIGHT = 0.40


# ==============================================================================
# 1. ODDS, POWER DE-VIG & KELLY CONVERSIONS
# ==============================================================================
def american_to_implied_prob(odds: int | float | None) -> float | None:
    """Convert American odds to implied break-even probability."""
    if odds is None or pd.isna(odds):
        return None
    val = float(odds)
    if abs(val) < config.MIN_AMERICAN_ODDS_ABS:
        return None
    if val < 0:
        return abs(val) / (abs(val) + 100.0)
    return 100.0 / (val + 100.0)


def american_to_profit_per_unit(odds: int | float | None) -> float:
    """Convert American odds into net profit per 1.0 unit risked on a win."""
    if odds is None or pd.isna(odds) or abs(float(odds)) < config.MIN_AMERICAN_ODDS_ABS:
        val = float(config.DEFAULT_JUICE)
    else:
        val = float(odds)
    if val < 0:
        return 100.0 / abs(val)
    return val / 100.0


def power_devig_probs(imp_h: float, imp_a: float) -> tuple[float, float]:
    """Eliminate sportsbook vig & favorite-longshot bias via Power method (q_h^k + q_a^k = 1)."""
    qh = float(np.clip(imp_h, 1e-4, 0.9999))
    qa = float(np.clip(imp_a, 1e-4, 0.9999))
    if qh + qa <= 1.0:
        s = qh + qa
        return qh / s, qa / s
    lo, hi = 1.0, 20.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if (qh ** mid + qa ** mid) > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    ph = qh ** k
    pa = qa ** k
    tot = ph + pa
    return ph / tot, pa / tot


def compute_kelly_stake(win_prob: float, odds: int | float | None) -> float:
    """Compute fractional Kelly stake (capped at MAX_STAKE_UNITS)."""
    b = american_to_profit_per_unit(odds)
    if b <= 0.0:
        return 0.0
    p = float(np.clip(win_prob, 0.0, 1.0))
    full_k = (b * p - (1.0 - p)) / b
    if full_k <= 0.0:
        return 0.0
    frac = float(getattr(config, "KELLY_FRACTION", 0.25))
    max_u = float(getattr(config, "MAX_STAKE_UNITS", 1.0))
    return round(float(np.clip(frac * full_k, 0.0, max_u)), 2)


def _fair_market_margin_from_spread(
    book_spread: float,
    h_spread_juice: int | None,
    a_spread_juice: int | None,
    eff_spread_std: float,
) -> float:
    """Convert book spread + spread juice into fair expected home margin."""
    imp_h = american_to_implied_prob(h_spread_juice if h_spread_juice is not None else config.DEFAULT_JUICE)
    imp_a = american_to_implied_prob(a_spread_juice if a_spread_juice is not None else config.DEFAULT_JUICE)
    if imp_h is None or imp_a is None:
        return -float(book_spread)
    p_home_cov, _ = power_devig_probs(imp_h, imp_a)
    return -float(book_spread) + float(eff_spread_std) * float(norm.ppf(np.clip(p_home_cov, 0.02, 0.98)))


def _clean_opt_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    return float(val)


def _clean_opt_int(val: Any) -> int | None:
    if val is None or pd.isna(val):
        return None
    v = int(round(float(val)))
    return v if abs(v) >= config.MIN_AMERICAN_ODDS_ABS else None


def _clean_opt_str(val: Any) -> str:
    if val is None or pd.isna(val):
        return ""
    return str(val).strip()


# ==============================================================================
# 2. STICKY PRE-GAME LINE PERSISTENCE (NEUTRAL-SITE SWAP SAFE)
# ==============================================================================
def _load_existing_log_map() -> dict[str, dict[str, Any]]:
    if not config.PROJECTIONS_LOG_FILE.exists():
        return {}
    try:
        log_df = pd.read_csv(
            config.PROJECTIONS_LOG_FILE,
            dtype={"game_id": str, "home_team_id": str, "away_team_id": str},
        )
        if log_df.empty:
            return {}
        return {str(r["game_id"]): r for r in log_df.to_dict(orient="records")}
    except Exception:
        return {}


def _is_swapped_home_away(prev: dict[str, Any], row: dict[str, Any] | pd.Series) -> bool:
    p_h = _clean_opt_str(prev.get("home_team_id"))
    p_a = _clean_opt_str(prev.get("away_team_id"))
    r_h = _clean_opt_str(row.get("home_team_id"))
    r_a = _clean_opt_str(row.get("away_team_id"))
    return bool(p_h and p_a and r_h and r_a and p_h == r_a and p_a == r_h)


def _prev_aligned_odds_value(prev: dict[str, Any], col: str, swapped: bool) -> Any:
    if not swapped:
        return prev.get(col)
    if col in ("book_spread", "open_spread"):
        v = _clean_opt_float(prev.get(col))
        return -v if v is not None else None
    swap_pairs = {
        "home_spread_juice": "away_spread_juice",
        "away_spread_juice": "home_spread_juice",
        "home_ml": "away_ml",
        "away_ml": "home_ml",
    }
    src_col = swap_pairs.get(col, col)
    return prev.get(src_col)


def apply_sticky_pregame_lines(slate_df: pd.DataFrame) -> pd.DataFrame:
    """Preserve pre-game book & open lines so post-tip-off runs never overwrite lines to N/A."""
    if slate_df.empty:
        return slate_df

    log_map = _load_existing_log_map()
    if not log_map:
        return slate_df

    df = slate_df.copy()
    odds_cols = (
        "book_spread",
        "book_total",
        "open_spread",
        "open_total",
        "home_spread_juice",
        "away_spread_juice",
        "over_juice",
        "under_juice",
        "home_ml",
        "away_ml",
        "odds_provider",
    )

    for idx, row in df.iterrows():
        gid = str(row["game_id"])
        prev = log_map.get(gid)
        if not prev:
            continue

        swapped = _is_swapped_home_away(prev, row)
        state = str(row.get("game_state", "pre")).lower()
        for col in odds_cols:
            prev_val = _prev_aligned_odds_value(prev, col, swapped)
            if prev_val is None or pd.isna(prev_val) or str(prev_val).strip() == "":
                continue
            cur_val = row.get(col)
            cur_missing = cur_val is None or pd.isna(cur_val) or str(cur_val).strip() == ""
            if state != "pre" or cur_missing:
                df.at[idx, col] = prev_val

    return df


# ==============================================================================
# 3. INJURY IMPACT AGGREGATION
# ==============================================================================
def _aggregate_team_injury_impacts(
    inj_df: pd.DataFrame,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Summarize capped injury point impact and human-readable notes per team_id."""
    if inj_df is None or inj_df.empty:
        return {}, {}

    impacts: dict[str, float] = {}
    notes: dict[str, list[str]] = {}

    for tid, grp in inj_df.groupby("team_id"):
        tid_str = str(tid)
        active_rows = grp[~grp["is_ghost"]]
        tot_imp = min(
            float(config.INJURY_MAX_GAME_IMPACT_PTS),
            float(active_rows["impact_pts"].sum()) if not active_rows.empty else 0.0,
        )
        impacts[tid_str] = round(tot_imp, 2)

        team_notes: list[str] = []
        for r in grp.to_dict(orient="records"):
            name = r.get("athlete_name") or "Player"
            status = r.get("status_clean") or r.get("status") or "Out"
            if r.get("is_ghost"):
                team_notes.append(f"{name} ({status}, cleared/baked)")
            else:
                imp = float(r.get("impact_pts") or 0.0)
                if imp >= 0.3:
                    team_notes.append(f"{name} ({status}, -{imp:.1f}p)")
                elif status == "Recent DNP":
                    team_notes.append(f"{name} (Recent DNP watch)")
                else:
                    team_notes.append(f"{name} ({status})")
        notes[tid_str] = team_notes

    return impacts, notes


# ==============================================================================
# 4. FULL-SURFACE RUNTIME GUARD AUDIT
# ==============================================================================
def audit_active_picks(pred_df: pd.DataFrame) -> None:
    """Scan active pre-game signals across the full guard surface."""
    if pred_df.empty:
        return

    violations: list[str] = []
    pre_active = pred_df[
        (pred_df["game_state"].astype(str).str.lower() == "pre")
        & (pred_df["has_active_pick"] == True)  # noqa: E712
    ]

    ml_max_dog = int(getattr(config, "ML_MAX_DOG_ODDS", 300))

    for row in pre_active.to_dict(orient="records"):
        gid = str(row["game_id"])
        h_gp = int(row.get("home_games_played", 0))
        a_gp = int(row.get("away_games_played", 0))
        if h_gp < config.MIN_TRAINING_GAMES_PLAYED or a_gp < config.MIN_TRAINING_GAMES_PLAYED:
            violations.append(f"{gid}: OOD games_played ({h_gp}, {a_gp}) < {config.MIN_TRAINING_GAMES_PLAYED}")

        s_side = str(row.get("spread_pick_side") or "PASS")
        s_locked = bool(row.get("spread_is_locked", False))
        if s_side != "PASS":
            s_line = _clean_opt_float(row.get("spread_pick_line"))
            if s_line is None:
                violations.append(f"{gid}: missing spread_pick_line")
            elif not s_locked:
                if abs(s_line) > config.MAX_ACTIVE_BOOK_SPREAD or abs(s_line) > config.MAX_VALID_SPREAD_ABS:
                    violations.append(f"{gid}: |spread_pick_line|={abs(s_line)} > {config.MAX_ACTIVE_BOOK_SPREAD}")
            s_edge = float(row.get("spread_edge_pts") or 0.0)
            s_edge_pct = float(row.get("spread_edge_pct") or 0.0)
            min_s_edge = float(row.get("min_spread_edge") or config.SPREAD_EDGE_THRESHOLD)
            if not s_locked:
                if s_edge < min_s_edge - 0.01:
                    violations.append(f"{gid}: spread_edge={s_edge} < {min_s_edge}")
                if s_edge > config.SPREAD_MAX_SANE_EDGE:
                    violations.append(f"{gid}: spread_edge={s_edge} > {config.SPREAD_MAX_SANE_EDGE}")
                if s_edge_pct < config.MIN_SPREAD_EDGE_PCT - 0.05:
                    violations.append(f"{gid}: spread_edge_pct={s_edge_pct} < {config.MIN_SPREAD_EDGE_PCT}")
                if s_line is not None:
                    exp_sweet = (
                        config.SWEET_SPOT_EDGE_MIN <= s_edge <= config.SWEET_SPOT_EDGE_MAX
                        and abs(s_line) <= config.SWEET_SPOT_MAX_BOOK_SPREAD
                    )
                    if bool(row.get("is_sweet_spot")) != exp_sweet:
                        violations.append(f"{gid}: is_sweet_spot={row.get('is_sweet_spot')} != expected={exp_sweet}")

        t_side = str(row.get("total_pick_side") or "PASS")
        t_locked = bool(row.get("total_is_locked", False))
        if t_side != "PASS":
            t_line = _clean_opt_float(row.get("total_pick_line"))
            if t_line is None or not (config.MIN_VALID_TOTAL <= t_line <= config.MAX_VALID_TOTAL):
                violations.append(f"{gid}: invalid total_pick_line={t_line}")
            t_edge = float(row.get("total_edge_pts") or 0.0)
            t_edge_pct = float(row.get("total_edge_pct") or 0.0)
            min_t_edge = float(row.get("min_total_edge") or config.TOTAL_EDGE_THRESHOLD)
            if not t_locked:
                if t_edge < min_t_edge - 0.01:
                    violations.append(f"{gid}: total_edge={t_edge} < {min_t_edge}")
                if t_edge > config.TOTAL_MAX_SANE_EDGE:
                    violations.append(f"{gid}: total_edge={t_edge} > {config.TOTAL_MAX_SANE_EDGE}")
                if t_edge_pct < config.MIN_TOTAL_EDGE_PCT - 0.05:
                    violations.append(f"{gid}: total_edge_pct={t_edge_pct} < {config.MIN_TOTAL_EDGE_PCT}")

        m_side = str(row.get("ml_pick_side") or "PASS")
        m_locked = bool(row.get("ml_is_locked", False))
        if m_side != "PASS":
            m_odds = _clean_opt_int(row.get("ml_pick_odds"))
            m_prob = float(row.get("ml_model_prob") or 0.0) / 100.0
            m_edge = float(row.get("ml_edge_pct") or 0.0)
            b_sp = _clean_opt_float(row.get("book_spread"))
            p_marg = float(row.get("proj_home_margin") or 0.0)
            if m_odds is None:
                violations.append(f"{gid}: missing ml_odds")
            if s_side == m_side:
                violations.append(f"{gid}: correlated same-side spread+ML ({s_side})")
            if not m_locked:
                if m_odds is not None and (m_odds < config.ML_MAX_CHALK_ODDS or m_odds > ml_max_dog):
                    violations.append(
                        f"{gid}: ml_odds={m_odds} outside [{config.ML_MAX_CHALK_ODDS}, {ml_max_dog}]"
                    )
                if m_prob < config.ML_MIN_WIN_PROB:
                    violations.append(f"{gid}: ml_prob={m_prob:.3f} < {config.ML_MIN_WIN_PROB}")
                if m_edge < (config.ML_EDGE_THRESHOLD * 100.0) - 0.01:
                    violations.append(f"{gid}: ml_edge_pct={m_edge} < {config.ML_EDGE_THRESHOLD * 100.0}")
                if b_sp is not None:
                    gap = abs(p_marg + b_sp)
                    if abs(b_sp) > config.MAX_ACTIVE_BOOK_SPREAD:
                        violations.append(f"{gid}: ML on buy game |book_spread|={abs(b_sp)}")
                    if gap > config.SPREAD_MAX_SANE_EDGE:
                        violations.append(f"{gid}: ML on divergence outlier |gap|={gap:.2f}")
                    min_gap = float(getattr(config, "ML_MIN_SPREAD_GAP", 4.3))
                    if gap < min_gap - 0.01:
                        violations.append(f"{gid}: ML spread gap={gap:.2f} < {min_gap}")

    if violations:
        raise RuntimeError("Production guard audit failed: " + " | ".join(violations))


# ==============================================================================
# 5. SLATE INFERENCE, CALIBRATION & IMMUTABLE PRE-GAME SIGNAL LOCKING
# ==============================================================================
def generate_slate_predictions(
    hist_df: pd.DataFrame,
    slate_df: pd.DataFrame,
    inj_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Generate anti-symmetric Margin, OT-mixture Totals, Probit ML & steam-guarded signals."""
    if slate_df.empty:
        return pd.DataFrame()

    sticky_slate = apply_sticky_pregame_lines(slate_df)
    feat_df = build_slate_features(hist_df, sticky_slate)
    model_margin, model_total, meta = load_models()

    margin_n = getattr(model_margin.scaler, "n_features_in_", len(MARGIN_FEATURE_COLS))
    total_n = getattr(model_total.scaler, "n_features_in_", len(TOTAL_FEATURE_COLS))
    if (
        margin_n != len(MARGIN_FEATURE_COLS)
        or total_n != len(TOTAL_FEATURE_COLS)
        or str(meta.get("total_target_mode", "")) != "reg_era_centered"
        or int(meta.get("n_sigma_features", 0)) != 6
    ):
        logger.warning("Model artifact mismatch detected; retraining models immediately...")
        train_and_evaluate_models(hist_df)
        model_margin, model_total, meta = load_models()

    has_calibrated_resid = ("spread_resid_std" in meta) and (
        ("spread_resid_mean_home" in meta) or ("spread_resid_mean" in meta)
    )
    if not has_calibrated_resid:
        logger.warning("model_meta.pkl missing calibrated residual metadata; blocking ML picks.")

    base_spread_std = float(meta.get("spread_resid_std", meta.get("spread_sigma", config.DEFAULT_SPREAD_SIGMA)))
    spread_resid_mean_home = float(meta.get("spread_resid_mean_home", meta.get("spread_resid_mean", 0.0)))
    spread_resid_mean_neutral = float(meta.get("spread_resid_mean_neutral", 0.0))

    base_total_std = float(meta.get("total_resid_std", meta.get("total_sigma", config.DEFAULT_TOTAL_SIGMA)))
    total_resid_mean = float(meta.get("total_resid_mean", 0.0))

    apply_bias = bool(meta.get("apply_cv_resid_bias_live", getattr(config, "APPLY_CV_RESID_BIAS_LIVE", False)))

    team_impacts, team_inj_notes = _aggregate_team_injury_impacts(
        inj_df if inj_df is not None else pd.DataFrame()
    )

    raw_margin = model_margin.predict(feat_df[MARGIN_FEATURE_COLS])
    raw_reg_rel = model_total.predict(feat_df[TOTAL_FEATURE_COLS])
    lg_base_vec = feat_df["lg_tot_base"].to_numpy(dtype=float)
    raw_reg_total = lg_base_vec + raw_reg_rel

    X_sig = compute_sigma_features(feat_df)
    eff_spread_std_vec = predict_sigma_from_meta(
        X_sig, meta.get("spread_sigma_model"), base_spread_std, 9.0, 15.5
    )
    eff_total_std_vec = predict_sigma_from_meta(
        X_sig, meta.get("total_sigma_model"), base_total_std, 11.5, 19.5
    )

    h_inj_vec = np.array([team_impacts.get(str(t), 0.0) for t in feat_df["home_team_id"]], dtype=float)
    a_inj_vec = np.array([team_impacts.get(str(t), 0.0) for t in feat_df["away_team_id"]], dtype=float)

    is_neutral_vec = feat_df["is_neutral"].astype(bool).to_numpy()
    if apply_bias:
        calib_bias_vec = np.where(is_neutral_vec, spread_resid_mean_neutral, spread_resid_mean_home)
        tot_bias = total_resid_mean
    else:
        calib_bias_vec = np.zeros(len(feat_df), dtype=float)
        tot_bias = 0.0

    adj_margin = raw_margin + calib_bias_vec - h_inj_vec + a_inj_vec
    mu_reg_vec = raw_reg_total + tot_bias - (float(config.INJURY_TOTAL_MULT) * (h_inj_vec + a_inj_vec))
    p_ot_vec = compute_ot_prob(adj_margin)
    ot_pts = float(getattr(config, "OT_AVG_ADDED_PTS", 16.5))
    adj_total = mu_reg_vec + p_ot_vec * ot_pts

    raw_home = 0.5 * (adj_total + adj_margin)
    raw_away = 0.5 * (adj_total - adj_margin)
    proj_home_vec, proj_away_vec = apply_spread_shrinkage(raw_home, raw_away)

    valid_totals = [float(t) for t in feat_df["book_total"] if pd.notna(t)]
    median_slate_total = float(np.median(valid_totals)) if len(valid_totals) >= 5 else None

    log_map = _load_existing_log_map()
    frozen_fields = (
        "proj_home_pts",
        "proj_away_pts",
        "proj_home_margin",
        "proj_spread",
        "proj_total_pts",
        "home_win_prob",
        "away_win_prob",
        "spread_pick_side",
        "spread_pick_team",
        "spread_pick_team_id",
        "spread_pick_line",
        "spread_pick_juice",
        "spread_edge_pts",
        "spread_cover_prob",
        "spread_edge_pct",
        "is_sweet_spot",
        "total_pick_side",
        "total_pick_line",
        "total_pick_juice",
        "total_edge_pts",
        "total_cover_prob",
        "total_edge_pct",
        "ml_pick_side",
        "ml_pick_team",
        "ml_pick_team_id",
        "ml_pick_odds",
        "ml_edge_pct",
        "ml_model_prob",
        "initial_spread_line",
        "initial_spread_juice",
        "initial_total_line",
        "initial_total_juice",
        "initial_ml_odds",
    )

    ml_skip_counts = {
        "missing_odds": 0,
        "ood_early": 0,
        "uncalibrated_meta": 0,
        "buy_game_guard": 0,
        "divergence_guard": 0,
        "spread_gap_too_small": 0,
        "adverse_steam_guard": 0,
        "chalk_guard": 0,
        "prob_guard": 0,
        "decorr_guard": 0,
        "edge_below_thresh": 0,
    }
    ml_picked_count = 0
    ml_min_gap = float(getattr(config, "ML_MIN_SPREAD_GAP", 4.3))
    ml_max_dog = int(getattr(config, "ML_MAX_DOG_ODDS", 300))
    ml_post_w = float(getattr(config, "ML_POSTERIOR_WEIGHT", 0.22))

    trust_scale = max(1.0, float(getattr(config, "SPREAD_CONCAVE_SCALE", 7.5)))
    spread_prec_w = float(getattr(config, "SPREAD_PRECISION_WEIGHT", 0.48))
    max_adverse_sp = float(getattr(config, "MAX_ADVERSE_SPREAD_STEAM_PTS", 1.5))
    max_adverse_tot = float(getattr(config, "MAX_ADVERSE_TOTAL_STEAM_PTS", 2.0))

    out_rows: list[dict[str, Any]] = []
    for idx, row in feat_df.iterrows():
        gid = str(row["game_id"])
        state = str(row.get("game_state", "pre")).lower()
        prev_logged = log_map.get(gid)
        swapped_prev = _is_swapped_home_away(prev_logged, row) if prev_logged else False

        h_name = str(row["home_team_name"])
        a_name = str(row["away_team_name"])
        h_id = str(row["home_team_id"])
        a_id = str(row["away_team_id"])
        h_gp = int(row.get("home_games_played", 0))
        a_gp = int(row.get("away_games_played", 0))

        h_notes = team_inj_notes.get(h_id, [])
        a_notes = team_inj_notes.get(a_id, [])
        inj_note_parts = []
        if a_notes:
            inj_note_parts.append(f"{a_name}: {', '.join(a_notes)}")
        if h_notes:
            inj_note_parts.append(f"{h_name}: {', '.join(h_notes)}")
        inj_summary = " | ".join(inj_note_parts)

        if state != "pre" and prev_logged and pd.notna(prev_logged.get("proj_home_pts")):
            frozen = {
                "game_id": gid,
                "model_version": str(prev_logged.get("model_version") or config.MODEL_VERSION),
                "season": int(row.get("season") or 0),
                "game_date": str(row["game_date"]),
                "tipoff_utc": str(row.get("tipoff_utc") or ""),
                "tipoff_ct": str(row.get("tipoff_ct") or "TBD"),
                "game_state": state,
                "completed": bool(row.get("completed", False)),
                "is_neutral": bool(row.get("is_neutral", False)),
                "home_team_id": str(prev_logged.get("home_team_id") or h_id),
                "home_team_name": str(prev_logged.get("home_team_name") or h_name),
                "away_team_id": str(prev_logged.get("away_team_id") or a_id),
                "away_team_name": str(prev_logged.get("away_team_name") or a_name),
                "home_pts": row.get("away_pts") if swapped_prev else row.get("home_pts"),
                "away_pts": row.get("home_pts") if swapped_prev else row.get("away_pts"),
                "home_games_played": h_gp,
                "away_games_played": a_gp,
                "eff_spread_std": _clean_opt_float(prev_logged.get("eff_spread_std")),
                "eff_total_std": _clean_opt_float(prev_logged.get("eff_total_std")),
                "book_spread": _clean_opt_float(prev_logged.get("book_spread")),
                "book_total": _clean_opt_float(prev_logged.get("book_total")),
                "open_spread": _clean_opt_float(prev_logged.get("open_spread")),
                "open_total": _clean_opt_float(prev_logged.get("open_total")),
                "home_spread_juice": _clean_opt_int(prev_logged.get("home_spread_juice")),
                "away_spread_juice": _clean_opt_int(prev_logged.get("away_spread_juice")),
                "over_juice": _clean_opt_int(prev_logged.get("over_juice")),
                "under_juice": _clean_opt_int(prev_logged.get("under_juice")),
                "home_ml": _clean_opt_int(prev_logged.get("home_ml")),
                "away_ml": _clean_opt_int(prev_logged.get("away_ml")),
                "odds_provider": prev_logged.get("odds_provider") or row.get("odds_provider"),
                "lines_captured": bool(prev_logged.get("lines_captured", True)),
                "home_inj_impact": float(h_inj_vec[idx]),
                "away_inj_impact": float(a_inj_vec[idx]),
                "injury_notes": inj_summary or str(prev_logged.get("injury_notes") or ""),
                "filter_note": _clean_opt_str(prev_logged.get("filter_note")),
                "min_spread_edge": config.SPREAD_EDGE_THRESHOLD,
                "min_total_edge": config.TOTAL_EDGE_THRESHOLD,
                "spread_is_locked": False,
                "total_is_locked": False,
                "ml_is_locked": False,
                "kelly_stake": 0.0,
            }
            for f in frozen_fields:
                frozen[f] = prev_logged.get(f)
            frozen["has_active_pick"] = (
                str(frozen.get("spread_pick_side", "PASS")) != "PASS"
                or str(frozen.get("total_pick_side", "PASS")) != "PASS"
                or str(frozen.get("ml_pick_side", "PASS")) != "PASS"
            )
            frozen["max_edge_score"] = _compute_edge_sort_score(frozen)
            out_rows.append(frozen)
            continue

        p_home = round(float(proj_home_vec[idx]), 2)
        p_away = round(float(proj_away_vec[idx]), 2)
        p_margin = round(p_home - p_away, 2)
        p_spread = round(-p_margin, 2)
        p_total = round(float(adj_total[idx]), 2)
        mu_reg = float(mu_reg_vec[idx])
        p_ot = float(p_ot_vec[idx])

        eff_spread_std = float(eff_spread_std_vec[idx])
        eff_total_std = float(eff_total_std_vec[idx])

        min_spread_edge = round(
            max(config.SPREAD_EDGE_THRESHOLD, config.SPREAD_EDGE_SIGMA_MULT * eff_spread_std), 2
        )
        min_total_edge = round(
            max(config.TOTAL_EDGE_THRESHOLD, config.TOTAL_EDGE_SIGMA_MULT * eff_total_std), 2
        )

        raw_h_prob = float(np.clip(norm.cdf(p_margin / eff_spread_std), 0.01, 0.99))
        raw_a_prob = float(1.0 - raw_h_prob)

        book_spread = _clean_opt_float(row.get("book_spread"))
        book_total = _clean_opt_float(row.get("book_total"))
        open_spread = _clean_opt_float(row.get("open_spread"))
        open_total = _clean_opt_float(row.get("open_total"))
        h_s_juice = _clean_opt_int(row.get("home_spread_juice"))
        a_s_juice = _clean_opt_int(row.get("away_spread_juice"))
        o_juice = _clean_opt_int(row.get("over_juice"))
        u_juice = _clean_opt_int(row.get("under_juice"))
        h_ml = _clean_opt_int(row.get("home_ml"))
        a_ml = _clean_opt_int(row.get("away_ml"))
        lines_captured = bool(
            (book_spread is not None) or (book_total is not None) or (h_ml is not None and a_ml is not None)
        )

        filter_reasons: list[str] = []
        is_ood_early = (
            h_gp < config.MIN_TRAINING_GAMES_PLAYED or a_gp < config.MIN_TRAINING_GAMES_PLAYED
        )
        if is_ood_early:
            filter_reasons.append(f"OOD (<{config.MIN_TRAINING_GAMES_PLAYED}g)")

        prev_s_side = _clean_opt_str(prev_logged.get("spread_pick_side")) if prev_logged else ""
        prev_t_side = _clean_opt_str(prev_logged.get("total_pick_side")) if prev_logged else ""
        prev_m_side = _clean_opt_str(prev_logged.get("ml_pick_side")) if prev_logged else ""

        spread_is_locked = prev_s_side in ("HOME", "AWAY") and not is_ood_early
        total_is_locked = prev_t_side in ("OVER", "UNDER") and not is_ood_early
        ml_is_locked = prev_m_side in ("HOME", "AWAY") and not is_ood_early

        locked_ml_side = ""
        if ml_is_locked and prev_logged is not None:
            locked_ml_side = ("AWAY" if prev_m_side == "HOME" else "HOME") if swapped_prev else prev_m_side

        # --- 1. Spread Play (Immutable; Concave Saturation + Adverse Steam Guard) ---
        spread_pick_side = "PASS"
        spread_pick_team = ""
        spread_pick_team_id = ""
        spread_pick_line = None
        spread_pick_juice = None
        spread_edge_pts = 0.0
        spread_cover_prob = 0.0
        spread_edge_pct = 0.0
        is_sweet_spot = False
        init_s_line = None
        init_s_juice = None

        if spread_is_locked and prev_logged is not None:
            spread_pick_side = ("AWAY" if prev_s_side == "HOME" else "HOME") if swapped_prev else prev_s_side
            default_tid = h_id if spread_pick_side == "HOME" else a_id
            default_tname = h_name if spread_pick_side == "HOME" else a_name
            spread_pick_team = _clean_opt_str(prev_logged.get("spread_pick_team")) or default_tname
            spread_pick_team_id = _clean_opt_str(prev_logged.get("spread_pick_team_id")) or default_tid
            init_s_line = _clean_opt_float(prev_logged.get("initial_spread_line"))
            if init_s_line is None:
                init_s_line = _clean_opt_float(prev_logged.get("spread_pick_line"))
            init_s_juice = _clean_opt_int(prev_logged.get("initial_spread_juice"))
            if init_s_juice is None:
                init_s_juice = _clean_opt_int(prev_logged.get("spread_pick_juice")) or config.DEFAULT_JUICE
            spread_pick_line = init_s_line
            spread_pick_juice = init_s_juice
            spread_edge_pts = float(prev_logged.get("spread_edge_pts") or 0.0)
            spread_cover_prob = float(prev_logged.get("spread_cover_prob") or 0.0)
            spread_edge_pct = float(prev_logged.get("spread_edge_pct") or 0.0)
            is_sweet_spot = bool(prev_logged.get("is_sweet_spot", False))
        elif not is_ood_early and book_spread is not None:
            home_cover_edge = p_margin + book_spread
            best_edge = round(abs(home_cover_edge), 2)
            cand_side = "HOME" if home_cover_edge > 0 else "AWAY"

            adverse_steam = 0.0
            if open_spread is not None:
                adverse_steam = (
                    (book_spread - open_spread)
                    if cand_side == "HOME"
                    else (open_spread - book_spread)
                )

            if abs(book_spread) > config.MAX_ACTIVE_BOOK_SPREAD:
                if best_edge >= min_spread_edge:
                    filter_reasons.append(f"Buy-Game (>{config.MAX_ACTIVE_BOOK_SPREAD:.1f}pt)")
            elif best_edge > config.SPREAD_MAX_SANE_EDGE:
                filter_reasons.append(f"Divergence (>{config.SPREAD_MAX_SANE_EDGE:.1f}pt)")
            elif best_edge >= min_spread_edge:
                if open_spread is not None and adverse_steam >= max_adverse_sp:
                    filter_reasons.append(f"Adverse Steam (+{adverse_steam:.1f}p)")
                elif ml_is_locked and cand_side == locked_ml_side:
                    filter_reasons.append("De-corr (Locked ML)")
                else:
                    if cand_side == "HOME":
                        cand_team, cand_tid = h_name, h_id
                        cand_line = round(book_spread, 1)
                        cand_juice = h_s_juice if h_s_juice is not None else config.DEFAULT_JUICE
                        picked_cov_margin = home_cover_edge
                    else:
                        cand_team, cand_tid = a_name, a_id
                        cand_line = round(-book_spread, 1)
                        cand_juice = a_s_juice if a_s_juice is not None else config.DEFAULT_JUICE
                        picked_cov_margin = -home_cover_edge

                    eff_cov_edge = trust_scale * float(np.tanh(picked_cov_margin / trust_scale))
                    blended_cov_margin = spread_prec_w * eff_cov_edge
                    cov_p = float(np.clip(norm.cdf(blended_cov_margin / eff_spread_std), 0.01, 0.99))
                    s_imp = american_to_implied_prob(cand_juice) or 0.5238
                    cand_edge_pct = round((cov_p - s_imp) * 100.0, 1)

                    if cand_edge_pct < config.MIN_SPREAD_EDGE_PCT:
                        filter_reasons.append(f"Juice ({cand_juice})")
                    else:
                        spread_pick_side = cand_side
                        spread_pick_team = cand_team
                        spread_pick_team_id = cand_tid
                        spread_pick_line = cand_line
                        spread_pick_juice = cand_juice
                        init_s_line = cand_line
                        init_s_juice = cand_juice
                        spread_edge_pts = best_edge
                        spread_cover_prob = round(cov_p * 100.0, 1)
                        spread_edge_pct = cand_edge_pct
                        is_sweet_spot = (
                            config.SWEET_SPOT_EDGE_MIN <= spread_edge_pts <= config.SWEET_SPOT_EDGE_MAX
                            and abs(book_spread) <= config.SWEET_SPOT_MAX_BOOK_SPREAD
                        )
            elif best_edge >= config.SPREAD_EDGE_THRESHOLD:
                filter_reasons.append(f"High Vol (req {min_spread_edge:.1f}p)")

        # --- 2. Dedicated Totals Play via Two-Component OT Mixture + Steam Guard ---
        total_pick_side = "PASS"
        total_pick_line = None
        total_pick_juice = None
        total_edge_pts = 0.0
        total_cover_prob = 0.0
        total_edge_pct = 0.0
        init_t_line = None
        init_t_juice = None

        if total_is_locked and prev_logged is not None:
            total_pick_side = prev_t_side
            init_t_line = _clean_opt_float(prev_logged.get("initial_total_line"))
            if init_t_line is None:
                init_t_line = _clean_opt_float(prev_logged.get("total_pick_line"))
            init_t_juice = _clean_opt_int(prev_logged.get("initial_total_juice"))
            if init_t_juice is None:
                init_t_juice = _clean_opt_int(prev_logged.get("total_pick_juice")) or config.DEFAULT_JUICE
            total_pick_line = init_t_line
            total_pick_juice = init_t_juice
            total_edge_pts = float(prev_logged.get("total_edge_pts") or 0.0)
            total_cover_prob = float(prev_logged.get("total_cover_prob") or 0.0)
            total_edge_pct = float(prev_logged.get("total_edge_pct") or 0.0)
        elif not is_ood_early and book_total is not None:
            tot_diff = p_total - book_total
            abs_tot_diff = round(abs(tot_diff), 2)
            cand_t_side = "OVER" if tot_diff > 0 else "UNDER"

            adverse_tot_steam = 0.0
            if open_total is not None:
                adverse_tot_steam = (
                    (open_total - book_total)
                    if cand_t_side == "OVER"
                    else (book_total - open_total)
                )

            if (
                median_slate_total is not None
                and abs(book_total - median_slate_total) >= config.TOTAL_PLAUSIBILITY_MAX_DEV
            ):
                filter_reasons.append("Implausible total")
            elif abs_tot_diff > config.TOTAL_MAX_SANE_EDGE:
                filter_reasons.append(f"Total Gap (>{config.TOTAL_MAX_SANE_EDGE:.0f}pt)")
            elif abs_tot_diff >= min_total_edge:
                if open_total is not None and adverse_tot_steam >= max_adverse_tot:
                    filter_reasons.append(f"Tot Steam (+{adverse_tot_steam:.1f}p)")
                else:
                    book_reg_equiv = book_total - (p_ot * ot_pts)
                    mu_reg_post = (
                        (1.0 - _TOTAL_COVER_PRECISION_WEIGHT) * book_reg_equiv
                        + _TOTAL_COVER_PRECISION_WEIGHT * mu_reg
                    )
                    p_over_mix = float(mixture_over_prob(book_total, mu_reg_post, eff_total_std, p_ot))
                    p_under_mix = 1.0 - p_over_mix

                    if cand_t_side == "OVER":
                        cand_t_juice = o_juice if o_juice is not None else config.DEFAULT_JUICE
                        tot_cov_p = p_over_mix
                    else:
                        cand_t_juice = u_juice if u_juice is not None else config.DEFAULT_JUICE
                        tot_cov_p = p_under_mix

                    t_imp = american_to_implied_prob(cand_t_juice) or 0.5238
                    cand_tot_edge_pct = round((tot_cov_p - t_imp) * 100.0, 1)

                    if cand_tot_edge_pct < config.MIN_TOTAL_EDGE_PCT:
                        filter_reasons.append(f"Tot Juice ({cand_t_juice})")
                    else:
                        total_pick_side = cand_t_side
                        total_pick_line = round(book_total, 1)
                        total_pick_juice = cand_t_juice
                        init_t_line = total_pick_line
                        init_t_juice = cand_t_juice
                        total_edge_pts = abs_tot_diff
                        total_cover_prob = round(tot_cov_p * 100.0, 1)
                        total_edge_pct = cand_tot_edge_pct
            elif abs_tot_diff >= config.TOTAL_EDGE_THRESHOLD:
                filter_reasons.append(f"Tot High Vol (req {min_total_edge:.1f}p)")

        # --- 3. Probit Bayesian + Power De-Vigged +EV Moneyline ---
        imp_h = american_to_implied_prob(h_ml)
        imp_a = american_to_implied_prob(a_ml)
        if imp_h is not None and imp_a is not None and (imp_h + imp_a) > 0.0:
            novig_h, novig_a = power_devig_probs(imp_h, imp_a)
            if book_spread is not None:
                fair_mkt_margin = _fair_market_margin_from_spread(
                    book_spread, h_s_juice, a_s_juice, eff_spread_std
                )
            else:
                fair_mkt_margin = eff_spread_std * float(norm.ppf(np.clip(novig_h, 0.02, 0.98)))
            z_disagree = (p_margin - fair_mkt_margin) / eff_spread_std
            z_post_h = float(norm.ppf(np.clip(novig_h, 0.01, 0.99))) + ml_post_w * z_disagree
            blend_h = float(np.clip(norm.cdf(z_post_h), 0.01, 0.99))
            blend_a = float(1.0 - blend_h)
        else:
            blend_h = raw_h_prob
            blend_a = raw_a_prob

        ml_pick_side = "PASS"
        ml_pick_team = ""
        ml_pick_team_id = ""
        ml_pick_odds = None
        ml_edge_pct = 0.0
        ml_model_prob = None
        init_ml_odds = None
        ml_kelly_stake = 0.0

        if ml_is_locked and prev_logged is not None:
            ml_pick_side = locked_ml_side
            default_ml_tid = h_id if ml_pick_side == "HOME" else a_id
            default_ml_tname = h_name if ml_pick_side == "HOME" else a_name
            ml_pick_team = _clean_opt_str(prev_logged.get("ml_pick_team")) or default_ml_tname
            ml_pick_team_id = _clean_opt_str(prev_logged.get("ml_pick_team_id")) or default_ml_tid
            init_ml_odds = _clean_opt_int(prev_logged.get("initial_ml_odds"))
            if init_ml_odds is None:
                init_ml_odds = _clean_opt_int(prev_logged.get("ml_pick_odds"))
            ml_pick_odds = init_ml_odds
            ml_edge_pct = float(prev_logged.get("ml_edge_pct") or 0.0)
            ml_model_prob = _clean_opt_float(prev_logged.get("ml_model_prob"))
            if ml_model_prob is not None and ml_pick_odds is not None:
                ml_kelly_stake = compute_kelly_stake(ml_model_prob / 100.0, ml_pick_odds)
            ml_picked_count += 1
        elif is_ood_early:
            ml_skip_counts["ood_early"] += 1
        elif not has_calibrated_resid:
            ml_skip_counts["uncalibrated_meta"] += 1
        elif imp_h is None or imp_a is None:
            ml_skip_counts["missing_odds"] += 1
        elif book_spread is not None and abs(book_spread) > config.MAX_ACTIVE_BOOK_SPREAD:
            ml_skip_counts["buy_game_guard"] += 1
        elif book_spread is not None and abs(p_margin + book_spread) > config.SPREAD_MAX_SANE_EDGE:
            ml_skip_counts["divergence_guard"] += 1
        elif book_spread is not None and round(abs(p_margin + book_spread), 2) < ml_min_gap:
            ml_skip_counts["spread_gap_too_small"] += 1
        else:
            ml_candidates: list[tuple[float, str, str, str, int, float]] = []
            for side_lbl, team_lbl, tid_lbl, ml_odds_val, imp_val, blend_p in (
                ("HOME", h_name, h_id, h_ml, imp_h, blend_h),
                ("AWAY", a_name, a_id, a_ml, imp_a, blend_a),
            ):
                if ml_odds_val is None or imp_val is None:
                    continue
                if spread_pick_side == side_lbl:
                    ml_skip_counts["decorr_guard"] += 1
                    continue
                if (
                    open_spread is not None
                    and book_spread is not None
                    and ((book_spread - open_spread) if side_lbl == "HOME" else (open_spread - book_spread)) >= max_adverse_sp
                ):
                    ml_skip_counts["adverse_steam_guard"] += 1
                    continue
                if ml_odds_val < config.ML_MAX_CHALK_ODDS or ml_odds_val > ml_max_dog:
                    ml_skip_counts["chalk_guard"] += 1
                    continue
                if round(blend_p, 3) < config.ML_MIN_WIN_PROB:
                    ml_skip_counts["prob_guard"] += 1
                    continue
                edge_ev = blend_p - imp_val
                roi_ev = blend_p * american_to_profit_per_unit(ml_odds_val) - (1.0 - blend_p)
                if round(edge_ev * 100.0, 2) >= round(config.ML_EDGE_THRESHOLD * 100.0, 2) and roi_ev > 0.0:
                    ml_candidates.append((edge_ev, side_lbl, team_lbl, tid_lbl, ml_odds_val, blend_p))
                else:
                    ml_skip_counts["edge_below_thresh"] += 1

            if ml_candidates:
                ml_candidates.sort(key=lambda x: x[0], reverse=True)
                best_ml_edge, ml_pick_side, ml_pick_team, ml_pick_team_id, ml_pick_odds, ml_blend_p = ml_candidates[0]
                init_ml_odds = ml_pick_odds
                ml_edge_pct = round(best_ml_edge * 100.0, 2)
                ml_model_prob = round(ml_blend_p * 100.0, 1)
                ml_kelly_stake = compute_kelly_stake(ml_blend_p, ml_pick_odds)
                ml_picked_count += 1

        rec = {
            "game_id": gid,
            "model_version": config.MODEL_VERSION,
            "season": int(row.get("season") or 0),
            "game_date": str(row["game_date"]),
            "tipoff_utc": str(row.get("tipoff_utc") or ""),
            "tipoff_ct": str(row.get("tipoff_ct") or "TBD"),
            "game_state": state,
            "completed": bool(row.get("completed", False)),
            "is_neutral": bool(row.get("is_neutral", False)),
            "home_team_id": h_id,
            "home_team_name": h_name,
            "away_team_id": a_id,
            "away_team_name": a_name,
            "home_pts": row.get("home_pts"),
            "away_pts": row.get("away_pts"),
            "home_games_played": h_gp,
            "away_games_played": a_gp,
            "eff_spread_std": round(eff_spread_std, 4),
            "eff_total_std": round(eff_total_std, 4),
            "book_spread": book_spread,
            "book_total": book_total,
            "open_spread": open_spread,
            "open_total": open_total,
            "home_spread_juice": h_s_juice,
            "away_spread_juice": a_s_juice,
            "over_juice": o_juice,
            "under_juice": u_juice,
            "home_ml": h_ml,
            "away_ml": a_ml,
            "odds_provider": row.get("odds_provider") or "",
            "lines_captured": lines_captured,
            "home_inj_impact": float(h_inj_vec[idx]),
            "away_inj_impact": float(a_inj_vec[idx]),
            "injury_notes": inj_summary,
            "filter_note": " · ".join(filter_reasons),
            "min_spread_edge": min_spread_edge,
            "min_total_edge": min_total_edge,
            "spread_is_locked": spread_is_locked,
            "total_is_locked": total_is_locked,
            "ml_is_locked": ml_is_locked,
            "kelly_stake": ml_kelly_stake,
            "proj_home_pts": p_home,
            "proj_away_pts": p_away,
            "proj_home_margin": p_margin,
            "proj_spread": p_spread,
            "proj_total_pts": p_total,
            "home_win_prob": round(raw_h_prob * 100.0, 1),
            "away_win_prob": round(raw_a_prob * 100.0, 1),
            "spread_pick_side": spread_pick_side,
            "spread_pick_team": spread_pick_team,
            "spread_pick_team_id": spread_pick_team_id,
            "spread_pick_line": spread_pick_line,
            "spread_pick_juice": spread_pick_juice,
            "spread_edge_pts": spread_edge_pts,
            "spread_cover_prob": spread_cover_prob,
            "spread_edge_pct": spread_edge_pct,
            "is_sweet_spot": bool(is_sweet_spot),
            "total_pick_side": total_pick_side,
            "total_pick_line": total_pick_line,
            "total_pick_juice": total_pick_juice,
            "total_edge_pts": total_edge_pts,
            "total_cover_prob": total_cover_prob,
            "total_edge_pct": total_edge_pct,
            "ml_pick_side": ml_pick_side,
            "ml_pick_team": ml_pick_team,
            "ml_pick_team_id": ml_pick_team_id,
            "ml_pick_odds": ml_pick_odds,
            "ml_edge_pct": ml_edge_pct,
            "ml_model_prob": ml_model_prob,
            "initial_spread_line": init_s_line,
            "initial_spread_juice": init_s_juice,
            "initial_total_line": init_t_line,
            "initial_total_juice": init_t_juice,
            "initial_ml_odds": init_ml_odds,
        }
        rec["has_active_pick"] = (
            spread_pick_side != "PASS" or total_pick_side != "PASS" or ml_pick_side != "PASS"
        )
        rec["max_edge_score"] = _compute_edge_sort_score(rec)
        out_rows.append(rec)

    pred_df = pd.DataFrame(out_rows).sort_values(
        ["has_active_pick", "max_edge_score", "tipoff_utc", "game_id"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)

    logger.info("ML guard telemetry (picked=%d): %s", ml_picked_count, ml_skip_counts)
    audit_active_picks(pred_df)
    return pred_df


def _compute_edge_sort_score(rec: dict[str, Any]) -> float:
    """Rank active signals consistently by normalized edge strength."""
    s_edge = safe_float(rec.get("spread_edge_pts"), 0.0) or 0.0
    t_edge = safe_float(rec.get("total_edge_pts"), 0.0) or 0.0
    m_edge = safe_float(rec.get("ml_edge_pct"), 0.0) or 0.0
    sweet_bonus = 1.5 if bool(rec.get("is_sweet_spot", False)) else 0.0
    return round(max(s_edge + sweet_bonus, t_edge * 0.85, m_edge * 0.55), 3)
