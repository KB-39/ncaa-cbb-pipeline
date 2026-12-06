"""Live slate predictions, conditional uncertainty, market-blended EV & guards."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

import config
from data_fetcher import safe_float
from features import MARGIN_FEATURE_COLS, TOTAL_FEATURE_COLS, build_slate_features
from models import apply_spread_shrinkage, load_models

logger = logging.getLogger(__name__)


# ==============================================================================
# 1. ODDS & PROBABILITY CONVERSIONS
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


def _clean_opt_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    return float(val)


def _clean_opt_int(val: Any) -> int | None:
    if val is None or pd.isna(val):
        return None
    v = int(round(float(val)))
    return v if abs(v) >= config.MIN_AMERICAN_ODDS_ABS else None


# ==============================================================================
# 2. STICKY PRE-GAME LINE PERSISTENCE
# ==============================================================================
def _load_existing_log_map() -> dict[str, dict[str, Any]]:
    if not config.PROJECTIONS_LOG_FILE.exists():
        return {}
    try:
        log_df = pd.read_csv(config.PROJECTIONS_LOG_FILE, dtype={"game_id": str})
        if log_df.empty:
            return {}
        return {str(r["game_id"]): r for r in log_df.to_dict(orient="records")}
    except Exception:
        return {}


def apply_sticky_pregame_lines(slate_df: pd.DataFrame) -> pd.DataFrame:
    """Preserve pre-game book lines so post-tip-off runs never overwrite lines to N/A."""
    if slate_df.empty:
        return slate_df

    log_map = _load_existing_log_map()
    if not log_map:
        return slate_df

    df = slate_df.copy()
    odds_cols = (
        "book_spread",
        "book_total",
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

        state = str(row.get("game_state", "pre")).lower()
        for col in odds_cols:
            prev_val = prev.get(col)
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
                team_notes.append(f"{name} ({status}, 0m/14d baked in)")
            else:
                imp = float(r.get("impact_pts") or 0.0)
                if imp >= 0.3:
                    team_notes.append(f"{name} ({status}, -{imp:.1f}p)")
                else:
                    team_notes.append(f"{name} ({status})")
        notes[tid_str] = team_notes

    return impacts, notes


# ==============================================================================
# 4. SLATE INFERENCE & CONDITIONAL MARKET-CALIBRATED SIGNALS
# ==============================================================================
def generate_slate_predictions(
    hist_df: pd.DataFrame,
    slate_df: pd.DataFrame,
    inj_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Generate symmetric Margin, Dedicated Totals, and Market-Blended +EV signals.
    Uses sample-maturity conditional sigma so early-season uncertainty scales cleanly.
    """
    if slate_df.empty:
        return pd.DataFrame()

    sticky_slate = apply_sticky_pregame_lines(slate_df)
    feat_df = build_slate_features(hist_df, sticky_slate)
    model_margin, model_total, meta = load_models()

    base_spread_sigma = float(meta.get("spread_sigma", config.DEFAULT_SPREAD_SIGMA))
    base_total_sigma = float(meta.get("total_sigma", config.DEFAULT_TOTAL_SIGMA))
    team_impacts, team_inj_notes = _aggregate_team_injury_impacts(
        inj_df if inj_df is not None else pd.DataFrame()
    )

    raw_margin = model_margin.predict(feat_df[MARGIN_FEATURE_COLS])
    raw_total = model_total.predict(feat_df[TOTAL_FEATURE_COLS])

    h_inj_vec = np.array([team_impacts.get(str(t), 0.0) for t in feat_df["home_team_id"]], dtype=float)
    a_inj_vec = np.array([team_impacts.get(str(t), 0.0) for t in feat_df["away_team_id"]], dtype=float)

    adj_margin = raw_margin - h_inj_vec + a_inj_vec
    adj_total = raw_total - (0.40 * (h_inj_vec + a_inj_vec))

    raw_home = 0.5 * (adj_total + adj_margin)
    raw_away = 0.5 * (adj_total - adj_margin)
    proj_home_vec, proj_away_vec = apply_spread_shrinkage(raw_home, raw_away)

    maturity_vec = feat_df.get("sample_maturity", pd.Series(0.5, index=feat_df.index)).fillna(0.5).to_numpy(float)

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
        "spread_pick_line",
        "spread_pick_juice",
        "spread_edge_pts",
        "is_sweet_spot",
        "total_pick_side",
        "total_pick_line",
        "total_pick_juice",
        "total_edge_pts",
        "ml_pick_side",
        "ml_pick_team",
        "ml_pick_odds",
        "ml_edge_pct",
        "ml_model_prob",
    )

    out_rows: list[dict[str, Any]] = []
    for idx, row in feat_df.iterrows():
        gid = str(row["game_id"])
        state = str(row.get("game_state", "pre")).lower()
        prev_logged = log_map.get(gid)

        h_name = str(row["home_team_name"])
        a_name = str(row["away_team_name"])
        h_id = str(row["home_team_id"])
        a_id = str(row["away_team_id"])

        h_notes = team_inj_notes.get(h_id, [])
        a_notes = team_inj_notes.get(a_id, [])
        inj_note_parts = []
        if a_notes:
            inj_note_parts.append(f"{a_name}: {', '.join(a_notes)}")
        if h_notes:
            inj_note_parts.append(f"{h_name}: {', '.join(h_notes)}")
        inj_summary = " | ".join(inj_note_parts)

        # Freeze pre-game projection & picks once game starts/finishes
        if state != "pre" and prev_logged and pd.notna(prev_logged.get("proj_home_pts")):
            frozen = {
                "game_id": gid,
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
                "home_games_played": int(row.get("home_games_played", 0)),
                "away_games_played": int(row.get("away_games_played", 0)),
                "book_spread": _clean_opt_float(prev_logged.get("book_spread")),
                "book_total": _clean_opt_float(prev_logged.get("book_total")),
                "home_spread_juice": _clean_opt_int(prev_logged.get("home_spread_juice")),
                "away_spread_juice": _clean_opt_int(prev_logged.get("away_spread_juice")),
                "over_juice": _clean_opt_int(prev_logged.get("over_juice")),
                "under_juice": _clean_opt_int(prev_logged.get("under_juice")),
                "home_ml": _clean_opt_int(prev_logged.get("home_ml")),
                "away_ml": _clean_opt_int(prev_logged.get("away_ml")),
                "odds_provider": prev_logged.get("odds_provider") or row.get("odds_provider"),
                "home_inj_impact": float(h_inj_vec[idx]),
                "away_inj_impact": float(a_inj_vec[idx]),
                "injury_notes": inj_summary or str(prev_logged.get("injury_notes") or ""),
                "filter_note": "",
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

        # Conditional uncertainty scaling for early-season sample maturity
        mat = float(np.clip(maturity_vec[idx], 0.0, 1.0))
        eff_spread_sigma = base_spread_sigma * (1.0 + 0.16 * (1.0 - mat))
        eff_total_sigma = base_total_sigma * (1.0 + 0.12 * (1.0 - mat))

        min_spread_edge = max(config.SPREAD_EDGE_THRESHOLD, config.SPREAD_EDGE_SIGMA_MULT * eff_spread_sigma)
        min_total_edge = max(config.TOTAL_EDGE_THRESHOLD, config.TOTAL_EDGE_SIGMA_MULT * eff_total_sigma)

        raw_h_prob = float(np.clip(norm.cdf(p_margin / eff_spread_sigma), 0.01, 0.99))
        raw_a_prob = float(1.0 - raw_h_prob)

        book_spread = _clean_opt_float(row.get("book_spread"))
        book_total = _clean_opt_float(row.get("book_total"))
        h_s_juice = _clean_opt_int(row.get("home_spread_juice"))
        a_s_juice = _clean_opt_int(row.get("away_spread_juice"))
        o_juice = _clean_opt_int(row.get("over_juice"))
        u_juice = _clean_opt_int(row.get("under_juice"))
        h_ml = _clean_opt_int(row.get("home_ml"))
        a_ml = _clean_opt_int(row.get("away_ml"))

        filter_reasons: list[str] = []

        # --- 1. Spread Play (Conditional Edge + Buy-Game & Divergence Guards) ---
        spread_pick_side = "PASS"
        spread_pick_team = ""
        spread_pick_line = None
        spread_pick_juice = None
        spread_edge_pts = 0.0
        is_sweet_spot = False

        if book_spread is not None:
            home_cover_edge = p_margin + book_spread
            best_edge = abs(home_cover_edge)
            if abs(book_spread) > config.MAX_ACTIVE_BOOK_SPREAD:
                if best_edge >= min_spread_edge:
                    filter_reasons.append(f"Buy-Game (>{config.MAX_ACTIVE_BOOK_SPREAD:.0f}pt)")
            elif best_edge > config.SPREAD_MAX_SANE_EDGE:
                filter_reasons.append(f"Divergence (>{config.SPREAD_MAX_SANE_EDGE:.1f}pt)")
            elif best_edge >= min_spread_edge:
                spread_edge_pts = round(best_edge, 2)
                if home_cover_edge > 0:
                    spread_pick_side = "HOME"
                    spread_pick_team = h_name
                    spread_pick_line = round(book_spread, 1)
                    spread_pick_juice = h_s_juice if h_s_juice is not None else config.DEFAULT_JUICE
                else:
                    spread_pick_side = "AWAY"
                    spread_pick_team = a_name
                    spread_pick_line = round(-book_spread, 1)
                    spread_pick_juice = a_s_juice if a_s_juice is not None else config.DEFAULT_JUICE
                is_sweet_spot = (
                    config.SWEET_SPOT_EDGE_MIN <= spread_edge_pts <= config.SWEET_SPOT_EDGE_MAX
                    and abs(book_spread) <= config.SWEET_SPOT_MAX_BOOK_SPREAD
                )

        # --- 2. Dedicated Totals Play (Conditional Sigma Edge) ---
        total_pick_side = "PASS"
        total_pick_line = None
        total_pick_juice = None
        total_edge_pts = 0.0

        if book_total is not None:
            tot_diff = p_total - book_total
            abs_tot_diff = abs(tot_diff)
            if abs_tot_diff > config.TOTAL_MAX_SANE_EDGE:
                filter_reasons.append(f"Total Gap (>{config.TOTAL_MAX_SANE_EDGE:.0f}pt)")
            elif abs_tot_diff >= min_total_edge:
                total_edge_pts = round(abs_tot_diff, 2)
                total_pick_line = round(book_total, 1)
                if tot_diff > 0:
                    total_pick_side = "OVER"
                    total_pick_juice = o_juice if o_juice is not None else config.DEFAULT_JUICE
                else:
                    total_pick_side = "UNDER"
                    total_pick_juice = u_juice if u_juice is not None else config.DEFAULT_JUICE

        # --- 3. Market-Blended +EV Moneyline Play (De-correlated from Spreads) ---
        imp_h = american_to_implied_prob(h_ml)
        imp_a = american_to_implied_prob(a_ml)
        if imp_h is not None and imp_a is not None and (imp_h + imp_a) > 0.0:
            novig_h = imp_h / (imp_h + imp_a)
            novig_a = imp_a / (imp_h + imp_a)
            blend_h = (config.ML_MODEL_BLEND_WEIGHT * raw_h_prob) + (config.ML_MARKET_BLEND_WEIGHT * novig_h)
            blend_a = (config.ML_MODEL_BLEND_WEIGHT * raw_a_prob) + (config.ML_MARKET_BLEND_WEIGHT * novig_a)
        else:
            blend_h = raw_h_prob
            blend_a = raw_a_prob

        ml_pick_side = "PASS"
        ml_pick_team = ""
        ml_pick_odds = None
        ml_edge_pct = 0.0
        ml_model_prob = None

        ml_candidates: list[tuple[float, str, str, int, float]] = []
        for side_lbl, team_lbl, ml_odds_val, imp_val, blend_p in (
            ("HOME", h_name, h_ml, imp_h, blend_h),
            ("AWAY", a_name, a_ml, imp_a, blend_a),
        ):
            if ml_odds_val is None or imp_val is None:
                continue
            if ml_odds_val < config.ML_MAX_CHALK_ODDS:
                continue
            if blend_p < config.ML_MIN_WIN_PROB:
                continue
            if spread_pick_side == side_lbl and ml_odds_val < config.ML_DECORR_DOG_MIN_ODDS:
                continue
            edge_ev = blend_p - imp_val
            if edge_ev >= config.ML_EDGE_THRESHOLD:
                ml_candidates.append((edge_ev, side_lbl, team_lbl, ml_odds_val, blend_p))

        if ml_candidates:
            ml_candidates.sort(key=lambda x: x[0], reverse=True)
            best_ml_edge, ml_pick_side, ml_pick_team, ml_pick_odds, ml_blend_p = ml_candidates[0]
            ml_edge_pct = round(best_ml_edge * 100.0, 2)
            ml_model_prob = round(ml_blend_p * 100.0, 1)

        rec = {
            "game_id": gid,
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
            "home_games_played": int(row.get("home_games_played", 0)),
            "away_games_played": int(row.get("away_games_played", 0)),
            "book_spread": book_spread,
            "book_total": book_total,
            "home_spread_juice": h_s_juice,
            "away_spread_juice": a_s_juice,
            "over_juice": o_juice,
            "under_juice": u_juice,
            "home_ml": h_ml,
            "away_ml": a_ml,
            "odds_provider": row.get("odds_provider") or "",
            "home_inj_impact": float(h_inj_vec[idx]),
            "away_inj_impact": float(a_inj_vec[idx]),
            "injury_notes": inj_summary,
            "filter_note": " · ".join(filter_reasons),
            "proj_home_pts": p_home,
            "proj_away_pts": p_away,
            "proj_home_margin": p_margin,
            "proj_spread": p_spread,
            "proj_total_pts": p_total,
            "home_win_prob": round(raw_h_prob * 100.0, 1),
            "away_win_prob": round(raw_a_prob * 100.0, 1),
            "spread_pick_side": spread_pick_side,
            "spread_pick_team": spread_pick_team,
            "spread_pick_line": spread_pick_line,
            "spread_pick_juice": spread_pick_juice,
            "spread_edge_pts": spread_edge_pts,
            "is_sweet_spot": bool(is_sweet_spot),
            "total_pick_side": total_pick_side,
            "total_pick_line": total_pick_line,
            "total_pick_juice": total_pick_juice,
            "total_edge_pts": total_edge_pts,
            "ml_pick_side": ml_pick_side,
            "ml_pick_team": ml_pick_team,
            "ml_pick_odds": ml_pick_odds,
            "ml_edge_pct": ml_edge_pct,
            "ml_model_prob": ml_model_prob,
        }
        rec["has_active_pick"] = (
            spread_pick_side != "PASS" or total_pick_side != "PASS" or ml_pick_side != "PASS"
        )
        rec["max_edge_score"] = _compute_edge_sort_score(rec)
        out_rows.append(rec)

    pred_df = pd.DataFrame(out_rows)
    return pred_df.sort_values(
        ["has_active_pick", "max_edge_score", "tipoff_utc", "game_id"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)


def _compute_edge_sort_score(rec: dict[str, Any]) -> float:
    """Rank active signals consistently by normalized edge strength."""
    s_edge = safe_float(rec.get("spread_edge_pts"), 0.0) or 0.0
    t_edge = safe_float(rec.get("total_edge_pts"), 0.0) or 0.0
    m_edge = safe_float(rec.get("ml_edge_pct"), 0.0) or 0.0
    sweet_bonus = 1.5 if bool(rec.get("is_sweet_spot", False)) else 0.0
    return round(max(s_edge + sweet_bonus, t_edge * 0.85, m_edge * 0.55), 3)
