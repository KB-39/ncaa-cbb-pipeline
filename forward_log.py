"""Append-only forward logging, CLV tracking, ID/team-keyed grading & snapshot audit."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

import config
from data_fetcher import get_central_now_str
from predict import american_to_implied_prob, american_to_profit_per_unit

logger = logging.getLogger(__name__)

LOG_COLUMNS = [
    "game_id",
    "model_version",
    "season",
    "game_date",
    "tipoff_utc",
    "tipoff_ct",
    "game_state",
    "completed",
    "is_neutral",
    "home_team_id",
    "home_team_name",
    "away_team_id",
    "away_team_name",
    "proj_home_pts",
    "proj_away_pts",
    "proj_home_margin",
    "proj_spread",
    "proj_total_pts",
    "home_win_prob",
    "away_win_prob",
    "eff_spread_std",
    "eff_total_std",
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
    "lines_captured",
    "filter_note",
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
    "spread_clv",
    "total_clv",
    "ml_clv",
    "injury_notes",
    "actual_home_pts",
    "actual_away_pts",
    "spread_result",
    "spread_units",
    "spread_cover_margin",
    "total_result",
    "total_units",
    "total_cover_margin",
    "ml_result",
    "ml_units",
    "ml_win_margin",
    "graded",
]

SNAPSHOT_COLS = [
    "snapshot_logged_at_ct",
    "game_id",
    "model_version",
    "game_date",
    "game_state",
    "away_team_name",
    "home_team_name",
    "book_spread",
    "book_total",
    "open_spread",
    "open_total",
    "odds_provider",
    "spread_pick_side",
    "spread_pick_line",
    "spread_edge_pts",
    "total_pick_side",
    "total_pick_line",
    "total_edge_pts",
    "ml_pick_side",
    "ml_pick_odds",
    "ml_edge_pct",
]


def _norm_sig_val(val: Any) -> str:
    if val is None or pd.isna(val) or str(val).strip() == "":
        return ""
    try:
        return f"{float(val):.2f}"
    except (TypeError, ValueError):
        return str(val).strip()


def _clean_id(val: Any) -> str:
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]
    return s


def load_projections_log() -> pd.DataFrame:
    """Load forward log CSV safely with canonical column order and dtypes."""
    if not config.PROJECTIONS_LOG_FILE.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    try:
        df = pd.read_csv(
            config.PROJECTIONS_LOG_FILE,
            dtype={
                "game_id": str,
                "home_team_id": str,
                "away_team_id": str,
                "spread_pick_team_id": str,
                "ml_pick_team_id": str,
                "filter_note": str,
            },
        )
        for col in LOG_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
        return df[LOG_COLUMNS].copy()
    except Exception as exc:
        logger.warning("Failed to read %s (%s); starting fresh.", config.PROJECTIONS_LOG_FILE, exc)
        return pd.DataFrame(columns=LOG_COLUMNS)


def save_projections_log(df: pd.DataFrame) -> None:
    """Persist sorted, deduplicated forward projections log."""
    config.ensure_directories()
    if df.empty:
        pd.DataFrame(columns=LOG_COLUMNS).to_csv(config.PROJECTIONS_LOG_FILE, index=False)
        return
    clean = (
        df.drop_duplicates(subset=["game_id"], keep="last")
        .sort_values(["game_date", "tipoff_utc", "game_id"])
        .reset_index(drop=True)
    )
    clean[LOG_COLUMNS].to_csv(config.PROJECTIONS_LOG_FILE, index=False)


def _append_pick_snapshots(pred_df: pd.DataFrame) -> None:
    """Maintain an append-only audit trail of pre-game active picks & line shifts."""
    if pred_df.empty:
        return
    active_pre = pred_df[
        (pred_df["game_state"].astype(str).str.lower() == "pre")
        & (pred_df["has_active_pick"] == True)  # noqa: E712
    ].copy()
    if active_pre.empty:
        return

    now_ct = get_central_now_str()
    active_pre["snapshot_logged_at_ct"] = now_ct
    for col in SNAPSHOT_COLS:
        if col not in active_pre.columns:
            active_pre[col] = np.nan
    new_snaps = active_pre[SNAPSHOT_COLS].copy()

    if config.PICK_HISTORY_SNAPSHOTS_FILE.exists():
        try:
            old_snaps = pd.read_csv(config.PICK_HISTORY_SNAPSHOTS_FILE, dtype={"game_id": str})
            for col in SNAPSHOT_COLS:
                if col not in old_snaps.columns:
                    old_snaps[col] = np.nan
        except Exception:
            old_snaps = pd.DataFrame(columns=SNAPSHOT_COLS)
    else:
        old_snaps = pd.DataFrame(columns=SNAPSHOT_COLS)

    sig_cols = [
        "spread_pick_side",
        "spread_pick_line",
        "total_pick_side",
        "total_pick_line",
        "ml_pick_side",
        "ml_pick_odds",
    ]
    latest_sigs: dict[str, tuple[str, ...]] = {}
    if not old_snaps.empty:
        for r in old_snaps.to_dict(orient="records"):
            latest_sigs[str(r["game_id"])] = tuple(_norm_sig_val(r.get(c)) for c in sig_cols)

    changed_rows = [
        r for r in new_snaps.to_dict(orient="records")
        if latest_sigs.get(str(r["game_id"])) != tuple(_norm_sig_val(r.get(c)) for c in sig_cols)
    ]
    if changed_rows:
        combined = pd.concat([old_snaps, pd.DataFrame(changed_rows)], ignore_index=True)
        combined[SNAPSHOT_COLS].to_csv(config.PICK_HISTORY_SNAPSHOTS_FILE, index=False)


def _compute_row_clv(row: dict[str, Any]) -> dict[str, Any]:
    """Calculate Closing Line Value (CLV) between initial pick line and closing book line."""
    out = dict(row)

    s_side = str(out.get("spread_pick_side") or "PASS")
    init_s = out.get("initial_spread_line")
    if pd.isna(init_s) or init_s is None:
        init_s = out.get("spread_pick_line")

    close_b_sp = out.get("book_spread")
    if s_side in ("HOME", "AWAY") and pd.notna(init_s) and pd.notna(close_b_sp):
        team_close = float(close_b_sp) if s_side == "HOME" else -float(close_b_sp)
        out["spread_clv"] = round(float(init_s) - team_close, 2)
    else:
        out["spread_clv"] = np.nan

    t_side = str(out.get("total_pick_side") or "PASS")
    init_t = out.get("initial_total_line")
    if pd.isna(init_t) or init_t is None:
        init_t = out.get("total_pick_line")

    close_b_tot = out.get("book_total")
    if t_side in ("OVER", "UNDER") and pd.notna(init_t) and pd.notna(close_b_tot):
        if t_side == "OVER":
            out["total_clv"] = round(float(close_b_tot) - float(init_t), 2)
        else:
            out["total_clv"] = round(float(init_t) - float(close_b_tot), 2)
    else:
        out["total_clv"] = np.nan

    m_side = str(out.get("ml_pick_side") or "PASS")
    init_m = out.get("initial_ml_odds")
    if pd.isna(init_m) or init_m is None:
        init_m = out.get("ml_pick_odds")

    close_ml = out.get("home_ml") if m_side == "HOME" else out.get("away_ml")
    if m_side in ("HOME", "AWAY") and pd.notna(init_m) and pd.notna(close_ml):
        pick_imp = american_to_implied_prob(init_m)
        close_imp = american_to_implied_prob(close_ml)
        if pick_imp is not None and close_imp is not None:
            out["ml_clv"] = round((close_imp - pick_imp) * 100.0, 2)
        else:
            out["ml_clv"] = np.nan
    else:
        out["ml_clv"] = np.nan

    return out


def _grade_single_row(row: dict[str, Any], actual_h: float, actual_a: float) -> dict[str, Any]:
    """Grade picks strictly by team ID (falling back to team name) at locked line."""
    out = _compute_row_clv(row)
    out["actual_home_pts"] = int(round(actual_h))
    out["actual_away_pts"] = int(round(actual_a))
    out["game_state"] = "post"
    out["completed"] = True
    out["graded"] = True

    h_id = _clean_id(out.get("home_team_id"))
    a_id = _clean_id(out.get("away_team_id"))
    h_name = str(out.get("home_team_name") or "").strip()
    a_name = str(out.get("away_team_name") or "").strip()
    actual_margin = actual_h - actual_a
    actual_total = actual_h + actual_a

    # 1. Spread Grading (Keyed by Team ID / Name)
    s_side = str(out.get("spread_pick_side") or "PASS")
    s_tid = _clean_id(out.get("spread_pick_team_id"))
    s_team = str(out.get("spread_pick_team") or "").strip()
    s_line = out.get("spread_pick_line")
    if s_side in ("HOME", "AWAY") and s_line is not None and not pd.isna(s_line):
        line_val = float(s_line)
        if s_tid and (s_tid == h_id or s_tid == a_id):
            picked_pts = actual_h if s_tid == h_id else actual_a
            opp_pts = actual_a if s_tid == h_id else actual_h
            cover_margin = (picked_pts - opp_pts) + line_val
        elif s_team and (s_team == h_name or s_team == a_name):
            picked_pts = actual_h if s_team == h_name else actual_a
            opp_pts = actual_a if s_team == h_name else actual_h
            cover_margin = (picked_pts - opp_pts) + line_val
        else:
            cover_margin = (actual_margin + line_val) if s_side == "HOME" else (-actual_margin + line_val)

        out["spread_cover_margin"] = round(cover_margin, 1)

        juice = out.get("spread_pick_juice")
        if juice is None or pd.isna(juice) or abs(float(juice)) < config.MIN_AMERICAN_ODDS_ABS:
            juice = config.DEFAULT_JUICE
            out["spread_pick_juice"] = config.DEFAULT_JUICE

        if cover_margin > 0:
            out["spread_result"] = "WIN"
            out["spread_units"] = round(american_to_profit_per_unit(juice), 4)
        elif cover_margin < 0:
            out["spread_result"] = "LOSS"
            out["spread_units"] = -1.0
        else:
            out["spread_result"] = "PUSH"
            out["spread_units"] = 0.0
    else:
        out["spread_result"] = ""
        out["spread_units"] = np.nan
        out["spread_cover_margin"] = np.nan

    # 2. Total Grading
    t_side = str(out.get("total_pick_side") or "PASS")
    t_line = out.get("total_pick_line")
    if t_side in ("OVER", "UNDER") and t_line is not None and not pd.isna(t_line):
        line_val = float(t_line)
        diff = actual_total - line_val if t_side == "OVER" else line_val - actual_total
        out["total_cover_margin"] = round(diff, 1)

        juice = out.get("total_pick_juice")
        if juice is None or pd.isna(juice) or abs(float(juice)) < config.MIN_AMERICAN_ODDS_ABS:
            juice = config.DEFAULT_JUICE
            out["total_pick_juice"] = config.DEFAULT_JUICE

        if diff > 0:
            out["total_result"] = "WIN"
            out["total_units"] = round(american_to_profit_per_unit(juice), 4)
        elif diff < 0:
            out["total_result"] = "LOSS"
            out["total_units"] = -1.0
        else:
            out["total_result"] = "PUSH"
            out["total_units"] = 0.0
    else:
        out["total_result"] = ""
        out["total_units"] = np.nan
        out["total_cover_margin"] = np.nan

    # 3. Moneyline Grading (Keyed by Team ID / Name)
    m_side = str(out.get("ml_pick_side") or "PASS")
    m_tid = _clean_id(out.get("ml_pick_team_id"))
    m_team = str(out.get("ml_pick_team") or "").strip()
    m_odds = out.get("ml_pick_odds")
    if m_side in ("HOME", "AWAY") and m_odds is not None and not pd.isna(m_odds):
        if abs(float(m_odds)) < config.MIN_AMERICAN_ODDS_ABS:
            m_odds = config.DEFAULT_JUICE

        if m_tid and (m_tid == h_id or m_tid == a_id):
            ml_picked_pts = actual_h if m_tid == h_id else actual_a
            ml_opp_pts = actual_a if m_tid == h_id else actual_h
            win_margin = ml_picked_pts - ml_opp_pts
        elif m_team and (m_team == h_name or m_team == a_name):
            ml_picked_pts = actual_h if m_team == h_name else actual_a
            ml_opp_pts = actual_a if m_team == h_name else actual_h
            win_margin = ml_picked_pts - ml_opp_pts
        else:
            win_margin = actual_margin if m_side == "HOME" else -actual_margin

        out["ml_win_margin"] = int(round(win_margin))

        if win_margin > 0:
            out["ml_result"] = "WIN"
            out["ml_units"] = round(american_to_profit_per_unit(m_odds), 4)
        elif win_margin < 0:
            out["ml_result"] = "LOSS"
            out["ml_units"] = -1.0
        else:
            out["ml_result"] = "PUSH"
            out["ml_units"] = 0.0
    else:
        out["ml_result"] = ""
        out["ml_units"] = np.nan
        out["ml_win_margin"] = np.nan

    return out


def grade_historical_projections(hist_df: pd.DataFrame) -> pd.DataFrame:
    """Grade completed games safely matching team IDs in either direction."""
    log_df = load_projections_log()
    if log_df.empty or hist_df.empty:
        return log_df

    hist_lookup: dict[str, dict[str, Any]] = {}
    for r in hist_df[["game_id", "home_team_id", "away_team_id", "home_pts", "away_pts"]].to_dict(
        orient="records"
    ):
        hist_lookup[str(r["game_id"])] = r

    updated_rows: list[dict[str, Any]] = []
    changed = False

    for row in log_df.to_dict(orient="records"):
        gid = str(row["game_id"])
        hist_match = hist_lookup.get(gid)

        if hist_match is not None:
            h_id = _clean_id(row.get("home_team_id"))
            a_id = _clean_id(row.get("away_team_id"))
            m_h_id = _clean_id(hist_match["home_team_id"])
            m_a_id = _clean_id(hist_match["away_team_id"])

            matched = False
            act_h = float(hist_match["home_pts"])
            act_a = float(hist_match["away_pts"])

            if m_h_id == h_id and m_a_id == a_id:
                matched = True
            elif m_h_id == a_id and m_a_id == h_id:
                matched = True
                act_h = float(hist_match["away_pts"])
                act_a = float(hist_match["home_pts"])

            if matched:
                needs_grade = not bool(row.get("graded") is True)
                curr_res = str(row.get("spread_result") or "")
                s_side = str(row.get("spread_pick_side") or "")
                t_side = str(row.get("total_pick_side") or "")
                m_side = str(row.get("ml_pick_side") or "")

                has_sp = s_side in ("HOME", "AWAY")
                has_tot = t_side in ("OVER", "UNDER")
                has_ml = m_side in ("HOME", "AWAY")

                needs_margin = has_sp and pd.isna(row.get("spread_cover_margin")) and (curr_res in ("WIN", "LOSS", "PUSH"))
                needs_clv = (
                    (has_sp and pd.isna(row.get("spread_clv")) and pd.notna(row.get("book_spread")))
                    or (has_tot and pd.isna(row.get("total_clv")) and pd.notna(row.get("book_total")))
                    or (
                        has_ml
                        and pd.isna(row.get("ml_clv"))
                        and pd.notna(row.get("home_ml") if m_side == "HOME" else row.get("away_ml"))
                    )
                )
                needs_unit_backfill = (
                    (curr_res in ("WIN", "LOSS") and pd.isna(row.get("spread_units")))
                    or (str(row.get("total_result") or "") in ("WIN", "LOSS") and pd.isna(row.get("total_units")))
                    or (str(row.get("ml_result") or "") in ("WIN", "LOSS") and pd.isna(row.get("ml_units")))
                )

                if needs_grade or needs_margin or needs_clv or needs_unit_backfill:
                    row = _grade_single_row(row, act_h, act_a)
                    changed = True

        updated_rows.append(row)

    out_df = pd.DataFrame(updated_rows, columns=LOG_COLUMNS)
    if changed:
        save_projections_log(out_df)
        logger.info("Updated and graded forward projection log (%d total rows).", len(out_df))
    return out_df


def upsert_todays_projections(pred_df: pd.DataFrame, hist_df: pd.DataFrame) -> pd.DataFrame:
    """Upsert today's predictions into historical_projections.csv."""
    log_df = load_projections_log()
    if pred_df.empty:
        return grade_historical_projections(hist_df)

    _append_pick_snapshots(pred_df)

    existing_map: dict[str, dict[str, Any]] = {}
    if not log_df.empty:
        for r in log_df.to_dict(orient="records"):
            existing_map[str(r["game_id"])] = r

    for row in pred_df.to_dict(orient="records"):
        gid = str(row["game_id"])
        prev = existing_map.get(gid)
        cur_state = str(row.get("game_state", "pre")).lower()

        if prev is not None and str(prev.get("game_state", "pre")).lower() != "pre":
            prev["game_state"] = cur_state
            prev["completed"] = bool(row.get("completed", False))
            swapped = (
                _clean_id(prev.get("home_team_id")) == _clean_id(row.get("away_team_id"))
                and _clean_id(prev.get("away_team_id")) == _clean_id(row.get("home_team_id"))
            )
            h_pts_val = row.get("away_pts") if swapped else row.get("home_pts")
            a_pts_val = row.get("home_pts") if swapped else row.get("away_pts")
            if h_pts_val is not None and not pd.isna(h_pts_val):
                prev["actual_home_pts"] = int(h_pts_val)
            if a_pts_val is not None and not pd.isna(a_pts_val):
                prev["actual_away_pts"] = int(a_pts_val)
            existing_map[gid] = prev
            continue

        new_entry = {col: row.get(col, np.nan) for col in LOG_COLUMNS}
        new_entry["game_id"] = gid
        new_entry["home_team_id"] = str(row["home_team_id"])
        new_entry["away_team_id"] = str(row["away_team_id"])
        new_entry["spread_pick_team_id"] = str(row.get("spread_pick_team_id") or "")
        new_entry["ml_pick_team_id"] = str(row.get("ml_pick_team_id") or "")
        new_entry["actual_home_pts"] = (
            int(row["home_pts"])
            if row.get("home_pts") is not None and not pd.isna(row.get("home_pts"))
            else np.nan
        )
        new_entry["actual_away_pts"] = (
            int(row["away_pts"])
            if row.get("away_pts") is not None and not pd.isna(row.get("away_pts"))
            else np.nan
        )
        new_entry["graded"] = False
        existing_map[gid] = new_entry

    merged_df = pd.DataFrame(list(existing_map.values()), columns=LOG_COLUMNS)
    save_projections_log(merged_df)
    return grade_historical_projections(hist_df)


def _summarize_bucket(
    df: pd.DataFrame,
    res_col: str,
    unit_col: str,
    clv_col: str | None = None,
    clv_suffix: str = "pt",
) -> dict[str, Any]:
    sub = df[df[res_col].isin(["WIN", "LOSS", "PUSH"])].copy()
    if sub.empty:
        return {
            "wins": 0,
            "losses": 0,
            "pushes": 0,
            "record": "0W – 0L (0P)",
            "win_pct": "—",
            "units": "+0.00u",
            "roi": "—",
            "n_bets": 0,
            "avg_clv": "—",
        }
    wins = int((sub[res_col] == "WIN").sum())
    losses = int((sub[res_col] == "LOSS").sum())
    pushes = int((sub[res_col] == "PUSH").sum())
    decided = wins + losses
    win_pct = f"{(wins / decided) * 100.0:.1f}%" if decided > 0 else "—"
    net_units = float(sub[unit_col].fillna(0.0).sum())
    risked = float(decided)
    roi = f"{(net_units / risked) * 100.0:+.1f}%" if risked > 0 else "—"

    avg_clv_str = "—"
    if clv_col and clv_col in sub.columns:
        valid_clv = sub[clv_col].dropna().astype(float)
        if not valid_clv.empty:
            mean_clv = float(valid_clv.mean())
            avg_clv_str = f"{mean_clv:+.2f} {clv_suffix}"

    return {
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "record": f"{wins}W – {losses}L ({pushes}P)",
        "win_pct": win_pct,
        "units": f"{net_units:+.2f}u",
        "roi": roi,
        "n_bets": len(sub),
        "avg_clv": avg_clv_str,
    }


def compute_live_performance_summary(log_df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate live forward P&L strictly starting from LIVE_PNL_START_DATE."""
    start_date = str(getattr(config, "LIVE_PNL_START_DATE", "") or "")
    if log_df.empty:
        graded = pd.DataFrame(columns=LOG_COLUMNS)
    else:
        mask = log_df["graded"] == True  # noqa: E712
        if start_date:
            mask = mask & (log_df["game_date"].astype(str) >= start_date)
        graded = log_df[mask].copy()

    sweet_df = graded[graded["is_sweet_spot"] == True] if not graded.empty else graded  # noqa: E712

    spread_mae = None
    total_mae = None
    su_wins = 0
    su_losses = 0
    su_pct = "—"

    if not graded.empty:
        valid_scores = graded.dropna(
            subset=["actual_home_pts", "actual_away_pts", "proj_home_margin", "proj_total_pts"]
        )
        if not valid_scores.empty:
            act_margin = valid_scores["actual_home_pts"].astype(float) - valid_scores["actual_away_pts"].astype(float)
            act_tot = valid_scores["actual_home_pts"].astype(float) + valid_scores["actual_away_pts"].astype(float)
            proj_m = valid_scores["proj_home_margin"].astype(float)
            spread_mae = round(float(np.mean(np.abs(act_margin - proj_m))), 2)
            total_mae = round(float(np.mean(np.abs(act_tot - valid_scores["proj_total_pts"].astype(float)))), 2)
            decided_su = (act_margin != 0.0) & (proj_m != 0.0)
            if decided_su.any():
                su_correct = (act_margin[decided_su] > 0.0) == (proj_m[decided_su] > 0.0)
                su_wins = int(su_correct.sum())
                su_losses = int((~su_correct).sum())
                su_pct = f"{(su_wins / (su_wins + su_losses)) * 100.0:.1f}%"

    return {
        "start_date": start_date,
        "n_graded_games": int(len(graded)),
        "sweet_spot": _summarize_bucket(sweet_df, "spread_result", "spread_units", clv_col="spread_clv", clv_suffix="pt"),
        "all_spreads": _summarize_bucket(graded, "spread_result", "spread_units", clv_col="spread_clv", clv_suffix="pt"),
        "totals": _summarize_bucket(graded, "total_result", "total_units", clv_col="total_clv", clv_suffix="pt"),
        "moneylines": _summarize_bucket(graded, "ml_result", "ml_units", clv_col="ml_clv", clv_suffix="%"),
        "live_spread_mae": spread_mae,
        "live_total_mae": total_mae,
        "su_wins": su_wins,
        "su_losses": su_losses,
        "su_pct": su_pct,
    }


def get_previous_slate_results(log_df: pd.DataFrame, today_et: str) -> tuple[str | None, pd.DataFrame]:
    """Return (most_recent_prior_date, graded_rows_df) strictly before today_et."""
    if log_df.empty:
        return None, pd.DataFrame()
    prior = log_df[
        (log_df["game_date"].astype(str) < str(today_et))
        & (log_df["graded"] == True)  # noqa: E712
    ].copy()
    if prior.empty:
        return None, pd.DataFrame()
    prev_date = str(prior["game_date"].max())
    day_df = prior[prior["game_date"].astype(str) == prev_date].copy()
    active_prev = day_df[
        day_df["spread_result"].isin(["WIN", "LOSS", "PUSH"])
        | day_df["total_result"].isin(["WIN", "LOSS", "PUSH"])
        | day_df["ml_result"].isin(["WIN", "LOSS", "PUSH"])
    ].copy()
    if active_prev.empty:
        active_prev = day_df.head(15).copy()
    return prev_date, active_prev.sort_values(["tipoff_utc", "game_id"]).reset_index(drop=True)
