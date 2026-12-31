"""Standalone zero-leakage Men's NCAA D-I 1st Half (1H) research & Kalshi replay."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

import config
from data_fetcher import (
    build_espn_session,
    fetch_json,
    get_central_now_str,
    get_eastern_today,
    safe_float,
    safe_int,
)
from exchange_client import (
    _kalshi_get,
    _parse_kalshi_event_date,
    _pick_price,
    build_di_team_matcher,
    evaluate_binary_contract_ev,
    exchange_fee_for_venue,
    match_team_id_in_text,
    match_two_teams_in_title,
)
from features import (
    MARGIN_FEATURE_COLS,
    TOTAL_FEATURE_COLS,
    build_historical_matchup_frame,
)
from models import (
    _RIDGE_ALPHAS,
    _build_regime_pure_folds,
    _compute_recency_weights,
    compute_ot_prob,
)
from predict import american_to_profit_per_unit

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

H1_SCORES_CACHE_FILE = config.DATA_DIR / "historical_1h_scores.parquet"
HIST_ODDS_CACHE_FILE = config.DATA_DIR / "historical_odds_cache.parquet"
H1_REPORT_FILE = config.REPORTS_DIR / "backtest_1h_report.md"

_H1_MARGIN_EXTRA_COLS = ["h1_margin_tilt_diff"]
_H1_TOTAL_EXTRA_COLS = ["h1_share_off_mean", "h1_share_def_mean"]
_NON_1H_RE = re.compile(r"\b(2nd half|second half|2h|quarter|1q|2q|3q|4q|team total)\b", re.IGNORECASE)


# ==============================================================================
# 1. FAST ESPN SCOREBOARD LINESCORES SYNC (CACHED ONCE TO PARQUET)
# ==============================================================================
def _parse_comp_halves(comp_entry: dict[str, Any]) -> tuple[int | None, int | None]:
    ls_list = comp_entry.get("linescores") or []
    if len(ls_list) < 2:
        return None, None
    h1_val: float | None = None
    h2_val: float | None = None
    for idx, ls in enumerate(ls_list):
        if not isinstance(ls, dict):
            continue
        per = safe_int(ls.get("period"), 0)
        v = safe_float(ls.get("value"))
        if v is None:
            v = safe_float(ls.get("displayValue"))
        if v is None or not np.isfinite(v):
            continue
        if per == 1 or (per == 0 and idx == 0):
            h1_val = v
        elif per == 2 or (per == 0 and idx == 1):
            h2_val = v
    if h1_val is None or h2_val is None:
        return None, None
    h1_i, h2_i = int(round(h1_val)), int(round(h2_val))
    if h1_i < 5 or h2_i < 5:
        return None, None
    return h1_i, h2_i


def sync_historical_1h_scores(hist_df: pd.DataFrame) -> pd.DataFrame:
    """Fetch H1/H2 period points from ESPN scoreboard (~350 calls total, cached locally)."""
    config.ensure_directories()
    valid_gids = set(hist_df["game_id"].astype(str).tolist())

    if H1_SCORES_CACHE_FILE.exists():
        cached = pd.read_parquet(H1_SCORES_CACHE_FILE)
        cached["game_id"] = cached["game_id"].astype(str)
    else:
        cached = pd.DataFrame(
            columns=["game_id", "game_date", "home_h1_pts", "away_h1_pts", "home_h2_pts", "away_h2_pts"]
        )

    cached_ids = set(cached["game_id"].tolist())
    missing_dates = sorted(
        set(
            hist_df.loc[
                ~hist_df["game_id"].astype(str).isin(cached_ids), "game_date"
            ]
            .astype(str)
            .str.slice(0, 10)
        )
    )
    today_iso = get_eastern_today().isoformat()
    missing_dates = [d for d in missing_dates if d <= today_iso]

    if not missing_dates:
        logger.info("1H linescore cache already complete (%d games).", len(cached))
        return cached

    logger.info("Fetching ESPN scoreboard linescores across %d dates...", len(missing_dates))
    session = build_espn_session()

    def _pull_day(d_iso: str) -> list[dict[str, Any]]:
        payload = fetch_json(
            session,
            config.ESPN_SCOREBOARD_URL,
            params={
                "dates": d_iso.replace("-", ""),
                "groups": config.ESPN_DI_GROUP,
                "limit": config.ESPN_SCOREBOARD_LIMIT,
            },
        )
        if not payload:
            return []
        rows: list[dict[str, Any]] = []
        for ev in payload.get("events") or []:
            gid = str(ev.get("id") or "").strip()
            if gid not in valid_gids:
                continue
            comps = ev.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            if not ((comp.get("status") or {}).get("type") or {}).get("completed", False):
                continue
            competitors = comp.get("competitors") or []
            h_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
            a_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not h_c or not a_c:
                continue
            h1, h2 = _parse_comp_halves(h_c)
            a1, a2 = _parse_comp_halves(a_c)
            if h1 is None or h2 is None or a1 is None or a2 is None:
                continue
            h_fin = safe_int(h_c.get("score"), 0)
            a_fin = safe_int(a_c.get("score"), 0)
            n_ls = max(len(h_c.get("linescores") or []), len(a_c.get("linescores") or []))
            if n_ls == 2 and (h1 + h2 != h_fin or a1 + a2 != a_fin):
                continue
            rows.append(
                {
                    "game_id": gid,
                    "game_date": d_iso,
                    "home_h1_pts": h1,
                    "away_h1_pts": a1,
                    "home_h2_pts": h2,
                    "away_h2_pts": a2,
                }
            )
        return rows

    new_rows: list[dict[str, Any]] = []
    try:
        with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
            futures = [pool.submit(_pull_day, d) for d in missing_dates]
            for fut in as_completed(futures):
                try:
                    new_rows.extend(fut.result())
                except Exception:
                    pass
    finally:
        session.close()

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        cached = pd.concat([cached, new_df], ignore_index=True) if not cached.empty else new_df
        cached = cached.drop_duplicates(subset=["game_id"], keep="last").reset_index(drop=True)
        cached.to_parquet(H1_SCORES_CACHE_FILE, index=False)
        logger.info("Saved +%d games with 1H/2H linescores (total=%d).", len(new_df), len(cached))

    return cached


# ==============================================================================
# 2. ZERO-LEAKAGE 1H FEATURE ENGINEERING (.shift(1) TEAM SHARES & TILT)
# ==============================================================================
def build_1h_matchup_frame(hist_df: pd.DataFrame, h1_df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly pre-game H1 scoring share & fast-starter margin-tilt features."""
    matchups = build_historical_matchup_frame(hist_df)
    h1_sub = h1_df[["game_id", "home_h1_pts", "away_h1_pts", "home_h2_pts", "away_h2_pts"]].copy()
    h1_sub["game_id"] = h1_sub["game_id"].astype(str)

    df = matchups.merge(h1_sub, on="game_id", how="inner")
    df = df.sort_values(["game_date", "tipoff_utc", "game_id"]).reset_index(drop=True)

    df["target_h1_home_margin"] = df["home_h1_pts"].astype(float) - df["away_h1_pts"].astype(float)
    df["target_h1_total_pts"] = df["home_h1_pts"].astype(float) + df["away_h1_pts"].astype(float)
    df["reg_total_pair"] = (
        df["home_h1_pts"].astype(float)
        + df["away_h1_pts"].astype(float)
        + df["home_h2_pts"].astype(float)
        + df["away_h2_pts"].astype(float)
    )
    df["reg_margin_pair"] = (
        (df["home_h1_pts"].astype(float) + df["home_h2_pts"].astype(float))
        - (df["away_h1_pts"].astype(float) + df["away_h2_pts"].astype(float))
    )

    daily = (
        df.groupby("game_date", as_index=False)
        .agg(sum_h1=("target_h1_total_pts", "sum"), sum_reg=("reg_total_pair", "sum"))
        .sort_values("game_date")
    )
    cum_h1_pre = daily["sum_h1"].shift(1).fillna(0.0).cumsum()
    cum_reg_pre = daily["sum_reg"].shift(1).fillna(0.0).cumsum()
    daily["lg_h1_share_pre"] = (10000.0 * 0.473 + cum_h1_pre) / (10000.0 + cum_reg_pre)
    lg_share_map = dict(zip(daily["game_date"], daily["lg_h1_share_pre"]))
    df["lg_h1_share_pre"] = df["game_date"].map(lg_share_map).astype(float)

    h_side = pd.DataFrame(
        {
            "game_id": df["game_id"],
            "season": df["season"],
            "game_date": df["game_date"],
            "tipoff_utc": df["tipoff_utc"],
            "team_id": df["home_team_id"],
            "is_home": 1,
            "h1_for": df["home_h1_pts"].astype(float),
            "h1_agn": df["away_h1_pts"].astype(float),
            "reg_for": df["home_h1_pts"].astype(float) + df["home_h2_pts"].astype(float),
            "reg_agn": df["away_h1_pts"].astype(float) + df["away_h2_pts"].astype(float),
            "lg_h1_share": df["lg_h1_share_pre"],
        }
    )
    a_side = pd.DataFrame(
        {
            "game_id": df["game_id"],
            "season": df["season"],
            "game_date": df["game_date"],
            "tipoff_utc": df["tipoff_utc"],
            "team_id": df["away_team_id"],
            "is_home": 0,
            "h1_for": df["away_h1_pts"].astype(float),
            "h1_agn": df["home_h1_pts"].astype(float),
            "reg_for": df["away_h1_pts"].astype(float) + df["away_h2_pts"].astype(float),
            "reg_agn": df["home_h1_pts"].astype(float) + df["home_h2_pts"].astype(float),
            "lg_h1_share": df["lg_h1_share_pre"],
        }
    )
    panel = pd.concat([h_side, a_side], ignore_index=True).sort_values(
        ["season", "team_id", "game_date", "tipoff_utc", "game_id"]
    )
    panel["h1_margin"] = panel["h1_for"] - panel["h1_agn"]
    panel["reg_margin"] = panel["reg_for"] - panel["reg_agn"]
    panel["h1_tilt_obs"] = panel["h1_margin"] - 0.54 * panel["reg_margin"]

    grp = panel.groupby(["season", "team_id"], sort=False)
    n_prev = grp.cumcount().astype(float)
    cum_tilt = grp["h1_tilt_obs"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
    cum_h1_for = grp["h1_for"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
    cum_reg_for = grp["reg_for"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
    cum_h1_agn = grp["h1_agn"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
    cum_reg_agn = grp["reg_agn"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())

    panel["h1_margin_tilt_pre"] = cum_tilt / (12.0 + n_prev)
    prior_pts = 850.0
    panel["h1_share_off_pre"] = (prior_pts * panel["lg_h1_share"] + cum_h1_for) / (prior_pts + cum_reg_for)
    panel["h1_share_def_pre"] = (prior_pts * panel["lg_h1_share"] + cum_h1_agn) / (prior_pts + cum_reg_agn)

    hp = panel[panel["is_home"] == 1][
        ["game_id", "h1_margin_tilt_pre", "h1_share_off_pre", "h1_share_def_pre"]
    ].rename(
        columns={"h1_margin_tilt_pre": "h_tilt", "h1_share_off_pre": "h_sh_o", "h1_share_def_pre": "h_sh_d"}
    )
    ap = panel[panel["is_home"] == 0][
        ["game_id", "h1_margin_tilt_pre", "h1_share_off_pre", "h1_share_def_pre"]
    ].rename(
        columns={"h1_margin_tilt_pre": "a_tilt", "h1_share_off_pre": "a_sh_o", "h1_share_def_pre": "a_sh_d"}
    )
    df = df.merge(hp, on="game_id", how="inner").merge(ap, on="game_id", how="inner")

    df["h1_margin_tilt_diff"] = df["h_tilt"] - df["a_tilt"]
    df["h1_share_off_mean"] = 0.5 * (df["h_sh_o"] + df["a_sh_o"]) - df["lg_h1_share_pre"]
    df["h1_share_def_mean"] = 0.5 * (df["h_sh_d"] + df["a_sh_d"]) - df["lg_h1_share_pre"]
    df["lg_h1_tot_base"] = df["lg_tot_base"] * df["lg_h1_share_pre"]
    df["target_h1_tot_rel"] = df["target_h1_total_pts"] - df["lg_h1_tot_base"]

    return df


# ==============================================================================
# 3. WALK-FORWARD 1H MODELS (UNCLIPPED SLOPE + NAIVE VS DEDICATED COMPARISON)
# ==============================================================================
def run_1h_walk_forward(df_1h: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    h1_m_cols = [*MARGIN_FEATURE_COLS, *_H1_MARGIN_EXTRA_COLS]
    h1_t_cols = [*TOTAL_FEATURE_COLS, *_H1_TOTAL_EXTRA_COLS]

    train_df = df_1h[
        (df_1h["home_n_prev"] >= config.MIN_TRAINING_GAMES_PLAYED)
        & (df_1h["away_n_prev"] >= config.MIN_TRAINING_GAMES_PLAYED)
    ].copy()
    req = list(
        set(h1_m_cols)
        | set(h1_t_cols)
        | {
            "lg_tot_base",
            "lg_h1_tot_base",
            "target_home_margin",
            "target_reg_total_rel",
            "target_h1_home_margin",
            "target_h1_tot_rel",
            "target_h1_total_pts",
        }
    )
    train_df = train_df.dropna(subset=req).sort_values(["game_date", "tipoff_utc", "game_id"]).reset_index(drop=True)

    folds = _build_regime_pure_folds(train_df)
    prior_m_res: list[np.ndarray] = []
    prior_t_res: list[np.ndarray] = []
    oos_parts: list[pd.DataFrame] = []

    for f_idx, regime_lbl, f_start, f_end in folds:
        f_tr = train_df[train_df["game_date"] < f_start]
        f_val = train_df[(train_df["game_date"] >= f_start) & (train_df["game_date"] <= f_end)].copy()
        if len(f_tr) < 150 or len(f_val) == 0:
            continue

        sw = _compute_recency_weights(f_tr["game_date"])

        sc_fg_m = StandardScaler(with_mean=False).fit(f_tr[MARGIN_FEATURE_COLS].to_numpy(float), sample_weight=sw)
        rg_fg_m = RidgeCV(alphas=_RIDGE_ALPHAS, fit_intercept=False).fit(
            sc_fg_m.transform(f_tr[MARGIN_FEATURE_COLS].to_numpy(float)),
            f_tr["target_home_margin"].to_numpy(float),
            sample_weight=sw,
        )
        fg_pm = rg_fg_m.predict(sc_fg_m.transform(f_val[MARGIN_FEATURE_COLS].to_numpy(float)))

        sc_fg_t = StandardScaler(with_mean=True).fit(f_tr[TOTAL_FEATURE_COLS].to_numpy(float), sample_weight=sw)
        rg_fg_t = RidgeCV(alphas=_RIDGE_ALPHAS, fit_intercept=True).fit(
            sc_fg_t.transform(f_tr[TOTAL_FEATURE_COLS].to_numpy(float)),
            f_tr["target_reg_total_rel"].to_numpy(float),
            sample_weight=sw,
        )
        fg_pt_reg = f_val["lg_tot_base"].to_numpy(float) + rg_fg_t.predict(
            sc_fg_t.transform(f_val[TOTAL_FEATURE_COLS].to_numpy(float))
        )

        sc_h1_m = StandardScaler(with_mean=False).fit(f_tr[h1_m_cols].to_numpy(float), sample_weight=sw)
        rg_h1_m = RidgeCV(alphas=_RIDGE_ALPHAS, fit_intercept=False).fit(
            sc_h1_m.transform(f_tr[h1_m_cols].to_numpy(float)),
            f_tr["target_h1_home_margin"].to_numpy(float),
            sample_weight=sw,
        )
        h1_pm = rg_h1_m.predict(sc_h1_m.transform(f_val[h1_m_cols].to_numpy(float)))

        sc_h1_t = StandardScaler(with_mean=True).fit(f_tr[h1_t_cols].to_numpy(float), sample_weight=sw)
        rg_h1_t = RidgeCV(alphas=_RIDGE_ALPHAS, fit_intercept=True).fit(
            sc_h1_t.transform(f_tr[h1_t_cols].to_numpy(float)),
            f_tr["target_h1_tot_rel"].to_numpy(float),
            sample_weight=sw,
        )
        h1_pt = f_val["lg_h1_tot_base"].to_numpy(float) + rg_h1_t.predict(
            sc_h1_t.transform(f_val[h1_t_cols].to_numpy(float))
        )

        tr_m = f_tr["target_home_margin"].to_numpy(float)
        tr_h1m = f_tr["target_h1_home_margin"].to_numpy(float)
        fg_to_h1_slope = float(np.clip(np.dot(tr_m, tr_h1m) / max(1.0, np.dot(tr_m, tr_m)), 0.40, 0.70))

        sp_sig = float(np.std(np.concatenate(prior_m_res), ddof=1)) if prior_m_res else 9.4
        tot_sig = float(np.std(np.concatenate(prior_t_res), ddof=1)) if prior_t_res else 10.2
        prior_m_res.append(f_val["target_h1_home_margin"].to_numpy(float) - fg_to_h1_slope * fg_pm)
        prior_t_res.append(f_val["target_h1_total_pts"].to_numpy(float) - f_val["lg_h1_share_pre"].to_numpy(float) * fg_pt_reg)

        f_val["fold"] = f_idx
        f_val["regime"] = regime_lbl
        f_val["fg_proj_margin"] = fg_pm
        f_val["fg_proj_reg_tot"] = fg_pt_reg
        f_val["naive_h1_margin"] = fg_to_h1_slope * fg_pm
        f_val["naive_h1_total"] = f_val["lg_h1_share_pre"].to_numpy(float) * fg_pt_reg
        f_val["h1_proj_margin"] = h1_pm
        f_val["h1_proj_total"] = h1_pt
        f_val["fg_to_h1_slope"] = fg_to_h1_slope
        f_val["h1_sp_sigma"] = sp_sig
        f_val["h1_tot_sigma"] = tot_sig
        oos_parts.append(f_val)

    oos_1h = pd.concat(oos_parts, ignore_index=True)
    y_h1m = oos_1h["target_h1_home_margin"].to_numpy(float)
    y_fgm = oos_1h["target_home_margin"].to_numpy(float)
    y_h1t = oos_1h["target_h1_total_pts"].to_numpy(float)
    p_h1m = oos_1h["h1_proj_margin"].to_numpy(float)
    p_h1t = oos_1h["h1_proj_total"].to_numpy(float)

    # Unclipped empirical slopes split by game closeness (FG projected margin)
    abs_fg_p = np.abs(oos_1h["fg_proj_margin"].to_numpy(float))
    close_mk = abs_fg_p <= 14.0
    buy_mk = abs_fg_p > 14.0

    def _slope(mk: np.ndarray) -> float:
        xm, ym = y_fgm[mk], y_h1m[mk]
        return round(float(np.dot(xm, ym) / max(1.0, np.dot(xm, xm))), 3)

    summary = {
        "n_oos": int(len(oos_1h)),
        "mean_h1_tot": round(float(np.mean(y_h1t)), 2),
        "mean_h1_share": round(
            float(np.mean(y_h1t / np.maximum(1.0, oos_1h["reg_total_pair"].to_numpy(float)))) * 100.0, 2
        ),
        "mean_margin_slope": round(float(oos_1h["fg_to_h1_slope"].mean()), 3),
        "emp_slope_close": _slope(close_mk),
        "emp_slope_buy": _slope(buy_mk),
        "tie_rate_pct": round(float(np.mean(y_h1m == 0.0)) * 100.0, 2),
        "naive_sp_mae": round(float(mean_absolute_error(y_h1m, oos_1h["naive_h1_margin"])), 3),
        "model_sp_mae": round(float(mean_absolute_error(y_h1m, p_h1m)), 3),
        "naive_tot_mae": round(float(mean_absolute_error(y_h1t, oos_1h["naive_h1_total"])), 3),
        "model_tot_mae": round(float(mean_absolute_error(y_h1t, p_h1t)), 3),
        "sp_emp_std": round(float(np.std(y_h1m - oos_1h["naive_h1_margin"].to_numpy(float), ddof=1)), 2),
        "tot_emp_std": round(float(np.std(y_h1t - oos_1h["naive_h1_total"].to_numpy(float), ddof=1)), 2),
        "act_over_pct": round(float(np.mean(y_h1t > oos_1h["naive_h1_total"].to_numpy(float))) * 100.0, 1),
    }
    return oos_1h, summary


# ==============================================================================
# 4. DERIVED 1H BENCHMARK (REGIME STABILITY CHECK + 0.50 VS SLOPE)
# ==============================================================================
def _summarize(recs: list[dict[str, Any]]) -> dict[str, Any]:
    if not recs:
        return {"n": 0, "record": "0W–0L (0P)", "win_pct": "—", "units": "+0.00u", "roi": "—"}
    w = sum(1 for r in recs if r["result"] == "WIN")
    l = sum(1 for r in recs if r["result"] == "LOSS")
    p = sum(1 for r in recs if r["result"] == "PUSH")
    dec = w + l
    u = sum(float(r["units"]) for r in recs)
    rk = sum(float(r.get("risk", 1.0)) for r in recs if r["result"] in ("WIN", "LOSS"))
    return {
        "n": len(recs),
        "record": f"{w}W–{l}L ({p}P)",
        "win_pct": f"{(w / dec) * 100.0:.1f}%" if dec > 0 else "—",
        "units": f"{u:+.2f}u",
        "roi": f"{(u / rk) * 100.0:+.1f}%" if rk > 0 else "—",
    }


def replay_derived_1h_books(oos_1h: pd.DataFrame) -> dict[str, Any]:
    if not HIST_ODDS_CACHE_FILE.exists():
        return {}
    odds_df = pd.read_parquet(HIST_ODDS_CACHE_FILE)
    odds_df["game_id"] = odds_df["game_id"].astype(str)
    valid = odds_df[odds_df["odds_found"] == True]  # noqa: E712
    merged = oos_1h.merge(valid, on="game_id", how="inner")
    if merged.empty:
        return {}

    p110 = american_to_profit_per_unit(-110)
    ot_pts = float(getattr(config, "OT_AVG_ADDED_PTS", 16.5))

    sp_buckets: dict[str, list[dict[str, Any]]] = {"2.0–2.8": [], "2.8–3.5": [], "3.5–4.5": [], ">4.5": []}
    sp_buy_slope: list[dict[str, Any]] = []
    sp_buy_half: list[dict[str, Any]] = []
    sp_28_35_reg: dict[str, list[dict[str, Any]]] = {}
    tot_buckets: dict[str, list[dict[str, Any]]] = {"2.5–3.5": [], "3.5–4.5": [], "4.5–6.0": [], ">6.0": []}
    tot_35_45_reg: dict[str, list[dict[str, Any]]] = {}

    for r in merged.to_dict(orient="records"):
        b_sp = safe_float(r.get("book_spread"))
        b_tot = safe_float(r.get("book_total"))
        slope = float(r["fg_to_h1_slope"])
        h1_share = float(r["lg_h1_share_pre"])
        regime = str(r.get("regime") or "Active")

        # Use clean Naive scaled predictions (beat/tied RidgeCV on MAE!)
        h1_pm = float(r["naive_h1_margin"])
        h1_pt = float(r["naive_h1_total"])

        if b_sp is not None and np.isfinite(b_sp):
            act_h1m = float(r["target_h1_home_margin"])
            book_1h_sp = round((slope * b_sp) * 2.0) / 2.0
            h_cov = h1_pm + book_1h_sp
            edge = round(abs(h_cov), 2)
            cand_side = "HOME" if h_cov > 0 else "AWAY"
            cm = (act_h1m + book_1h_sp) if cand_side == "HOME" else (-act_h1m - book_1h_sp)
            res = "WIN" if cm > 0 else ("LOSS" if cm < 0 else "PUSH")
            rec = {"result": res, "units": p110 if res == "WIN" else (-1.0 if res == "LOSS" else 0.0), "risk": 1.0}

            if abs(b_sp) > config.MAX_ACTIVE_BOOK_SPREAD:
                if 2.8 <= edge <= 3.5:
                    sp_buy_slope.append(rec)
                # Also test lazy 0.50 * FG spread on buy games (blind favorite bet!)
                book_half = round((0.50 * b_sp) * 2.0) / 2.0
                fav_side = "HOME" if b_sp < 0 else "AWAY"
                cm_fav = (act_h1m + book_half) if fav_side == "HOME" else (-act_h1m - book_half)
                rf = "WIN" if cm_fav > 0 else ("LOSS" if cm_fav < 0 else "PUSH")
                sp_buy_half.append({"result": rf, "units": p110 if rf == "WIN" else (-1.0 if rf == "LOSS" else 0.0), "risk": 1.0})
            else:
                if 2.0 <= edge < 2.8:
                    sp_buckets["2.0–2.8"].append(rec)
                elif 2.8 <= edge < 3.5:
                    sp_buckets["2.8–3.5"].append(rec)
                    sp_28_35_reg.setdefault(regime, []).append(rec)
                elif 3.5 <= edge <= 4.5:
                    sp_buckets["3.5–4.5"].append(rec)
                elif edge > 4.5:
                    sp_buckets[">4.5"].append(rec)

        if b_tot is not None and np.isfinite(b_tot):
            p_ot = float(compute_ot_prob(float(r["fg_proj_margin"])))
            book_1h_tot = round((h1_share * (b_tot - p_ot * ot_pts)) * 2.0) / 2.0
            act_h1t = float(r["target_h1_total_pts"])
            diff = h1_pt - book_1h_tot
            abs_d = round(abs(diff), 2)
            is_ov = diff > 0
            td = (act_h1t - book_1h_tot) if is_ov else (book_1h_tot - act_h1t)
            res = "WIN" if td > 0 else ("LOSS" if td < 0 else "PUSH")
            rec = {"result": res, "units": p110 if res == "WIN" else (-1.0 if res == "LOSS" else 0.0), "risk": 1.0}
            if 2.5 <= abs_d < 3.5:
                tot_buckets["2.5–3.5"].append(rec)
            elif 3.5 <= abs_d < 4.5:
                tot_buckets["3.5–4.5"].append(rec)
                tot_35_45_reg.setdefault(regime, []).append(rec)
            elif 4.5 <= abs_d <= 6.0:
                tot_buckets["4.5–6.0"].append(rec)
            elif abs_d > 6.0:
                tot_buckets[">6.0"].append(rec)

    return {
        "n_matched": int(len(merged)),
        "sp_buckets": {k: _summarize(v) for k, v in sp_buckets.items()},
        "sp_28_35_reg": {k: _summarize(v) for k, v in sp_28_35_reg.items()},
        "sp_buy_slope": _summarize(sp_buy_slope),
        "sp_buy_half": _summarize(sp_buy_half),
        "tot_buckets": {k: _summarize(v) for k, v in tot_buckets.items()},
        "tot_35_45_reg": {k: _summarize(v) for k, v in tot_35_45_reg.items()},
    }


# ==============================================================================
# 5. REAL SETTLED KALSHI KXNCAAMB1HSPREAD & KXNCAAMB1HTOTAL REPLAY
# ==============================================================================
def _fetch_kalshi_1h_settled(
    di_teams: dict[str, dict[str, str]] | None,
    max_pages: int = 3,
) -> list[dict[str, Any]]:
    matcher = build_di_team_matcher(di_teams)
    if not matcher:
        return []

    session = build_espn_session()
    contracts: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    series_map = {
        "KXNCAAMB1HSPREAD": "1h_spread",
        "KXNCAAMB1HTOTAL": "1h_total",
    }

    def _parse(m: dict[str, Any], s_tk: str, mtype: str, archived: bool) -> None:
        ticker = str(m.get("ticker") or "").strip()
        event_ticker = str(m.get("event_ticker") or "").strip()
        title = str(m.get("title") or "").strip()
        yes_sub = str(m.get("yes_sub_title") or m.get("subtitle") or "").strip()
        if not ticker or not title or _NON_1H_RE.search(f"{title} {yes_sub}"):
            return
        t1, t2 = match_two_teams_in_title(title, matcher)
        if not t1 or not t2:
            return
        ev_date = _parse_kalshi_event_date(
            event_ticker,
            str(m.get("expected_expiration_time") or m.get("close_time") or ""),
        )
        y_bid = _pick_price(m, "yes_bid_dollars", "yes_bid")
        y_ask = _pick_price(m, "yes_ask_dollars", "yes_ask")
        n_bid = _pick_price(m, "no_bid_dollars", "no_bid")
        n_ask = _pick_price(m, "no_ask_dollars", "no_ask")
        if y_ask is None and n_bid is not None:
            y_ask = round(1.0 - n_bid, 4)
        if y_bid is None and n_ask is not None:
            y_bid = round(1.0 - n_ask, 4)
        if n_bid is None and y_ask is not None:
            n_bid = round(1.0 - y_ask, 4)
        if n_ask is None and y_bid is not None:
            n_ask = round(1.0 - y_bid, 4)
        last_px = _pick_price(m, "last_price_dollars", "previous_price_dollars", "last_price")
        y_mid = (
            round(0.5 * (y_bid + y_ask), 4)
            if (y_bid is not None and y_ask is not None and y_ask > 0)
            else last_px
        )
        n_mid = (
            round(0.5 * (n_bid + n_ask), 4)
            if (n_bid is not None and n_ask is not None and n_ask > 0)
            else (round(1.0 - last_px, 4) if last_px is not None else None)
        )
        res_raw = str(m.get("result") or "").lower().strip()
        s_yes = True if res_raw == "yes" else (False if res_raw == "no" else None)
        strike = safe_float(m.get("floor_strike"))

        if mtype == "1h_spread":
            tid = match_team_id_in_text(yes_sub, matcher)
            if tid not in (t1, t2):
                return
            oid = t2 if tid == t1 else t1
            if strike is None or not np.isfinite(strike):
                nm = re.search(r"over\s+([0-9]+(?:\.[0-9]+)?)", yes_sub, re.IGNORECASE)
                strike = safe_float(nm.group(1)) if nm else None
            if strike is None or not np.isfinite(strike):
                return
            abs_st = abs(float(strike))
            sides = (
                ("YES", tid, -abs_st, "YES", y_bid, y_ask, y_mid, s_yes),
                ("NO", oid, abs_st, "NO", n_bid, n_ask, n_mid, (not s_yes) if s_yes is not None else None),
            )
        else:
            if strike is None or not np.isfinite(strike):
                nm = re.search(r"([0-9]+(?:\.[0-9]+)?)", yes_sub)
                strike = safe_float(nm.group(1)) if nm else None
            if strike is None or not np.isfinite(strike):
                return
            ys = "UNDER" if "under" in yes_sub.lower() else "OVER"
            ns = "OVER" if ys == "UNDER" else "UNDER"
            sides = (
                ("YES", None, float(strike), ys, y_bid, y_ask, y_mid, s_yes),
                ("NO", None, float(strike), ns, n_bid, n_ask, n_mid, (not s_yes) if s_yes is not None else None),
            )

        for c_side, targ_tid, line_v, s_lbl, b_p, a_p, m_p, s_val in sides:
            if (ticker, c_side) in seen:
                continue
            seen.add((ticker, c_side))
            contracts.append(
                {
                    "venue": "Kalshi",
                    "series_ticker": s_tk,
                    "market_type": mtype,
                    "ticker": ticker,
                    "contract_side": c_side,
                    "event_date": ev_date,
                    "team1_id": t1,
                    "team2_id": t2,
                    "target_team_id": targ_tid,
                    "side_label": s_lbl,
                    "line": line_v,
                    "yes_bid": b_p,
                    "yes_ask": a_p,
                    "yes_mid": m_p,
                    "settled_yes": s_val,
                    "is_historical_archive": archived,
                }
            )

    try:
        for s_tk, mtype in series_map.items():
            cur = ""
            for _ in range(max_pages):
                time.sleep(0.15)
                payload = _kalshi_get(
                    session,
                    "/markets",
                    params={
                        "series_ticker": s_tk,
                        "status": "settled",
                        "mve_filter": "exclude",
                        "limit": 1000,
                        **({"cursor": cur} if cur else {}),
                    },
                )
                if not payload:
                    break
                mkts = payload.get("markets") or []
                for m in mkts:
                    _parse(m, s_tk, mtype, archived=False)
                cur = str(payload.get("cursor") or "")
                if not cur or len(mkts) < 1000:
                    break
            h_cur = ""
            for _ in range(max_pages):
                time.sleep(0.15)
                h_pay = _kalshi_get(
                    session,
                    "/historical/markets",
                    params={"series_ticker": s_tk, "limit": 200, **({"cursor": h_cur} if h_cur else {})},
                )
                if not h_pay:
                    break
                h_mkts = h_pay.get("markets") or []
                for m in h_mkts:
                    _parse(m, s_tk, mtype, archived=True)
                h_cur = str(h_pay.get("cursor") or "")
                if not h_cur or len(h_mkts) < 200:
                    break
    finally:
        session.close()

    logger.info("Fetched %d settled Kalshi 1H contract sides.", len(contracts))
    return contracts


def _enrich_1h_pretip_polite(
    contracts: list[dict[str, Any]],
    oos_lookup: dict[tuple[str, str, str], dict[str, Any]],
    max_per_series: int = 150,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter to OOS games FIRST, sample both 1H series evenly, pull 12h pre-tip candles politely."""
    by_ticker: dict[str, list[dict[str, Any]]] = {}
    targets_sp: list[tuple[str, str, bool, int]] = []
    targets_tot: list[tuple[str, str, bool, int]] = []
    seen_tk: set[str] = set()
    in_oos_sides = 0

    for c in contracts:
        t1, t2 = str(c["team1_id"]), str(c["team2_id"])
        game = oos_lookup.get((str(c["event_date"])[:10], min(t1, t2), max(t1, t2)))
        if game is None or c.get("settled_yes") is None:
            continue
        in_oos_sides += 1
        tk = str(c["ticker"])
        by_ticker.setdefault(tk, []).append(c)
        if tk in seen_tk:
            continue
        tip_iso = str(game.get("tipoff_utc") or "")
        if not tip_iso:
            continue
        try:
            dt = datetime.fromisoformat(tip_iso.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            tip_ts = int(dt.timestamp())
        except Exception:
            continue
        seen_tk.add(tk)
        tup = (tk, str(c["series_ticker"]), bool(c.get("is_historical_archive", False)), tip_ts)
        if c["market_type"] == "1h_spread":
            targets_sp.append(tup)
        else:
            targets_tot.append(tup)

    # Even stride sample across both series so we test diverse dates & both market types
    def _sample(lst: list[tuple[str, str, bool, int]], cap: int) -> list[tuple[str, str, bool, int]]:
        if len(lst) <= cap:
            return lst
        step = max(1, len(lst) // cap)
        return lst[::step][:cap]

    targets = _sample(targets_sp, max_per_series) + _sample(targets_tot, max_per_series)
    candles_ok = 0
    if not targets:
        return contracts, {"in_oos_sides": in_oos_sides, "tickers_queried": 0, "candles_ok": 0}

    session = build_espn_session()

    def _pull_candle(item: tuple[str, str, bool, int]) -> tuple[str, float | None, float | None, float | None]:
        tk, s_tk, is_arch, tip_ts = item
        time.sleep(0.12)
        params = {"start_ts": tip_ts - 43200, "end_ts": tip_ts, "period_interval": 60}
        paths = (
            [f"/historical/markets/{tk}/candlesticks", f"/series/{s_tk}/markets/{tk}/candlesticks"]
            if is_arch
            else [f"/series/{s_tk}/markets/{tk}/candlesticks", f"/historical/markets/{tk}/candlesticks"]
        )
        for p in paths:
            payload = _kalshi_get(session, p, params=params)
            if payload and payload.get("candlesticks"):
                valid = [cd for cd in payload["candlesticks"] if int(cd.get("end_period_ts") or 0) <= tip_ts]
                if valid:
                    last_c = valid[-1]
                    bid = _pick_price(last_c.get("yes_bid") or {}, "close_dollars", "close")
                    ask = _pick_price(last_c.get("yes_ask") or {}, "close_dollars", "close")
                    px = _pick_price(last_c.get("price") or {}, "close_dollars", "close")
                    if bid is not None or ask is not None or px is not None:
                        return tk, bid, ask, px
        return tk, None, None, None

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(_pull_candle, t) for t in targets]
            for fut in as_completed(futures):
                try:
                    tk, y_bid, y_ask, y_px = fut.result()
                except Exception:
                    continue
                if y_bid is None and y_ask is None and y_px is None:
                    continue
                candles_ok += 1
                for c in by_ticker.get(tk, []):
                    is_no = str(c.get("contract_side", "YES")) == "NO"
                    if not is_no:
                        bid, ask, px = y_bid, y_ask, y_px
                    else:
                        bid = round(1.0 - y_ask, 4) if y_ask is not None else None
                        ask = round(1.0 - y_bid, 4) if y_bid is not None else None
                        px = round(1.0 - y_px, 4) if y_px is not None else None
                    c["yes_bid"] = bid if bid is not None else c["yes_bid"]
                    c["yes_ask"] = ask if ask is not None else c["yes_ask"]
                    c["yes_mid"] = (
                        round(0.5 * (bid + ask), 4)
                        if (bid is not None and ask is not None and ask > 0)
                        else (px if px is not None else c["yes_mid"])
                    )
                    c["pretip_verified"] = True
    finally:
        session.close()

    stats = {"in_oos_sides": in_oos_sides, "tickers_queried": len(targets), "candles_ok": candles_ok}
    logger.info("Kalshi 1H pre-tip funnel: %s", stats)
    return contracts, stats


def replay_kalshi_1h(oos_1h: pd.DataFrame) -> dict[str, Any]:
    di_teams = None
    if config.DI_TEAMS_FILE.exists():
        with open(config.DI_TEAMS_FILE, "r", encoding="utf-8") as fh:
            di_teams = json.load(fh)
    contracts = _fetch_kalshi_1h_settled(di_teams, max_pages=3)
    if not contracts:
        return {
            "fetched": 0,
            "in_oos_sides": 0,
            "tickers_queried": 0,
            "candles_ok": 0,
            "matched": 0,
            "kalshi_implied_slope": None,
            "sp_maker": _summarize([]),
            "sp_taker": _summarize([]),
            "tot_maker": _summarize([]),
            "tot_taker": _summarize([]),
        }

    oos_lookup = {
        (
            str(r["game_date"])[:10],
            min(str(r["home_team_id"]), str(r["away_team_id"])),
            max(str(r["home_team_id"]), str(r["away_team_id"])),
        ): r
        for r in oos_1h.to_dict(orient="records")
    }
    contracts, funnel = _enrich_1h_pretip_polite(contracts, oos_lookup, max_per_series=150)

    fg_odds_by_gid: dict[str, dict[str, Any]] = {}
    if HIST_ODDS_CACHE_FILE.exists():
        od = pd.read_parquet(HIST_ODDS_CACHE_FILE)
        od["game_id"] = od["game_id"].astype(str)
        for r in od[od["odds_found"] == True].to_dict(orient="records"):  # noqa: E712
            fg_odds_by_gid[str(r["game_id"])] = r

    matched = 0
    implied_ratios: list[float] = []
    sp_m_cands, sp_t_cands, tot_m_cands, tot_t_cands = [], [], [], []
    for c in contracts:
        if c.get("settled_yes") is None or not bool(c.get("pretip_verified", False)):
            continue
        mid_px = safe_float(c.get("yes_mid"))
        bid_px = safe_float(c.get("yes_bid"))
        ask_px = safe_float(c.get("yes_ask"))
        if mid_px is None or not (0.25 <= mid_px <= 0.75):
            continue
        t1, t2 = str(c["team1_id"]), str(c["team2_id"])
        game = oos_lookup.get((str(c["event_date"])[:10], min(t1, t2), max(t1, t2)))
        if game is None:
            continue
        matched += 1
        gid = str(game["game_id"])
        h_id = str(game["home_team_id"])
        mtype = str(c["market_type"])
        line_v = float(c["line"])
        won_yes = bool(c["settled_yes"])
        res_lbl = "WIN" if won_yes else "LOSS"

        if mtype == "1h_spread":
            is_h = str(c["target_team_id"]) == h_id
            sig = float(game["h1_sp_sigma"])
            p_team_m = float(game["naive_h1_margin"]) if is_h else -float(game["naive_h1_margin"])
            fair_team_m = -line_v + sig * float(norm.ppf(mid_px))

            # Measure actual Kalshi-implied 1H Margin / FG Book Spread ratio!
            fg_r = fg_odds_by_gid.get(gid)
            if fg_r is not None:
                b_sp = safe_float(fg_r.get("book_spread"))
                if b_sp is not None and np.isfinite(b_sp) and abs(b_sp) >= 5.0 and 0.38 <= mid_px <= 0.62:
                    fair_h_1h = fair_team_m if is_h else -fair_team_m
                    ratio = fair_h_1h / (-b_sp)
                    if 0.25 <= ratio <= 0.85:
                        implied_ratios.append(ratio)

            edge = p_team_m - fair_team_m
            if not (2.5 <= edge <= 4.0):
                continue
            q_prob = float(np.clip(norm.cdf((0.48 * edge) / sig), 0.15, 0.85))
            dkey = (gid, c["target_team_id"], "SP")
            m_list, t_list = sp_m_cands, sp_t_cands
        else:
            s_lbl = str(c["side_label"]).upper()
            sig = float(game["h1_tot_sigma"])
            p_ov_mid = mid_px if s_lbl == "OVER" else (1.0 - mid_px)
            fair_tot = line_v - sig * float(norm.ppf(p_ov_mid))
            diff = float(game["naive_h1_total"]) - fair_tot
            signed_edge = diff if s_lbl == "OVER" else -diff
            if not (3.0 <= signed_edge <= 5.5):
                continue
            mu_post = fair_tot + 0.42 * diff
            p_ov = float(1.0 - norm.cdf((line_v - mu_post) / sig))
            q_prob = float(np.clip(p_ov if s_lbl == "OVER" else (1.0 - p_ov), 0.15, 0.85))
            dkey = (gid, s_lbl, "TOT")
            m_list, t_list = tot_m_cands, tot_t_cands

        has_two = (
            bid_px is not None
            and ask_px is not None
            and 0.05 <= bid_px < ask_px <= 0.95
            and (ask_px - bid_px) <= 0.12
        )
        maker_px = (
            (round(min(bid_px + 0.01, ask_px - 0.01), 2) if (ask_px - bid_px) >= 0.02 else round(bid_px, 2))
            if has_two
            else round(mid_px, 2)
        )
        ev_m = evaluate_binary_contract_ev(q_prob, maker_px, exchange_fee_for_venue("kalshi", maker_px, "maker"))
        if ev_m["edge_pct"] >= 3.5:
            m_list.append(
                {
                    "key": dkey,
                    "edge": ev_m["edge_pct"],
                    "result": res_lbl,
                    "units": (1.0 - ev_m["cost"]) if won_yes else -ev_m["cost"],
                    "risk": ev_m["cost"],
                }
            )
        if ask_px is not None and (has_two or 0.05 <= ask_px <= 0.95):
            ev_t = evaluate_binary_contract_ev(q_prob, ask_px, exchange_fee_for_venue("kalshi", ask_px, "taker"))
            if ev_t["edge_pct"] >= 3.0:
                t_list.append(
                    {
                        "key": dkey,
                        "edge": ev_t["edge_pct"],
                        "result": res_lbl,
                        "units": (1.0 - ev_t["cost"]) if won_yes else -ev_t["cost"],
                        "risk": ev_t["cost"],
                    }
                )

    def _dedup(cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
        best: dict[tuple[str, str, str], dict[str, Any]] = {}
        for it in cands:
            if it["key"] not in best or it["edge"] > best[it["key"]]["edge"]:
                best[it["key"]] = it
        return list(best.values())

    return {
        "fetched": len(contracts),
        **funnel,
        "matched": matched,
        "kalshi_implied_slope": round(float(np.median(implied_ratios)), 3) if len(implied_ratios) >= 5 else None,
        "n_implied_ratios": len(implied_ratios),
        "sp_maker": _summarize(_dedup(sp_m_cands)),
        "sp_taker": _summarize(_dedup(sp_t_cands)),
        "tot_maker": _summarize(_dedup(tot_m_cands)),
        "tot_taker": _summarize(_dedup(tot_t_cands)),
    }


def main(skip_kalshi: bool = False) -> None:
    config.ensure_directories()
    if not config.HISTORICAL_GAMES_FILE.exists():
        raise RuntimeError("Missing data/historical_games.parquet.")

    hist_df = pd.read_parquet(config.HISTORICAL_GAMES_FILE)
    hist_df["game_id"] = hist_df["game_id"].astype(str)
    hist_df["home_team_id"] = hist_df["home_team_id"].astype(str)
    hist_df["away_team_id"] = hist_df["away_team_id"].astype(str)

    h1_df = sync_historical_1h_scores(hist_df)
    df_1h = build_1h_matchup_frame(hist_df, h1_df)
    oos_1h, cal = run_1h_walk_forward(df_1h)
    derived = replay_derived_1h_books(oos_1h)
    kalshi_1h = None if skip_kalshi else replay_kalshi_1h(oos_1h)

    lines = [
        "# Men's NCAA D-I **1st Half (1H)** Research & Backtest Report (Diagnostic v2)",
        f"Generated: {get_central_now_str()} | Cached 1H Games: **{len(h1_df):,}** | OOS 1H Games: **{cal['n_oos']:,}**",
        "",
        "## 1. Empirical 1H Structure & Naive Scaling vs. Dedicated 1H RidgeCV",
        f"- **Mean 1H Total:** `{cal['mean_h1_tot']:.2f}` pts (**`{cal['mean_h1_share']:.2f}%`** of FG Regulation Total)",
        f"- **Unclipped `H1 Margin / FG Margin` Slopes:** Overall **`{cal['mean_margin_slope']:.3f}`** | Close (`|FG|≤14`) **`{cal['emp_slope_close']:.3f}`** | Buy-Games (`|FG|>14`) **`{cal['emp_slope_buy']:.3f}`**",
        f"- **1H Tie Rate (3-way trap!):** **`{cal['tie_rate_pct']:.2f}%`**",
        f"- **1H Spread MAE:** Naive (`{cal['mean_margin_slope']:.2f} × FG`) = **`{cal['naive_sp_mae']:.3f}`** vs. 1H RidgeCV = `{cal['model_sp_mae']:.3f}` (emp σ = `{cal['sp_emp_std']:.2f}`)",
        f"- **1H Total MAE:** Naive (`{cal['mean_h1_share']:.1f}% × FG Reg`) = **`{cal['naive_tot_mae']:.3f}`** vs. 1H RidgeCV = `{cal['model_tot_mae']:.3f}` (emp σ = `{cal['tot_emp_std']:.2f}`)",
        f"- **1H Totals Over %:** Actual `{cal['act_over_pct']:.1f}%` vs. Expected `50.0%`",
        "",
    ]

    if derived:
        lines.extend(
            [
                f"## 2. Derived Rule-of-Thumb 1H Lines (`{derived['n_matched']:,}` Games, Naive Scaled, `-110`)",
                "",
                "### 1H Spreads (Competitive `|FG| ≤ 14` + Buy-Game Slope Test)",
                "| Bucket / Regime | Bets | Record | Win % | Net Units | ROI % |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for k, b in derived["sp_buckets"].items():
            lines.append(f"| 1H Spread Edge {k} pts | {b['n']} | {b['record']} | {b['win_pct']} | {b['units']} | **{b['roi']}** |")
        for k, b in derived["sp_28_35_reg"].items():
            lines.append(f"| Edge 2.8–3.5 Regime: {k} | {b['n']} | {b['record']} | {b['win_pct']} | {b['units']} | **{b['roi']}** |")
        bs = derived["sp_buy_slope"]
        bh = derived["sp_buy_half"]
        lines.append(f"| **Buy-Game 1H (`|FG|>14`, Edge 2.8–3.5 vs slope)** | {bs['n']} | {bs['record']} | {bs['win_pct']} | {bs['units']} | **{bs['roi']}** |")
        lines.append(f"| **Blind Buy-Game Fav vs `0.50 × FG` (`|FG|>14`)** | {bh['n']} | {bh['record']} | {bh['win_pct']} | {bh['units']} | **{bh['roi']}** |")

        lines.extend(
            [
                "",
                "### 1H Totals",
                "| Bucket / Regime | Bets | Record | Win % | Net Units | ROI % |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for k, b in derived["tot_buckets"].items():
            lines.append(f"| 1H Total Edge {k} pts | {b['n']} | {b['record']} | {b['win_pct']} | {b['units']} | **{b['roi']}** |")
        for k, b in derived["tot_35_45_reg"].items():
            lines.append(f"| Edge 3.5–4.5 Regime: {k} | {b['n']} | {b['record']} | {b['win_pct']} | {b['units']} | **{b['roi']}** |")

    if kalshi_1h:
        k_slope = f"`{kalshi_1h['kalshi_implied_slope']:.3f}` (n={kalshi_1h['n_implied_ratios']})" if kalshi_1h["kalshi_implied_slope"] is not None else "n/a"
        lines.extend(
            [
                "",
                "## 3. Real Settled Kalshi `KXNCAAMB1HSPREAD` & `KXNCAAMB1HTOTAL` Pre-Tip Replay",
                f"- **Funnel:** Fetched `{kalshi_1h['fetched']}` → In OOS `{kalshi_1h['in_oos_sides']}` → Tickers Queried `{kalshi_1h['tickers_queried']}` → Candles OK `{kalshi_1h['candles_ok']}` → Matched (25–75¢) **`{kalshi_1h['matched']}`**",
                f"- **Kalshi-Implied `1H Spread / FG Spread` Median Ratio:** {k_slope}",
                "",
                "| Market / Mode | Bets | Record | Win % | Net Units | ROI % |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
                f"| 1H Spread — Kalshi Maker (0.0175x) | {kalshi_1h['sp_maker']['n']} | {kalshi_1h['sp_maker']['record']} | {kalshi_1h['sp_maker']['win_pct']} | {kalshi_1h['sp_maker']['units']} | **{kalshi_1h['sp_maker']['roi']}** |",
                f"| 1H Spread — Kalshi Taker (0.07x) | {kalshi_1h['sp_taker']['n']} | {kalshi_1h['sp_taker']['record']} | {kalshi_1h['sp_taker']['win_pct']} | {kalshi_1h['sp_taker']['units']} | **{kalshi_1h['sp_taker']['roi']}** |",
                f"| 1H Total — Kalshi Maker (0.0175x) | {kalshi_1h['tot_maker']['n']} | {kalshi_1h['tot_maker']['record']} | {kalshi_1h['tot_maker']['win_pct']} | {kalshi_1h['tot_maker']['units']} | **{kalshi_1h['tot_maker']['roi']}** |",
                f"| 1H Total — Kalshi Taker (0.07x) | {kalshi_1h['tot_taker']['n']} | {kalshi_1h['tot_taker']['record']} | {kalshi_1h['tot_taker']['win_pct']} | {kalshi_1h['tot_taker']['units']} | **{kalshi_1h['tot_taker']['roi']}** |",
            ]
        )

    report_txt = "\n".join(lines).strip() + "\n"
    H1_REPORT_FILE.write_text(report_txt, encoding="utf-8")
    logger.info("Saved 1H research report to %s.", H1_REPORT_FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run standalone Men's CBB 1H research backtest")
    parser.add_argument("--skip-kalshi", action="store_true", help="Skip settled Kalshi 1H API fetch")
    args = parser.parse_args()
    main(skip_kalshi=args.skip_kalshi)
