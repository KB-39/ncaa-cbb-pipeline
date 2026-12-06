"""Zero-lookahead NCAA D-I feature engineering with unified point-in-time SOS."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

import config

DEFAULT_EFG_PCT = 0.505
DEFAULT_OREB_PCT = 0.285
DEFAULT_FG3A_RATE = 0.365
DEFAULT_FTA_RATE = 0.310
DEFAULT_TOV_RATE = 0.178

MARGIN_FEATURE_COLS = [
    "kenpom_margin",
    "maturity_x_kenpom",
    "anch_ortg_diff",
    "anch_drtg_diff",
    "efg_diff",
    "opp_efg_diff",
    "tov_diff",
    "oreb_diff",
    "ftr_diff",
    "is_home_court",
    "rest_diff",
    "b2b_diff",
]

TOTAL_FEATURE_COLS = [
    "tot_kenpom_sum",
    "tot_exp_pace",
    "home_tot_ortg",
    "home_tot_drtg",
    "away_tot_ortg",
    "away_tot_drtg",
    "tot_efg_mean",
    "tot_opp_efg_mean",
    "tot_fg3a_rate_mean",
    "tot_fta_rate_mean",
    "tot_tov_rate_mean",
    "tot_oreb_pct_mean",
    "home_is_b2b",
    "away_is_b2b",
    "is_home_court",
    "sample_maturity",
]

SPREAD_FEATURE_COLS = MARGIN_FEATURE_COLS


def _infer_season_year(game_date_str: str) -> int:
    d = date.fromisoformat(str(game_date_str)[:10])
    return d.year + 1 if d.month >= 10 else d.year


def _damp_blowout_points(
    pts_for: np.ndarray,
    pts_against: np.ndarray,
    cap: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Soft-cap extreme garbage-time blowout margins (> cap) inside SOS ratings."""
    diff = pts_for - pts_against
    abs_diff = np.abs(diff)
    excess = np.maximum(0.0, abs_diff - cap)
    adj = np.sign(diff) * 0.25 * excess
    return pts_for - adj, pts_against + adj


def build_team_game_panel(hist_df: pd.DataFrame) -> pd.DataFrame:
    """
    Explode historical games into a two-sided team-game panel keyed by numeric team_id.
    Computes all Four Factors (eFG%, opp eFG%, OREB%, TOV%, FTA Rate).
    """
    if hist_df.empty:
        return pd.DataFrame()

    df = hist_df.copy()
    df["game_id"] = df["game_id"].astype(str)
    df["home_team_id"] = df["home_team_id"].astype(str)
    df["away_team_id"] = df["away_team_id"].astype(str)
    df["game_date"] = df["game_date"].astype(str).str.slice(0, 10)
    df["tipoff_utc"] = df.get("tipoff_utc", pd.Series("", index=df.index)).fillna("").astype(str)

    if "season" not in df.columns:
        df["season"] = df["game_date"].map(_infer_season_year)
    else:
        missing_s = df["season"].isna() | (df["season"] <= 0)
        if missing_s.any():
            df.loc[missing_s, "season"] = df.loc[missing_s, "game_date"].map(_infer_season_year)
    df["season"] = df["season"].astype(int)

    h_pts = df["home_pts"].astype(float).to_numpy()
    a_pts = df["away_pts"].astype(float).to_numpy()
    h_pts_sos, a_pts_sos = _damp_blowout_points(h_pts, a_pts, float(config.BLOWOUT_CAP_MARGIN))

    h_fga = df["home_fga"].astype(float).clip(lower=1.0)
    a_fga = df["away_fga"].astype(float).clip(lower=1.0)
    h_fgm = df["home_fgm"].astype(float)
    a_fgm = df["away_fgm"].astype(float)
    h_fg3m = df["home_fg3m"].astype(float)
    a_fg3m = df["away_fg3m"].astype(float)
    h_fg3a = df["home_fg3a"].astype(float)
    a_fg3a = df["away_fg3a"].astype(float)
    h_fta = df["home_fta"].astype(float)
    a_fta = df["away_fta"].astype(float)
    h_oreb = df["home_oreb"].astype(float)
    a_oreb = df["away_oreb"].astype(float)
    h_dreb = df["home_dreb"].astype(float)
    a_dreb = df["away_dreb"].astype(float)
    h_tov = df["home_tov"].astype(float)
    a_tov = df["away_tov"].astype(float)
    h_poss = df["home_poss"].astype(float).clip(lower=10.0)
    a_poss = df["away_poss"].astype(float).clip(lower=10.0)

    h_efg = ((h_fgm + 0.5 * h_fg3m) / h_fga).clip(0.25, 0.80)
    a_efg = ((a_fgm + 0.5 * a_fg3m) / a_fga).clip(0.25, 0.80)
    h_oreb_pct = (h_oreb / (h_oreb + a_dreb).clip(lower=1.0)).clip(0.05, 0.65)
    a_oreb_pct = (a_oreb / (a_oreb + h_dreb).clip(lower=1.0)).clip(0.05, 0.65)

    home_side = pd.DataFrame(
        {
            "game_id": df["game_id"],
            "season": df["season"],
            "game_date": df["game_date"],
            "tipoff_utc": df["tipoff_utc"],
            "team_id": df["home_team_id"],
            "opp_id": df["away_team_id"],
            "is_home_listed": 1,
            "is_neutral": df["is_neutral"].astype(int),
            "pts_for": h_pts,
            "pts_against": a_pts,
            "pts_for_sos": h_pts_sos,
            "pts_against_sos": a_pts_sos,
            "efg_pct": h_efg,
            "opp_efg_pct": a_efg,
            "oreb_pct": h_oreb_pct,
            "fg3a_rate": (h_fg3a / h_fga).clip(0.05, 0.75),
            "fta_rate": (h_fta / h_fga).clip(0.05, 0.90),
            "tov_rate": (h_tov / h_poss).clip(0.04, 0.40),
            "game_poss": df["game_poss"].astype(float).clip(lower=10.0),
            "game_pace": df["game_pace"].astype(float).clip(lower=40.0, upper=100.0),
        }
    )

    away_side = pd.DataFrame(
        {
            "game_id": df["game_id"],
            "season": df["season"],
            "game_date": df["game_date"],
            "tipoff_utc": df["tipoff_utc"],
            "team_id": df["away_team_id"],
            "opp_id": df["home_team_id"],
            "is_home_listed": 0,
            "is_neutral": df["is_neutral"].astype(int),
            "pts_for": a_pts,
            "pts_against": h_pts,
            "pts_for_sos": a_pts_sos,
            "pts_against_sos": h_pts_sos,
            "efg_pct": a_efg,
            "opp_efg_pct": h_efg,
            "oreb_pct": a_oreb_pct,
            "fg3a_rate": (a_fg3a / a_fga).clip(0.05, 0.75),
            "fta_rate": (a_fta / a_fga).clip(0.05, 0.90),
            "tov_rate": (a_tov / a_poss).clip(0.04, 0.40),
            "game_poss": df["game_poss"].astype(float).clip(lower=10.0),
            "game_pace": df["game_pace"].astype(float).clip(lower=40.0, upper=100.0),
        }
    )

    panel = pd.concat([home_side, away_side], ignore_index=True)
    panel["raw_ortg"] = 100.0 * (panel["pts_for"] / panel["game_poss"])
    panel["raw_drtg"] = 100.0 * (panel["pts_against"] / panel["game_poss"])

    sos_ortg_raw = 100.0 * (panel["pts_for_sos"] / panel["game_poss"])
    sos_drtg_raw = 100.0 * (panel["pts_against_sos"] / panel["game_poss"])

    hca_sign = np.where(
        panel["is_neutral"] == 1,
        0.0,
        np.where(panel["is_home_listed"] == 1, -1.0, 1.0),
    )
    panel["neut_ortg"] = sos_ortg_raw + (hca_sign * config.SOS_HCA_HALF_ORTG)
    panel["neut_drtg"] = sos_drtg_raw - (hca_sign * config.SOS_HCA_HALF_ORTG)
    panel["game_date_dt"] = pd.to_datetime(panel["game_date"])
    return panel


def _compute_trailing_league_baselines(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-date trailing league-average ORtg and Pace."""
    daily = (
        panel.groupby("game_date", as_index=False)
        .agg(
            n_obs=("raw_ortg", "count"),
            sum_ortg=("raw_ortg", "sum"),
            sum_pace=("game_pace", "sum"),
        )
        .sort_values("game_date")
        .reset_index(drop=True)
    )
    prior_n = 200.0
    cum_n = daily["n_obs"].shift(1).fillna(0.0).cumsum()
    cum_ortg = daily["sum_ortg"].shift(1).fillna(0.0).cumsum()
    cum_pace = daily["sum_pace"].shift(1).fillna(0.0).cumsum()

    daily["lg_ortg_pre"] = (prior_n * config.DEFAULT_LEAGUE_ORTG + cum_ortg) / (prior_n + cum_n)
    daily["lg_pace_pre"] = (prior_n * config.DEFAULT_LEAGUE_PACE + cum_pace) / (prior_n + cum_n)

    cum_n_post = daily["n_obs"].cumsum()
    cum_ortg_post = daily["sum_ortg"].cumsum()
    cum_pace_post = daily["sum_pace"].cumsum()
    daily["lg_ortg_post"] = (prior_n * config.DEFAULT_LEAGUE_ORTG + cum_ortg_post) / (prior_n + cum_n_post)
    daily["lg_pace_post"] = (prior_n * config.DEFAULT_LEAGUE_PACE + cum_pace_post) / (prior_n + cum_n_post)

    return daily[["game_date", "lg_ortg_pre", "lg_pace_pre", "lg_ortg_post", "lg_pace_post"]]


def _blend_series(
    n_prev: pd.Series,
    roll_vals: pd.Series,
    fallback: pd.Series,
    window: int,
) -> pd.Series:
    k = np.minimum(n_prev.to_numpy(dtype=float), float(window))
    rv = roll_vals.fillna(fallback).to_numpy(dtype=float)
    fb = fallback.to_numpy(dtype=float)
    blended = np.where(
        n_prev.to_numpy(dtype=float) <= 0.0,
        fb,
        (k * rv + (window - k) * fb) / float(window),
    )
    return pd.Series(blended, index=n_prev.index)


def _solve_sos_state(
    ti_sub: np.ndarray,
    oi_sub: np.ndarray,
    og_sub: np.ndarray,
    dg_sub: np.ndarray,
    pg_sub: np.ndarray,
    prior_o: np.ndarray,
    prior_d: np.ndarray,
    prior_p: np.ndarray,
    lg_o: float,
    n_teams: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Single canonical point-in-time iterative SOS solver shared identically
    between historical per-day training and live slate snapshot serving.
    """
    w_prior = float(config.PRIOR_GAMES_WEIGHT)
    n_iters = int(config.SOS_ITERATIONS)
    pace_coef = float(config.PACE_TEMPO_ADJ_COEF)

    if len(ti_sub) == 0:
        return (
            prior_o.copy(),
            prior_d.copy(),
            prior_p.copy(),
            np.empty(0, dtype=float),
            np.empty(0, dtype=float),
            np.empty(0, dtype=float),
        )

    cnt = np.bincount(ti_sub, minlength=n_teams).astype(float)
    po = prior_o.copy()
    pd_ = prior_d.copy()
    pp = prior_p.copy()
    for _ in range(n_iters):
        ao = og_sub * np.clip(lg_o / pd_[oi_sub], 0.70, 1.40)
        ad = dg_sub * np.clip(lg_o / po[oi_sub], 0.70, 1.40)
        ap = np.clip(pg_sub + pace_coef * (pg_sub - pp[oi_sub]), 48.0, 92.0)

        po = (w_prior * prior_o + np.bincount(ti_sub, weights=ao, minlength=n_teams)) / (w_prior + cnt)
        pd_ = (w_prior * prior_d + np.bincount(ti_sub, weights=ad, minlength=n_teams)) / (w_prior + cnt)
        pp_target = (w_prior * prior_p + np.bincount(ti_sub, weights=ap, minlength=n_teams)) / (w_prior + cnt)
        pp = 0.5 * pp + 0.5 * pp_target

    g_sos_o = og_sub * np.clip(lg_o / pd_[oi_sub], 0.70, 1.40)
    g_sos_d = dg_sub * np.clip(lg_o / po[oi_sub], 0.70, 1.40)
    g_sos_p = np.clip(pg_sub + pace_coef * (pg_sub - pp[oi_sub]), 48.0, 92.0)
    return po, pd_, pp, g_sos_o, g_sos_d, g_sos_p


def compute_team_panel_with_sos(
    hist_df: pd.DataFrame,
    snapshot_before_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """
    Run Point-in-Time 10-Pass HCA-Neutralized Iterative KenPom SOS + Four Factors.
    When snapshot_before_date is given, snapshots strictly exclude games on/after
    that date so live serving matches the exact training boundary (< game_date).
    """
    panel = build_team_game_panel(hist_df)
    if panel.empty:
        return pd.DataFrame(), pd.DataFrame(), {
            "lg_ortg": config.DEFAULT_LEAGUE_ORTG,
            "lg_pace": config.DEFAULT_LEAGUE_PACE,
        }

    daily_lg = _compute_trailing_league_baselines(panel)
    lg_pre_map = dict(zip(daily_lg["game_date"], zip(daily_lg["lg_ortg_pre"], daily_lg["lg_pace_pre"])))

    w_prior = float(config.PRIOR_GAMES_WEIGHT)
    decay = float(config.PRIOR_SEASON_CARRYOVER_DECAY)
    w10 = int(config.ROLLING_WINDOW_10)
    w5 = int(config.ROLLING_WINDOW_5)
    seasons = sorted(panel["season"].unique().tolist())

    prev_team_priors: dict[str, dict[str, float]] = {}
    prev_lg_ortg = float(config.DEFAULT_LEAGUE_ORTG)
    prev_lg_pace = float(config.DEFAULT_LEAGUE_PACE)

    enriched_seasons: list[pd.DataFrame] = []
    latest_season_snapshots: dict[str, dict[str, Any]] = {}

    four_factor_specs = (
        ("efg_pct", DEFAULT_EFG_PCT, "efg"),
        ("opp_efg_pct", DEFAULT_EFG_PCT, "opp_efg"),
        ("oreb_pct", DEFAULT_OREB_PCT, "oreb"),
        ("fg3a_rate", DEFAULT_FG3A_RATE, "fg3"),
        ("fta_rate", DEFAULT_FTA_RATE, "fta"),
        ("tov_rate", DEFAULT_TOV_RATE, "tov"),
    )

    for season_yr in seasons:
        sdf = (
            panel[panel["season"] == season_yr]
            .sort_values(["team_id", "game_date", "tipoff_utc", "game_id"])
            .copy()
            .reset_index(drop=True)
        )

        grp = sdf.groupby("team_id", sort=False)
        sdf["n_prev"] = grp.cumcount()

        prev_dt = grp["game_date_dt"].shift(1)
        raw_rest = (sdf["game_date_dt"] - prev_dt).dt.days
        sdf["rest_days_pre"] = raw_rest.clip(lower=1, upper=14).fillna(7.0)
        sdf["is_b2b_pre"] = np.where(raw_rest.notna() & (raw_rest <= 1), 1.0, 0.0)

        sdf["lg_ortg_pre"] = sdf["game_date"].map(lambda d: lg_pre_map[d][0])
        sdf["lg_pace_pre"] = sdf["game_date"].map(lambda d: lg_pre_map[d][1])

        for col, default_val, short in four_factor_specs:
            cum_col = grp[col].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
            s_pre = (w_prior * default_val + cum_col) / (w_prior + sdf["n_prev"])
            r10 = grp[col].transform(lambda x: x.shift(1).rolling(w10, min_periods=1).mean())
            r5 = grp[col].transform(lambda x: x.shift(1).rolling(w5, min_periods=1).mean())
            p10 = _blend_series(sdf["n_prev"], r10, s_pre, w10)
            p5 = _blend_series(sdf["n_prev"], r5, p10, w5)
            sdf[f"{short}_anch_pre"] = config.SPREAD_SEASON_WEIGHT * s_pre + config.SPREAD_RECENT10_WEIGHT * p10
            sdf[f"{short}_tot_pre"] = (
                config.TOTAL_SEASON_WEIGHT * s_pre
                + config.TOTAL_RECENT10_WEIGHT * p10
                + config.TOTAL_RECENT5_WEIGHT * p5
            )

        sdf = sdf.sort_values(["game_date", "tipoff_utc", "game_id", "team_id"]).reset_index(drop=True)

        season_teams = sorted(set(sdf["team_id"].unique()) | set(sdf["opp_id"].unique()))
        t_to_idx = {t: i for i, t in enumerate(season_teams)}
        n_teams = len(season_teams)

        ti_all = sdf["team_id"].map(t_to_idx).to_numpy(dtype=np.int32)
        oi_all = sdf["opp_id"].map(t_to_idx).to_numpy(dtype=np.int32)
        og_all = sdf["neut_ortg"].to_numpy(dtype=float)
        dg_all = sdf["neut_drtg"].to_numpy(dtype=float)
        pg_all = sdf["game_pace"].to_numpy(dtype=float)
        dates_all = sdf["game_date"].to_numpy()

        unique_days, day_bounds = np.unique(dates_all, return_index=True)

        season_start_lg_o = float(sdf["lg_ortg_pre"].iloc[0])
        season_start_lg_p = float(sdf["lg_pace_pre"].iloc[0])

        prior_o = np.full(n_teams, season_start_lg_o, dtype=float)
        prior_d = np.full(n_teams, season_start_lg_o, dtype=float)
        prior_p = np.full(n_teams, season_start_lg_p, dtype=float)
        for t, idx_t in t_to_idx.items():
            if t in prev_team_priors:
                pr = prev_team_priors[t]
                prior_o[idx_t] = season_start_lg_o + decay * (pr["sos_ortg_season"] - prev_lg_ortg)
                prior_d[idx_t] = season_start_lg_o + decay * (pr["sos_drtg_season"] - prev_lg_ortg)
                prior_p[idx_t] = season_start_lg_p + decay * (pr["sos_pace_season"] - prev_lg_pace)

        team_rows = [np.where(ti_all == t)[0] for t in range(n_teams)]
        team_dates = [dates_all[idxs] for idxs in team_rows]

        n_rows = len(sdf)
        sos_o_s_arr = np.zeros(n_rows, dtype=float)
        sos_d_s_arr = np.zeros(n_rows, dtype=float)
        sos_p_s_arr = np.zeros(n_rows, dtype=float)
        sos_o_10_arr = np.zeros(n_rows, dtype=float)
        sos_d_10_arr = np.zeros(n_rows, dtype=float)
        sos_p_10_arr = np.zeros(n_rows, dtype=float)
        sos_o_5_arr = np.zeros(n_rows, dtype=float)
        sos_d_5_arr = np.zeros(n_rows, dtype=float)
        sos_p_5_arr = np.zeros(n_rows, dtype=float)

        for d_idx, d_str in enumerate(unique_days):
            end = int(day_bounds[d_idx])
            d_end = int(day_bounds[d_idx + 1]) if d_idx + 1 < len(unique_days) else n_rows
            lg_o, _ = lg_pre_map[str(d_str)]

            po, pd_, pp, g_sos_o, g_sos_d, g_sos_p = _solve_sos_state(
                ti_all[:end], oi_all[:end], og_all[:end], dg_all[:end], pg_all[:end],
                prior_o, prior_d, prior_p, lg_o, n_teams,
            )

            for r in range(end, d_end):
                t = int(ti_all[r])
                sos_o_s_arr[r] = po[t]
                sos_d_s_arr[r] = pd_[t]
                sos_p_s_arr[r] = pp[t]

                k_games = int(np.searchsorted(team_dates[t], d_str, side="left"))
                if k_games <= 0:
                    sos_o_10_arr[r] = po[t]
                    sos_d_10_arr[r] = pd_[t]
                    sos_p_10_arr[r] = pp[t]
                    sos_o_5_arr[r] = po[t]
                    sos_d_5_arr[r] = pd_[t]
                    sos_p_5_arr[r] = pp[t]
                else:
                    idxs10 = team_rows[t][max(0, k_games - w10) : k_games]
                    k10 = min(k_games, w10)
                    o10 = (k10 * float(g_sos_o[idxs10].mean()) + (w10 - k10) * po[t]) / float(w10)
                    d10 = (k10 * float(g_sos_d[idxs10].mean()) + (w10 - k10) * pd_[t]) / float(w10)
                    p10 = (k10 * float(g_sos_p[idxs10].mean()) + (w10 - k10) * pp[t]) / float(w10)

                    idxs5 = idxs10[-w5:]
                    k5 = min(k_games, w5)
                    o5 = (k5 * float(g_sos_o[idxs5].mean()) + (w5 - k5) * o10) / float(w5)
                    d5 = (k5 * float(g_sos_d[idxs5].mean()) + (w5 - k5) * d10) / float(w5)
                    p5 = (k5 * float(g_sos_p[idxs5].mean()) + (w5 - k5) * p10) / float(w5)

                    sos_o_10_arr[r] = o10
                    sos_d_10_arr[r] = d10
                    sos_p_10_arr[r] = p10
                    sos_o_5_arr[r] = o5
                    sos_d_5_arr[r] = d5
                    sos_p_5_arr[r] = p5

        sdf["anch_ortg_pre"] = config.SPREAD_SEASON_WEIGHT * sos_o_s_arr + config.SPREAD_RECENT10_WEIGHT * sos_o_10_arr
        sdf["anch_drtg_pre"] = config.SPREAD_SEASON_WEIGHT * sos_d_s_arr + config.SPREAD_RECENT10_WEIGHT * sos_d_10_arr
        sdf["anch_pace_pre"] = config.SPREAD_SEASON_WEIGHT * sos_p_s_arr + config.SPREAD_RECENT10_WEIGHT * sos_p_10_arr

        sdf["tot_ortg_pre"] = (
            config.TOTAL_SEASON_WEIGHT * sos_o_s_arr
            + config.TOTAL_RECENT10_WEIGHT * sos_o_10_arr
            + config.TOTAL_RECENT5_WEIGHT * sos_o_5_arr
        )
        sdf["tot_drtg_pre"] = (
            config.TOTAL_SEASON_WEIGHT * sos_d_s_arr
            + config.TOTAL_RECENT10_WEIGHT * sos_d_10_arr
            + config.TOTAL_RECENT5_WEIGHT * sos_d_5_arr
        )
        sdf["tot_pace_pre"] = (
            config.TOTAL_SEASON_WEIGHT * sos_p_s_arr
            + config.TOTAL_RECENT10_WEIGHT * sos_p_10_arr
            + config.TOTAL_RECENT5_WEIGHT * sos_p_5_arr
        )

        enriched_seasons.append(sdf)

        # Canonical snapshot slice (identical solver, strictly < snapshot_before_date if provided)
        if snapshot_before_date and season_yr == seasons[-1]:
            snap_end = int(np.searchsorted(dates_all, snapshot_before_date, side="left"))
        else:
            snap_end = n_rows

        if snap_end > 0:
            max_snap_date = str(dates_all[snap_end - 1])
            end_lg_o = float(daily_lg.loc[daily_lg["game_date"] <= max_snap_date, "lg_ortg_post"].iloc[-1])
            end_lg_p = float(daily_lg.loc[daily_lg["game_date"] <= max_snap_date, "lg_pace_post"].iloc[-1])
        else:
            end_lg_o = season_start_lg_o
            end_lg_p = season_start_lg_p

        po_full, pd_full, pp_full, full_sos_o, full_sos_d, full_sos_p = _solve_sos_state(
            ti_all[:snap_end], oi_all[:snap_end], og_all[:snap_end], dg_all[:snap_end], pg_all[:snap_end],
            prior_o, prior_d, prior_p, end_lg_o, n_teams,
        )

        sdf_snap = sdf.iloc[:snap_end]
        season_end_priors: dict[str, dict[str, float]] = {}
        for tid, tgrp in sdf_snap.groupby("team_id", sort=False):
            t_idx = t_to_idx[tid]
            n_tot = len(tgrp)
            k_snap = int(np.searchsorted(team_dates[t_idx], dates_all[snap_end - 1], side="right")) if snap_end > 0 else 0
            t_idxs = team_rows[t_idx][:k_snap]

            s_ortg = float(po_full[t_idx])
            s_drtg = float(pd_full[t_idx])
            s_pace = float(pp_full[t_idx])

            def _arr_tail_blend(arr: np.ndarray, fb_val: float, win: int) -> float:
                k = min(len(t_idxs), win)
                if k == 0:
                    return fb_val
                tail = float(arr[t_idxs[-win:]].mean())
                return (k * tail + (win - k) * fb_val) / float(win)

            def _ser_tail_blend(ser: pd.Series, fb_val: float, win: int) -> float:
                k = min(n_tot, win)
                tail = float(ser.tail(win).mean())
                return (k * tail + (win - k) * fb_val) / float(win)

            o10 = _arr_tail_blend(full_sos_o, s_ortg, w10)
            d10 = _arr_tail_blend(full_sos_d, s_drtg, w10)
            p10 = _arr_tail_blend(full_sos_p, s_pace, w10)
            o5 = _arr_tail_blend(full_sos_o, o10, w5)
            d5 = _arr_tail_blend(full_sos_d, d10, w5)
            p5 = _arr_tail_blend(full_sos_p, p10, w5)

            snap: dict[str, Any] = {
                "team_id": tid,
                "season": season_yr,
                "games_played": n_tot,
                "last_game_date": str(tgrp["game_date"].iloc[-1]),
                "sos_ortg_season": s_ortg,
                "sos_drtg_season": s_drtg,
                "sos_pace_season": s_pace,
                "anch_ortg": config.SPREAD_SEASON_WEIGHT * s_ortg + config.SPREAD_RECENT10_WEIGHT * o10,
                "anch_drtg": config.SPREAD_SEASON_WEIGHT * s_drtg + config.SPREAD_RECENT10_WEIGHT * d10,
                "anch_pace": config.SPREAD_SEASON_WEIGHT * s_pace + config.SPREAD_RECENT10_WEIGHT * p10,
                "tot_ortg": config.TOTAL_SEASON_WEIGHT * s_ortg + config.TOTAL_RECENT10_WEIGHT * o10 + config.TOTAL_RECENT5_WEIGHT * o5,
                "tot_drtg": config.TOTAL_SEASON_WEIGHT * s_drtg + config.TOTAL_RECENT10_WEIGHT * d10 + config.TOTAL_RECENT5_WEIGHT * d5,
                "tot_pace": config.TOTAL_SEASON_WEIGHT * s_pace + config.TOTAL_RECENT10_WEIGHT * p10 + config.TOTAL_RECENT5_WEIGHT * p5,
            }

            for col, default_val, short in four_factor_specs:
                f_s = (w_prior * default_val + float(tgrp[col].sum())) / (w_prior + n_tot)
                f_10 = _ser_tail_blend(tgrp[col], f_s, w10)
                f_5 = _ser_tail_blend(tgrp[col], f_10, w5)
                snap[f"{short}_anch"] = config.SPREAD_SEASON_WEIGHT * f_s + config.SPREAD_RECENT10_WEIGHT * f_10
                snap[f"{short}_tot"] = (
                    config.TOTAL_SEASON_WEIGHT * f_s
                    + config.TOTAL_RECENT10_WEIGHT * f_10
                    + config.TOTAL_RECENT5_WEIGHT * f_5
                )

            season_end_priors[tid] = snap
            latest_season_snapshots[tid] = snap

        prev_team_priors = season_end_priors
        prev_lg_ortg = end_lg_o
        prev_lg_pace = end_lg_p

    panel_out = pd.concat(enriched_seasons, ignore_index=True)
    snapshots_df = pd.DataFrame(list(latest_season_snapshots.values()))
    league_meta = {
        "lg_ortg": float(end_lg_o),
        "lg_pace": float(end_lg_p),
        "latest_season": int(seasons[-1]),
    }
    return panel_out, snapshots_df, league_meta


def _assemble_matchup_row(
    home_feats: dict[str, Any],
    away_feats: dict[str, Any],
    is_neutral: bool,
    lg_ortg: float,
    h_gp: int,
    a_gp: int,
) -> dict[str, Any]:
    """Assemble identical symmetric Margin and Totals feature vectors."""
    is_home_court = 0.0 if is_neutral else 1.0
    exp_anch_pace = 0.5 * (float(home_feats["anch_pace"]) + float(away_feats["anch_pace"]))
    tot_exp_pace = 0.5 * (float(home_feats["tot_pace"]) + float(away_feats["tot_pace"]))

    h_kp = ((float(home_feats["anch_ortg"]) + float(away_feats["anch_drtg"]) - lg_ortg) / 100.0) * exp_anch_pace
    a_kp = ((float(away_feats["anch_ortg"]) + float(home_feats["anch_drtg"]) - lg_ortg) / 100.0) * exp_anch_pace
    kenpom_margin = h_kp - a_kp

    tot_kp = (
        (
            float(home_feats["tot_ortg"])
            + float(away_feats["tot_drtg"])
            + float(away_feats["tot_ortg"])
            + float(home_feats["tot_drtg"])
            - 2.0 * lg_ortg
        )
        / 100.0
    ) * tot_exp_pace

    maturity = min(float(min(h_gp, a_gp)), 15.0) / 15.0

    return {
        "kenpom_margin": kenpom_margin,
        "maturity_x_kenpom": maturity * kenpom_margin,
        "anch_ortg_diff": float(home_feats["anch_ortg"]) - float(away_feats["anch_ortg"]),
        "anch_drtg_diff": float(home_feats["anch_drtg"]) - float(away_feats["anch_drtg"]),
        "efg_diff": float(home_feats["efg_anch"]) - float(away_feats["efg_anch"]),
        "opp_efg_diff": float(home_feats["opp_efg_anch"]) - float(away_feats["opp_efg_anch"]),
        "tov_diff": float(home_feats["tov_anch"]) - float(away_feats["tov_anch"]),
        "oreb_diff": float(home_feats["oreb_anch"]) - float(away_feats["oreb_anch"]),
        "ftr_diff": float(home_feats["fta_anch"]) - float(away_feats["fta_anch"]),
        "is_home_court": is_home_court,
        "rest_diff": float(home_feats["rest_days"]) - float(away_feats["rest_days"]),
        "b2b_diff": float(home_feats["is_b2b"]) - float(away_feats["is_b2b"]),
        "tot_kenpom_sum": tot_kp,
        "tot_exp_pace": tot_exp_pace,
        "home_tot_ortg": float(home_feats["tot_ortg"]),
        "home_tot_drtg": float(home_feats["tot_drtg"]),
        "away_tot_ortg": float(away_feats["tot_ortg"]),
        "away_tot_drtg": float(away_feats["tot_drtg"]),
        "tot_efg_mean": 0.5 * (float(home_feats["efg_tot"]) + float(away_feats["efg_tot"])),
        "tot_opp_efg_mean": 0.5 * (float(home_feats["opp_efg_tot"]) + float(away_feats["opp_efg_tot"])),
        "tot_fg3a_rate_mean": 0.5 * (float(home_feats["fg3_tot"]) + float(away_feats["fg3_tot"])),
        "tot_fta_rate_mean": 0.5 * (float(home_feats["fta_tot"]) + float(away_feats["fta_tot"])),
        "tot_tov_rate_mean": 0.5 * (float(home_feats["tov_tot"]) + float(away_feats["tov_tot"])),
        "tot_oreb_pct_mean": 0.5 * (float(home_feats["oreb_tot"]) + float(away_feats["oreb_tot"])),
        "home_is_b2b": float(home_feats["is_b2b"]),
        "away_is_b2b": float(away_feats["is_b2b"]),
        "sample_maturity": maturity,
    }


def build_historical_matchup_frame(hist_df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly pre-game historical game-level feature dataset."""
    panel, _, _ = compute_team_panel_with_sos(hist_df)
    if panel.empty:
        return pd.DataFrame()

    home_p = panel[panel["is_home_listed"] == 1].copy()
    away_p = panel[panel["is_home_listed"] == 0].copy()

    rename_cols = {
        "n_prev": "n_prev",
        "anch_ortg_pre": "anch_ortg",
        "anch_drtg_pre": "anch_drtg",
        "anch_pace_pre": "anch_pace",
        "tot_ortg_pre": "tot_ortg",
        "tot_drtg_pre": "tot_drtg",
        "tot_pace_pre": "tot_pace",
        "efg_anch_pre": "efg_anch",
        "opp_efg_anch_pre": "opp_efg_anch",
        "tov_anch_pre": "tov_anch",
        "oreb_anch_pre": "oreb_anch",
        "fta_anch_pre": "fta_anch",
        "efg_tot_pre": "efg_tot",
        "opp_efg_tot_pre": "opp_efg_tot",
        "fg3_tot_pre": "fg3_tot",
        "fta_tot_pre": "fta_tot",
        "tov_tot_pre": "tov_tot",
        "oreb_tot_pre": "oreb_tot",
        "rest_days_pre": "rest_days",
        "is_b2b_pre": "is_b2b",
    }

    h_sub = home_p[
        ["game_id", "season", "game_date", "tipoff_utc", "team_id", "opp_id", "is_neutral", "lg_ortg_pre", "pts_for", "pts_against", *rename_cols.keys()]
    ].rename(columns={k: f"h_{v}" for k, v in rename_cols.items()})
    h_sub = h_sub.rename(
        columns={
            "team_id": "home_team_id",
            "opp_id": "away_team_id",
            "pts_for": "target_home_pts",
            "pts_against": "target_away_pts",
        }
    )

    a_sub = away_p[["game_id", *rename_cols.keys()]].rename(
        columns={k: f"a_{v}" for k, v in rename_cols.items()}
    )

    merged = h_sub.merge(a_sub, on="game_id", how="inner")
    merged["is_home_court"] = np.where(merged["is_neutral"].astype(int) == 1, 0.0, 1.0)
    exp_anch_pace = 0.5 * (merged["h_anch_pace"] + merged["a_anch_pace"])
    h_kp = ((merged["h_anch_ortg"] + merged["a_anch_drtg"] - merged["lg_ortg_pre"]) / 100.0) * exp_anch_pace
    a_kp = ((merged["a_anch_ortg"] + merged["h_anch_drtg"] - merged["lg_ortg_pre"]) / 100.0) * exp_anch_pace

    merged["kenpom_margin"] = h_kp - a_kp
    merged["sample_maturity"] = np.minimum(np.minimum(merged["h_n_prev"], merged["a_n_prev"]).astype(float), 15.0) / 15.0
    merged["maturity_x_kenpom"] = merged["sample_maturity"] * merged["kenpom_margin"]
    merged["anch_ortg_diff"] = merged["h_anch_ortg"] - merged["a_anch_ortg"]
    merged["anch_drtg_diff"] = merged["h_anch_drtg"] - merged["a_anch_drtg"]
    merged["efg_diff"] = merged["h_efg_anch"] - merged["a_efg_anch"]
    merged["opp_efg_diff"] = merged["h_opp_efg_anch"] - merged["a_opp_efg_anch"]
    merged["tov_diff"] = merged["h_tov_anch"] - merged["a_tov_anch"]
    merged["oreb_diff"] = merged["h_oreb_anch"] - merged["a_oreb_anch"]
    merged["ftr_diff"] = merged["h_fta_anch"] - merged["a_fta_anch"]
    merged["rest_diff"] = merged["h_rest_days"] - merged["a_rest_days"]
    merged["b2b_diff"] = merged["h_is_b2b"] - merged["a_is_b2b"]

    merged["tot_exp_pace"] = 0.5 * (merged["h_tot_pace"] + merged["a_tot_pace"])
    merged["tot_kenpom_sum"] = (
        (merged["h_tot_ortg"] + merged["a_tot_drtg"] + merged["a_tot_ortg"] + merged["h_tot_drtg"] - 2.0 * merged["lg_ortg_pre"])
        / 100.0
    ) * merged["tot_exp_pace"]
    merged["home_tot_ortg"] = merged["h_tot_ortg"]
    merged["home_tot_drtg"] = merged["h_tot_drtg"]
    merged["away_tot_ortg"] = merged["a_tot_ortg"]
    merged["away_tot_drtg"] = merged["a_tot_drtg"]
    merged["tot_efg_mean"] = 0.5 * (merged["h_efg_tot"] + merged["a_efg_tot"])
    merged["tot_opp_efg_mean"] = 0.5 * (merged["h_opp_efg_tot"] + merged["a_opp_efg_tot"])
    merged["tot_fg3a_rate_mean"] = 0.5 * (merged["h_fg3_tot"] + merged["a_fg3_tot"])
    merged["tot_fta_rate_mean"] = 0.5 * (merged["h_fta_tot"] + merged["a_fta_tot"])
    merged["tot_tov_rate_mean"] = 0.5 * (merged["h_tov_tot"] + merged["a_tov_tot"])
    merged["tot_oreb_pct_mean"] = 0.5 * (merged["h_oreb_tot"] + merged["a_oreb_tot"])
    merged["home_is_b2b"] = merged["h_is_b2b"]
    merged["away_is_b2b"] = merged["a_is_b2b"]

    merged["home_n_prev"] = merged["h_n_prev"].astype(int)
    merged["away_n_prev"] = merged["a_n_prev"].astype(int)
    merged["target_total_pts"] = merged["target_home_pts"] + merged["target_away_pts"]
    merged["target_home_margin"] = merged["target_home_pts"] - merged["target_away_pts"]

    keep_cols = [
        "game_id",
        "season",
        "game_date",
        "tipoff_utc",
        "home_team_id",
        "away_team_id",
        "is_neutral",
        "home_n_prev",
        "away_n_prev",
        "target_home_pts",
        "target_away_pts",
        "target_total_pts",
        "target_home_margin",
        *MARGIN_FEATURE_COLS,
        *[c for c in TOTAL_FEATURE_COLS if c not in MARGIN_FEATURE_COLS],
    ]
    return (
        merged[keep_cols]
        .sort_values(["game_date", "tipoff_utc", "game_id"])
        .reset_index(drop=True)
    )


def build_slate_features(
    hist_df: pd.DataFrame,
    slate_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build live prediction features strictly < slate_date with identical SOS solver."""
    if slate_df.empty:
        return pd.DataFrame()

    slate_date = str(slate_df["game_date"].min())
    _, snapshots_df, league_meta = compute_team_panel_with_sos(
        hist_df, snapshot_before_date=slate_date
    )
    hist_matchups = build_historical_matchup_frame(hist_df)

    hist_by_gid: dict[str, dict[str, Any]] = {}
    if not hist_matchups.empty:
        for row in hist_matchups.to_dict(orient="records"):
            hist_by_gid[str(row["game_id"])] = row

    snap_map: dict[str, dict[str, Any]] = {}
    if not snapshots_df.empty:
        for row in snapshots_df.to_dict(orient="records"):
            snap_map[str(row["team_id"])] = row

    lg_ortg = float(league_meta["lg_ortg"])
    lg_pace = float(league_meta["lg_pace"])
    current_season = int(league_meta.get("latest_season", max(config.SEASONS.keys())))
    decay = float(config.PRIOR_SEASON_CARRYOVER_DECAY)

    def _get_live_team_feats(tid: str, game_date_str: str) -> tuple[dict[str, Any], int]:
        g_dt = date.fromisoformat(str(game_date_str)[:10])
        if tid in snap_map:
            s = snap_map[tid]
            if int(s["season"]) == current_season:
                last_dt = date.fromisoformat(s["last_game_date"])
                delta_days = (g_dt - last_dt).days
                rest_days = float(min(14, max(1, delta_days)))
                is_b2b = 1.0 if delta_days <= 1 else 0.0
                return {**s, "rest_days": rest_days, "is_b2b": is_b2b}, int(s["games_played"])
            adj_o = lg_ortg + decay * (float(s["sos_ortg_season"]) - lg_ortg)
            adj_d = lg_ortg + decay * (float(s["sos_drtg_season"]) - lg_ortg)
            adj_p = lg_pace + decay * (float(s["sos_pace_season"]) - lg_pace)
            return {
                "anch_ortg": adj_o,
                "anch_drtg": adj_d,
                "anch_pace": adj_p,
                "tot_ortg": adj_o,
                "tot_drtg": adj_d,
                "tot_pace": adj_p,
                "efg_anch": DEFAULT_EFG_PCT,
                "opp_efg_anch": DEFAULT_EFG_PCT,
                "tov_anch": DEFAULT_TOV_RATE,
                "oreb_anch": DEFAULT_OREB_PCT,
                "fta_anch": DEFAULT_FTA_RATE,
                "efg_tot": DEFAULT_EFG_PCT,
                "opp_efg_tot": DEFAULT_EFG_PCT,
                "fg3_tot": DEFAULT_FG3A_RATE,
                "fta_tot": DEFAULT_FTA_RATE,
                "tov_tot": DEFAULT_TOV_RATE,
                "oreb_tot": DEFAULT_OREB_PCT,
                "rest_days": 7.0,
                "is_b2b": 0.0,
            }, 0

        return {
            "anch_ortg": lg_ortg,
            "anch_drtg": lg_ortg,
            "anch_pace": lg_pace,
            "tot_ortg": lg_ortg,
            "tot_drtg": lg_ortg,
            "tot_pace": lg_pace,
            "efg_anch": DEFAULT_EFG_PCT,
            "opp_efg_anch": DEFAULT_EFG_PCT,
            "tov_anch": DEFAULT_TOV_RATE,
            "oreb_anch": DEFAULT_OREB_PCT,
            "fta_anch": DEFAULT_FTA_RATE,
            "efg_tot": DEFAULT_EFG_PCT,
            "opp_efg_tot": DEFAULT_EFG_PCT,
            "fg3_tot": DEFAULT_FG3A_RATE,
            "fta_tot": DEFAULT_FTA_RATE,
            "tov_tot": DEFAULT_TOV_RATE,
            "oreb_tot": DEFAULT_OREB_PCT,
            "rest_days": 7.0,
            "is_b2b": 0.0,
        }, 0

    feature_rows: list[dict[str, Any]] = []
    for row in slate_df.to_dict(orient="records"):
        gid = str(row["game_id"])
        if gid in hist_by_gid:
            h_row = hist_by_gid[gid]
            feats = {
                col: h_row[col]
                for col in set(MARGIN_FEATURE_COLS) | set(TOTAL_FEATURE_COLS)
            }
            feats["game_id"] = gid
            feats["home_games_played"] = int(h_row["home_n_prev"])
            feats["away_games_played"] = int(h_row["away_n_prev"])
            feature_rows.append(feats)
            continue

        h_feats, h_gp = _get_live_team_feats(str(row["home_team_id"]), str(row["game_date"]))
        a_feats, a_gp = _get_live_team_feats(str(row["away_team_id"]), str(row["game_date"]))
        feats = _assemble_matchup_row(
            h_feats,
            a_feats,
            is_neutral=bool(row.get("is_neutral", False)),
            lg_ortg=lg_ortg,
            h_gp=h_gp,
            a_gp=a_gp,
        )
        feats["game_id"] = gid
        feats["home_games_played"] = h_gp
        feats["away_games_played"] = a_gp
        feature_rows.append(feats)

    feat_df = pd.DataFrame(feature_rows)
    return slate_df.merge(feat_df, on="game_id", how="left")
