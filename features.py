"""Zero-lookahead NCAA D-I feature engineering with 8-Pass Iterative KenPom SOS."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

import config

DEFAULT_FG3A_RATE = 0.365
DEFAULT_FTA_RATE = 0.310
DEFAULT_TOV_RATE = 0.178

SPREAD_FEATURE_COLS = [
    "home_anch_ortg",
    "home_anch_drtg",
    "away_anch_ortg",
    "away_anch_drtg",
    "exp_anch_pace",
    "is_home_court",
    "home_rest_days",
    "away_rest_days",
    "home_is_b2b",
    "away_is_b2b",
]

TOTAL_FEATURE_COLS = [
    "rec_pace_mean",
    "home_rec_ortg",
    "home_rec_drtg",
    "away_rec_ortg",
    "away_rec_drtg",
    "home_rec_pts_for",
    "away_rec_pts_for",
    "home_rec_pts_against",
    "away_rec_pts_against",
    "rec_fg3a_rate_mean",
    "rec_fta_rate_mean",
    "rec_tov_rate_mean",
    "home_is_b2b",
    "away_is_b2b",
    "is_home_court",
]


def _infer_season_year(game_date_str: str) -> int:
    d = date.fromisoformat(str(game_date_str)[:10])
    return d.year + 1 if d.month >= 9 else d.year


def build_team_game_panel(hist_df: pd.DataFrame) -> pd.DataFrame:
    """
    Explode historical games into a two-sided team-game panel keyed by numeric team_id.
    Normalizes raw scoring to 40-minute regulation pace (pts_for_40, pts_against_40)
    so Overtime periods never inflate recent scoring trends.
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

    team_min = (
        df.get("team_min", pd.Series(config.REGULATION_TEAM_MINUTES, index=df.index))
        .fillna(config.REGULATION_TEAM_MINUTES)
        .astype(float)
        .clip(lower=config.MIN_VALID_TEAM_MINUTES)
    )
    scale_40 = config.REGULATION_GAME_MINUTES / (team_min / 5.0)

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
            "pts_for": df["home_pts"].astype(float),
            "pts_against": df["away_pts"].astype(float),
            "pts_for_40": df["home_pts"].astype(float) * scale_40,
            "pts_against_40": df["away_pts"].astype(float) * scale_40,
            "fga": df["home_fga"].astype(float).clip(lower=1.0),
            "fg3a": df["home_fg3a"].astype(float),
            "fta": df["home_fta"].astype(float),
            "tov": df["home_tov"].astype(float),
            "team_poss": df["home_poss"].astype(float).clip(lower=10.0),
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
            "pts_for": df["away_pts"].astype(float),
            "pts_against": df["home_pts"].astype(float),
            "pts_for_40": df["away_pts"].astype(float) * scale_40,
            "pts_against_40": df["home_pts"].astype(float) * scale_40,
            "fga": df["away_fga"].astype(float).clip(lower=1.0),
            "fg3a": df["away_fg3a"].astype(float),
            "fta": df["away_fta"].astype(float),
            "tov": df["away_tov"].astype(float),
            "team_poss": df["away_poss"].astype(float).clip(lower=10.0),
            "game_poss": df["game_poss"].astype(float).clip(lower=10.0),
            "game_pace": df["game_pace"].astype(float).clip(lower=40.0, upper=100.0),
        }
    )

    panel = pd.concat([home_side, away_side], ignore_index=True)
    panel["raw_ortg"] = 100.0 * (panel["pts_for"] / panel["game_poss"])
    panel["raw_drtg"] = 100.0 * (panel["pts_against"] / panel["game_poss"])

    # HCA-neutralized ratings for SOS solver (strips home-court padding from SOS)
    hca_sign = np.where(
        panel["is_neutral"] == 1,
        0.0,
        np.where(panel["is_home_listed"] == 1, -1.0, 1.0),
    )
    panel["neut_ortg"] = panel["raw_ortg"] + (hca_sign * config.SOS_HCA_HALF_ORTG)
    panel["neut_drtg"] = panel["raw_drtg"] - (hca_sign * config.SOS_HCA_HALF_ORTG)

    panel["fg3a_rate"] = (panel["fg3a"] / panel["fga"]).clip(0.05, 0.75)
    panel["fta_rate"] = (panel["fta"] / panel["fga"]).clip(0.05, 0.90)
    panel["tov_rate"] = (panel["tov"] / panel["team_poss"]).clip(0.04, 0.40)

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


def compute_team_panel_with_sos(
    hist_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """
    Run Point-in-Time 8-Pass HCA-Neutralized Iterative KenPom SOS season-by-season.
    Strictly enforces date < game_date (zero look-ahead) while solving the full
    pre-date opponent graph so early-season games update cleanly as opponents play.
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
    n_iters = int(config.SOS_ITERATIONS)
    w10 = int(config.ROLLING_WINDOW_10)
    w5 = int(config.ROLLING_WINDOW_5)
    seasons = sorted(panel["season"].unique().tolist())

    prev_team_priors: dict[str, dict[str, float]] = {}
    prev_lg_ortg = float(config.DEFAULT_LEAGUE_ORTG)
    prev_lg_pace = float(config.DEFAULT_LEAGUE_PACE)

    enriched_seasons: list[pd.DataFrame] = []
    latest_season_snapshots: dict[str, dict[str, Any]] = {}

    for season_yr in seasons:
        # Chronological sort by game_date guarantees contiguous day slices [:end]
        sdf = (
            panel[panel["season"] == season_yr]
            .sort_values(["game_date", "tipoff_utc", "game_id", "team_id"])
            .copy()
            .reset_index(drop=True)
        )

        # Build fast non-SOS pre-game rolling stats (40-min scoring, shot/TOV rates, rest)
        sdf = sdf.sort_values(["team_id", "game_date", "tipoff_utc", "game_id"]).reset_index(drop=True)
        grp = sdf.groupby("team_id", sort=False)
        sdf["n_prev"] = grp.cumcount()

        prev_dt = grp["game_date_dt"].shift(1)
        raw_rest = (sdf["game_date_dt"] - prev_dt).dt.days
        sdf["rest_days_pre"] = raw_rest.clip(lower=1, upper=14).fillna(7.0)
        sdf["is_b2b_pre"] = np.where(raw_rest.notna() & (raw_rest <= 1), 1.0, 0.0)

        sdf["lg_ortg_pre"] = sdf["game_date"].map(lambda d: lg_pre_map[d][0])
        sdf["lg_pace_pre"] = sdf["game_date"].map(lambda d: lg_pre_map[d][1])
        prior_pts_base = sdf["lg_ortg_pre"] * (sdf["lg_pace_pre"] / 100.0)

        cum_pts40_f = grp["pts_for_40"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        cum_pts40_a = grp["pts_against_40"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        pts40_f_s = (w_prior * prior_pts_base + cum_pts40_f) / (w_prior + sdf["n_prev"])
        pts40_a_s = (w_prior * prior_pts_base + cum_pts40_a) / (w_prior + sdf["n_prev"])

        cum_fg3 = grp["fg3a_rate"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        cum_fta = grp["fta_rate"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        cum_tov = grp["tov_rate"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        fg3_s = (w_prior * DEFAULT_FG3A_RATE + cum_fg3) / (w_prior + sdf["n_prev"])
        fta_s = (w_prior * DEFAULT_FTA_RATE + cum_fta) / (w_prior + sdf["n_prev"])
        tov_s = (w_prior * DEFAULT_TOV_RATE + cum_tov) / (w_prior + sdf["n_prev"])

        for col, fb, out10, out5 in (
            ("pts_for_40", pts40_f_s, "pts_for_10g_pre", "pts_for_5g_pre"),
            ("pts_against_40", pts40_a_s, "pts_against_10g_pre", "pts_against_5g_pre"),
            ("fg3a_rate", fg3_s, "fg3a_rate_10g_pre", "fg3a_rate_5g_pre"),
            ("fta_rate", fta_s, "fta_rate_10g_pre", "fta_rate_5g_pre"),
            ("tov_rate", tov_s, "tov_rate_10g_pre", "tov_rate_5g_pre"),
        ):
            r10 = grp[col].transform(lambda x: x.shift(1).rolling(w10, min_periods=1).mean())
            r5 = grp[col].transform(lambda x: x.shift(1).rolling(w5, min_periods=1).mean())
            sdf[out10] = _blend_series(sdf["n_prev"], r10, fb, w10)
            sdf[out5] = _blend_series(sdf["n_prev"], r5, sdf[out10], w5)

        # Re-sort strictly by date for Point-in-Time Iterative SOS solver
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
            lg_o, lg_p = lg_pre_map[str(d_str)]

            if end == 0:
                sos_o_s_arr[end:d_end] = prior_o[ti_all[end:d_end]]
                sos_d_s_arr[end:d_end] = prior_d[ti_all[end:d_end]]
                sos_p_s_arr[end:d_end] = prior_p[ti_all[end:d_end]]
                sos_o_10_arr[end:d_end] = sos_o_s_arr[end:d_end]
                sos_d_10_arr[end:d_end] = sos_d_s_arr[end:d_end]
                sos_p_10_arr[end:d_end] = sos_p_s_arr[end:d_end]
                sos_o_5_arr[end:d_end] = sos_o_s_arr[end:d_end]
                sos_d_5_arr[end:d_end] = sos_d_s_arr[end:d_end]
                sos_p_5_arr[end:d_end] = sos_p_s_arr[end:d_end]
                continue

            ti_sub = ti_all[:end]
            oi_sub = oi_all[:end]
            og_sub = og_all[:end]
            dg_sub = dg_all[:end]
            pg_sub = pg_all[:end]
            cnt = np.bincount(ti_sub, minlength=n_teams).astype(float)

            po = prior_o.copy()
            pd_ = prior_d.copy()
            pp = prior_p.copy()
            for _ in range(n_iters):
                ao = og_sub * np.clip(lg_o / pd_[oi_sub], 0.70, 1.40)
                ad = dg_sub * np.clip(lg_o / po[oi_sub], 0.70, 1.40)
                ap = pg_sub * np.clip(lg_p / pp[oi_sub], 0.80, 1.25)
                po = (w_prior * prior_o + np.bincount(ti_sub, weights=ao, minlength=n_teams)) / (w_prior + cnt)
                pd_ = (w_prior * prior_d + np.bincount(ti_sub, weights=ad, minlength=n_teams)) / (w_prior + cnt)
                pp = (w_prior * prior_p + np.bincount(ti_sub, weights=ap, minlength=n_teams)) / (w_prior + cnt)

            # Single-game SOS using converged pre-date opponent ratings
            g_sos_o = og_sub * np.clip(lg_o / pd_[oi_sub], 0.70, 1.40)
            g_sos_d = dg_sub * np.clip(lg_o / po[oi_sub], 0.70, 1.40)
            g_sos_p = pg_sub * np.clip(lg_p / pp[oi_sub], 0.80, 1.25)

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

        sdf["rec_ortg_pre"] = config.TOTAL_RECENT10_WEIGHT * sos_o_10_arr + config.TOTAL_RECENT5_WEIGHT * sos_o_5_arr
        sdf["rec_drtg_pre"] = config.TOTAL_RECENT10_WEIGHT * sos_d_10_arr + config.TOTAL_RECENT5_WEIGHT * sos_d_5_arr
        sdf["rec_pace_pre"] = config.TOTAL_RECENT10_WEIGHT * sos_p_10_arr + config.TOTAL_RECENT5_WEIGHT * sos_p_5_arr

        sdf["rec_pts_for_pre"] = (
            config.TOTAL_RECENT10_WEIGHT * sdf["pts_for_10g_pre"]
            + config.TOTAL_RECENT5_WEIGHT * sdf["pts_for_5g_pre"]
        )
        sdf["rec_pts_against_pre"] = (
            config.TOTAL_RECENT10_WEIGHT * sdf["pts_against_10g_pre"]
            + config.TOTAL_RECENT5_WEIGHT * sdf["pts_against_5g_pre"]
        )
        sdf["rec_fg3a_rate_pre"] = (
            config.TOTAL_RECENT10_WEIGHT * sdf["fg3a_rate_10g_pre"]
            + config.TOTAL_RECENT5_WEIGHT * sdf["fg3a_rate_5g_pre"]
        )
        sdf["rec_fta_rate_pre"] = (
            config.TOTAL_RECENT10_WEIGHT * sdf["fta_rate_10g_pre"]
            + config.TOTAL_RECENT5_WEIGHT * sdf["fta_rate_5g_pre"]
        )
        sdf["rec_tov_rate_pre"] = (
            config.TOTAL_RECENT10_WEIGHT * sdf["tov_rate_10g_pre"]
            + config.TOTAL_RECENT5_WEIGHT * sdf["tov_rate_5g_pre"]
        )

        enriched_seasons.append(sdf)

        # ------------------------------------------------------------------
        # FINAL CONVERGED POST-SEASON / CURRENT LIVE SNAPSHOTS
        # ------------------------------------------------------------------
        end_lg_o = float(daily_lg.loc[daily_lg["game_date"] <= sdf["game_date"].max(), "lg_ortg_post"].iloc[-1])
        end_lg_p = float(daily_lg.loc[daily_lg["game_date"] <= sdf["game_date"].max(), "lg_pace_post"].iloc[-1])
        end_pts_base = end_lg_o * (end_lg_p / 100.0)

        cnt_full = np.bincount(ti_all, minlength=n_teams).astype(float)
        po_full = prior_o.copy()
        pd_full = prior_d.copy()
        pp_full = prior_p.copy()
        for _ in range(n_iters):
            ao = og_all * np.clip(end_lg_o / pd_full[oi_all], 0.70, 1.40)
            ad = dg_all * np.clip(end_lg_o / po_full[oi_all], 0.70, 1.40)
            ap = pg_all * np.clip(end_lg_p / pp_full[oi_all], 0.80, 1.25)
            po_full = (w_prior * prior_o + np.bincount(ti_all, weights=ao, minlength=n_teams)) / (w_prior + cnt_full)
            pd_full = (w_prior * prior_d + np.bincount(ti_all, weights=ad, minlength=n_teams)) / (w_prior + cnt_full)
            pp_full = (w_prior * prior_p + np.bincount(ti_all, weights=ap, minlength=n_teams)) / (w_prior + cnt_full)

        full_sos_o = og_all * np.clip(end_lg_o / pd_full[oi_all], 0.70, 1.40)
        full_sos_d = dg_all * np.clip(end_lg_o / po_full[oi_all], 0.70, 1.40)
        full_sos_p = pg_all * np.clip(end_lg_p / pp_full[oi_all], 0.80, 1.25)

        season_end_priors: dict[str, dict[str, float]] = {}
        for tid, tgrp in sdf.groupby("team_id", sort=False):
            t_idx = t_to_idx[tid]
            t_idxs = team_rows[t_idx]
            n_tot = len(t_idxs)

            s_ortg = float(po_full[t_idx])
            s_drtg = float(pd_full[t_idx])
            s_pace = float(pp_full[t_idx])

            pts_f_s = (w_prior * end_pts_base + float(tgrp["pts_for_40"].sum())) / (w_prior + n_tot)
            pts_a_s = (w_prior * end_pts_base + float(tgrp["pts_against_40"].sum())) / (w_prior + n_tot)
            fg3_s = (w_prior * DEFAULT_FG3A_RATE + float(tgrp["fg3a_rate"].sum())) / (w_prior + n_tot)
            fta_s = (w_prior * DEFAULT_FTA_RATE + float(tgrp["fta_rate"].sum())) / (w_prior + n_tot)
            tov_s = (w_prior * DEFAULT_TOV_RATE + float(tgrp["tov_rate"].sum())) / (w_prior + n_tot)

            def _arr_tail_blend(arr: np.ndarray, fb_val: float, win: int) -> float:
                k = min(n_tot, win)
                tail = float(arr[t_idxs[-win:]].mean())
                return (k * tail + (win - k) * fb_val) / float(win)

            def _ser_tail_blend(ser: pd.Series, fb_val: float, win: int) -> float:
                k = min(n_tot, win)
                tail = float(ser.tail(win).mean())
                return (k * tail + (win - k) * fb_val) / float(win)

            o10 = _arr_tail_blend(full_sos_o, s_ortg, w10)
            d10 = _arr_tail_blend(full_sos_d, s_drtg, w10)
            p10 = _arr_tail_blend(full_sos_p, s_pace, w10)
            pf10 = _ser_tail_blend(tgrp["pts_for_40"], pts_f_s, w10)
            pa10 = _ser_tail_blend(tgrp["pts_against_40"], pts_a_s, w10)
            fg3_10 = _ser_tail_blend(tgrp["fg3a_rate"], fg3_s, w10)
            fta_10 = _ser_tail_blend(tgrp["fta_rate"], fta_s, w10)
            tov_10 = _ser_tail_blend(tgrp["tov_rate"], tov_s, w10)

            o5 = _arr_tail_blend(full_sos_o, o10, w5)
            d5 = _arr_tail_blend(full_sos_d, d10, w5)
            p5 = _arr_tail_blend(full_sos_p, p10, w5)
            pf5 = _ser_tail_blend(tgrp["pts_for_40"], pf10, w5)
            pa5 = _ser_tail_blend(tgrp["pts_against_40"], pa10, w5)
            fg3_5 = _ser_tail_blend(tgrp["fg3a_rate"], fg3_10, w5)
            fta_5 = _ser_tail_blend(tgrp["fta_rate"], fta_10, w5)
            tov_5 = _ser_tail_blend(tgrp["tov_rate"], tov_10, w5)

            snap = {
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
                "rec_ortg": config.TOTAL_RECENT10_WEIGHT * o10 + config.TOTAL_RECENT5_WEIGHT * o5,
                "rec_drtg": config.TOTAL_RECENT10_WEIGHT * d10 + config.TOTAL_RECENT5_WEIGHT * d5,
                "rec_pace": config.TOTAL_RECENT10_WEIGHT * p10 + config.TOTAL_RECENT5_WEIGHT * p5,
                "rec_pts_for": config.TOTAL_RECENT10_WEIGHT * pf10 + config.TOTAL_RECENT5_WEIGHT * pf5,
                "rec_pts_against": config.TOTAL_RECENT10_WEIGHT * pa10 + config.TOTAL_RECENT5_WEIGHT * pa5,
                "rec_fg3a_rate": config.TOTAL_RECENT10_WEIGHT * fg3_10 + config.TOTAL_RECENT5_WEIGHT * fg3_5,
                "rec_fta_rate": config.TOTAL_RECENT10_WEIGHT * fta_10 + config.TOTAL_RECENT5_WEIGHT * fta_5,
                "rec_tov_rate": config.TOTAL_RECENT10_WEIGHT * tov_10 + config.TOTAL_RECENT5_WEIGHT * tov_5,
            }
            season_end_priors[tid] = snap
            latest_season_snapshots[tid] = snap

        prev_team_priors = season_end_priors
        prev_lg_ortg = end_lg_o
        prev_lg_pace = end_lg_p

    panel_out = pd.concat(enriched_seasons, ignore_index=True)
    snapshots_df = pd.DataFrame(list(latest_season_snapshots.values()))
    league_meta = {
        "lg_ortg": float(daily_lg["lg_ortg_post"].iloc[-1]),
        "lg_pace": float(daily_lg["lg_pace_post"].iloc[-1]),
        "latest_season": int(seasons[-1]),
    }
    return panel_out, snapshots_df, league_meta


def _assemble_matchup_row(
    home_feats: dict[str, Any],
    away_feats: dict[str, Any],
    is_neutral: bool,
) -> dict[str, Any]:
    """Assemble identical Spread and Totals feature vectors from home/away pre-game stats."""
    is_home_court = 0.0 if is_neutral else 1.0
    return {
        "home_anch_ortg": float(home_feats["anch_ortg"]),
        "home_anch_drtg": float(home_feats["anch_drtg"]),
        "away_anch_ortg": float(away_feats["anch_ortg"]),
        "away_anch_drtg": float(away_feats["anch_drtg"]),
        "exp_anch_pace": 0.5 * (float(home_feats["anch_pace"]) + float(away_feats["anch_pace"])),
        "is_home_court": is_home_court,
        "home_rest_days": float(home_feats["rest_days"]),
        "away_rest_days": float(away_feats["rest_days"]),
        "home_is_b2b": float(home_feats["is_b2b"]),
        "away_is_b2b": float(away_feats["is_b2b"]),
        "rec_pace_mean": 0.5 * (float(home_feats["rec_pace"]) + float(away_feats["rec_pace"])),
        "home_rec_ortg": float(home_feats["rec_ortg"]),
        "home_rec_drtg": float(home_feats["rec_drtg"]),
        "away_rec_ortg": float(away_feats["rec_ortg"]),
        "away_rec_drtg": float(away_feats["rec_drtg"]),
        "home_rec_pts_for": float(home_feats["rec_pts_for"]),
        "away_rec_pts_for": float(away_feats["rec_pts_for"]),
        "home_rec_pts_against": float(home_feats["rec_pts_against"]),
        "away_rec_pts_against": float(away_feats["rec_pts_against"]),
        "rec_fg3a_rate_mean": 0.5 * (float(home_feats["rec_fg3a_rate"]) + float(away_feats["rec_fg3a_rate"])),
        "rec_fta_rate_mean": 0.5 * (float(home_feats["rec_fta_rate"]) + float(away_feats["rec_fta_rate"])),
        "rec_tov_rate_mean": 0.5 * (float(home_feats["rec_tov_rate"]) + float(away_feats["rec_tov_rate"])),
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
        "rec_ortg_pre": "rec_ortg",
        "rec_drtg_pre": "rec_drtg",
        "rec_pace_pre": "rec_pace",
        "rec_pts_for_pre": "rec_pts_for",
        "rec_pts_against_pre": "rec_pts_against",
        "rec_fg3a_rate_pre": "rec_fg3a_rate",
        "rec_fta_rate_pre": "rec_fta_rate",
        "rec_tov_rate_pre": "rec_tov_rate",
        "rest_days_pre": "rest_days",
        "is_b2b_pre": "is_b2b",
    }

    h_sub = home_p[
        ["game_id", "season", "game_date", "tipoff_utc", "team_id", "opp_id", "is_neutral", "pts_for", "pts_against", *rename_cols.keys()]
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
    merged["home_anch_ortg"] = merged["h_anch_ortg"]
    merged["home_anch_drtg"] = merged["h_anch_drtg"]
    merged["away_anch_ortg"] = merged["a_anch_ortg"]
    merged["away_anch_drtg"] = merged["a_anch_drtg"]
    merged["exp_anch_pace"] = 0.5 * (merged["h_anch_pace"] + merged["a_anch_pace"])
    merged["home_rest_days"] = merged["h_rest_days"]
    merged["away_rest_days"] = merged["a_rest_days"]
    merged["home_is_b2b"] = merged["h_is_b2b"]
    merged["away_is_b2b"] = merged["a_is_b2b"]

    merged["rec_pace_mean"] = 0.5 * (merged["h_rec_pace"] + merged["a_rec_pace"])
    merged["home_rec_ortg"] = merged["h_rec_ortg"]
    merged["home_rec_drtg"] = merged["h_rec_drtg"]
    merged["away_rec_ortg"] = merged["a_rec_ortg"]
    merged["away_rec_drtg"] = merged["a_rec_drtg"]
    merged["home_rec_pts_for"] = merged["h_rec_pts_for"]
    merged["away_rec_pts_for"] = merged["a_rec_pts_for"]
    merged["home_rec_pts_against"] = merged["h_rec_pts_against"]
    merged["away_rec_pts_against"] = merged["a_rec_pts_against"]
    merged["rec_fg3a_rate_mean"] = 0.5 * (merged["h_rec_fg3a_rate"] + merged["a_rec_fg3a_rate"])
    merged["rec_fta_rate_mean"] = 0.5 * (merged["h_rec_fta_rate"] + merged["a_rec_fta_rate"])
    merged["rec_tov_rate_mean"] = 0.5 * (merged["h_rec_tov_rate"] + merged["a_rec_tov_rate"])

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
        *SPREAD_FEATURE_COLS,
        *[c for c in TOTAL_FEATURE_COLS if c not in SPREAD_FEATURE_COLS],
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
    """Build live prediction features for today's slate with zero train-serve skew."""
    if slate_df.empty:
        return pd.DataFrame()

    _, snapshots_df, league_meta = compute_team_panel_with_sos(hist_df)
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
    lg_pts = lg_ortg * (lg_pace / 100.0)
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
            return {
                "anch_ortg": lg_ortg + decay * (float(s["sos_ortg_season"]) - lg_ortg),
                "anch_drtg": lg_ortg + decay * (float(s["sos_drtg_season"]) - lg_ortg),
                "anch_pace": lg_pace + decay * (float(s["sos_pace_season"]) - lg_pace),
                "rec_ortg": lg_ortg + decay * (float(s["sos_ortg_season"]) - lg_ortg),
                "rec_drtg": lg_ortg + decay * (float(s["sos_drtg_season"]) - lg_ortg),
                "rec_pace": lg_pace + decay * (float(s["sos_pace_season"]) - lg_pace),
                "rec_pts_for": lg_pts,
                "rec_pts_against": lg_pts,
                "rec_fg3a_rate": DEFAULT_FG3A_RATE,
                "rec_fta_rate": DEFAULT_FTA_RATE,
                "rec_tov_rate": DEFAULT_TOV_RATE,
                "rest_days": 7.0,
                "is_b2b": 0.0,
            }, 0

        return {
            "anch_ortg": lg_ortg,
            "anch_drtg": lg_ortg,
            "anch_pace": lg_pace,
            "rec_ortg": lg_ortg,
            "rec_drtg": lg_ortg,
            "rec_pace": lg_pace,
            "rec_pts_for": lg_pts,
            "rec_pts_against": lg_pts,
            "rec_fg3a_rate": DEFAULT_FG3A_RATE,
            "rec_fta_rate": DEFAULT_FTA_RATE,
            "rec_tov_rate": DEFAULT_TOV_RATE,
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
                for col in set(SPREAD_FEATURE_COLS) | set(TOTAL_FEATURE_COLS)
            }
            feats["game_id"] = gid
            feats["home_games_played"] = int(h_row["home_n_prev"])
            feats["away_games_played"] = int(h_row["away_n_prev"])
            feature_rows.append(feats)
            continue

        h_feats, h_gp = _get_live_team_feats(str(row["home_team_id"]), str(row["game_date"]))
        a_feats, a_gp = _get_live_team_feats(str(row["away_team_id"]), str(row["game_date"]))
        feats = _assemble_matchup_row(h_feats, a_feats, is_neutral=bool(row.get("is_neutral", False)))
        feats["game_id"] = gid
        feats["home_games_played"] = h_gp
        feats["away_games_played"] = a_gp
        feature_rows.append(feats)

    feat_df = pd.DataFrame(feature_rows)
    return slate_df.merge(feat_df, on="game_id", how="left")
