"""Zero-lookahead NCAA D-I feature engineering with Two-Pass SOS adjustment."""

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


def _blend_window(
    n_prev: pd.Series,
    roll_vals: pd.Series,
    fallback: pd.Series,
    window: int,
) -> pd.Series:
    """Blend short-window rolling stats smoothly with fallback early in season."""
    k = np.minimum(n_prev.to_numpy(dtype=float), float(window))
    rv = roll_vals.fillna(fallback).to_numpy(dtype=float)
    fb = fallback.to_numpy(dtype=float)
    blended = np.where(n_prev.to_numpy(dtype=float) <= 0.0, fb, (k * rv + (window - k) * fb) / float(window))
    return pd.Series(blended, index=n_prev.index)


def build_team_game_panel(hist_df: pd.DataFrame) -> pd.DataFrame:
    """Explode historical games into a two-sided team-game panel keyed by numeric team_id."""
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
    panel["fg3a_rate"] = (panel["fg3a"] / panel["fga"]).clip(0.05, 0.75)
    panel["fta_rate"] = (panel["fta"] / panel["fga"]).clip(0.05, 0.90)
    panel["tov_rate"] = (panel["tov"] / panel["team_poss"]).clip(0.04, 0.40)

    panel["game_date_dt"] = pd.to_datetime(panel["game_date"])
    panel = panel.sort_values(["season", "team_id", "game_date", "tipoff_utc", "game_id"]).reset_index(drop=True)
    return panel


def _compute_trailing_league_baselines(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Compute strictly pre-date trailing league-average ORtg and Pace so no future
    league distributions leak into earlier seasons or dates.
    """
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

    # Also compute end-of-day inclusive league averages (used only for future-slate snapshots)
    cum_n_post = daily["n_obs"].cumsum()
    cum_ortg_post = daily["sum_ortg"].cumsum()
    cum_pace_post = daily["sum_pace"].cumsum()
    daily["lg_ortg_post"] = (prior_n * config.DEFAULT_LEAGUE_ORTG + cum_ortg_post) / (prior_n + cum_n_post)
    daily["lg_pace_post"] = (prior_n * config.DEFAULT_LEAGUE_PACE + cum_pace_post) / (prior_n + cum_n_post)

    return daily[["game_date", "lg_ortg_pre", "lg_pace_pre", "lg_ortg_post", "lg_pace_post"]]


def compute_team_panel_with_sos(
    hist_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """
    Run Two-Pass Opponent-Adjusted Efficiency (KenPom-style SOS) season-by-season
    with strict .shift(1) pre-game isolation.

    Returns:
        panel_enriched: Full team-game panel with pre-game features.
        latest_snapshots: One row per team_id representing current post-game state.
        league_meta: Latest trailing league averages (lg_ortg, lg_pace).
    """
    panel = build_team_game_panel(hist_df)
    if panel.empty:
        return pd.DataFrame(), pd.DataFrame(), {
            "lg_ortg": config.DEFAULT_LEAGUE_ORTG,
            "lg_pace": config.DEFAULT_LEAGUE_PACE,
        }

    daily_lg = _compute_trailing_league_baselines(panel)
    panel = panel.merge(daily_lg[["game_date", "lg_ortg_pre", "lg_pace_pre"]], on="game_date", how="left")

    w_prior = float(config.PRIOR_GAMES_WEIGHT)
    decay = float(config.PRIOR_SEASON_CARRYOVER_DECAY)
    seasons = sorted(panel["season"].unique().tolist())

    prev_team_priors: dict[str, dict[str, float]] = {}
    prev_lg_ortg = float(config.DEFAULT_LEAGUE_ORTG)
    prev_lg_pace = float(config.DEFAULT_LEAGUE_PACE)

    enriched_seasons: list[pd.DataFrame] = []
    latest_season_snapshots: dict[str, dict[str, Any]] = {}

    for season_yr in seasons:
        sdf = (
            panel[panel["season"] == season_yr]
            .sort_values(["team_id", "game_date", "tipoff_utc", "game_id"])
            .copy()
            .reset_index(drop=True)
        )

        # Resolve decayed prior-season carryover per team (strictly from prior seasons)
        season_start_lg_ortg = float(sdf["lg_ortg_pre"].iloc[0])
        season_start_lg_pace = float(sdf["lg_pace_pre"].iloc[0])

        def _get_prior(tid: str, key: str, curr_lg: float, prev_lg: float) -> float:
            if tid in prev_team_priors:
                return curr_lg + decay * (prev_team_priors[tid][key] - prev_lg)
            return curr_lg

        sdf["prior_ortg"] = sdf["team_id"].map(
            lambda t: _get_prior(t, "sos_ortg_season", season_start_lg_ortg, prev_lg_ortg)
        )
        sdf["prior_drtg"] = sdf["team_id"].map(
            lambda t: _get_prior(t, "sos_drtg_season", season_start_lg_ortg, prev_lg_ortg)
        )
        sdf["prior_pace"] = sdf["team_id"].map(
            lambda t: _get_prior(t, "sos_pace_season", season_start_lg_pace, prev_lg_pace)
        )

        # ------------------------------------------------------------------
        # PASS 1: Strict .shift(1) pre-game raw ORtg, DRtg, Pace & Rest
        # ------------------------------------------------------------------
        grp = sdf.groupby("team_id", sort=False)
        sdf["n_prev"] = grp.cumcount()

        cum_raw_ortg_pre = grp["raw_ortg"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        cum_raw_drtg_pre = grp["raw_drtg"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        cum_raw_pace_pre = grp["game_pace"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())

        sdf["raw_ortg_pre"] = (w_prior * sdf["prior_ortg"] + cum_raw_ortg_pre) / (w_prior + sdf["n_prev"])
        sdf["raw_drtg_pre"] = (w_prior * sdf["prior_drtg"] + cum_raw_drtg_pre) / (w_prior + sdf["n_prev"])
        sdf["raw_pace_pre"] = (w_prior * sdf["prior_pace"] + cum_raw_pace_pre) / (w_prior + sdf["n_prev"])

        prev_dt = grp["game_date_dt"].shift(1)
        raw_rest = (sdf["game_date_dt"] - prev_dt).dt.days
        sdf["rest_days_pre"] = raw_rest.clip(lower=1, upper=14).fillna(7.0)
        sdf["is_b2b_pre"] = np.where(raw_rest.notna() & (raw_rest <= 1), 1.0, 0.0)

        # Merge opponent's Pass-1 pre-game ratings onto each game row
        opp_pre = sdf[
            ["game_id", "team_id", "raw_ortg_pre", "raw_drtg_pre", "raw_pace_pre"]
        ].rename(
            columns={
                "team_id": "opp_id",
                "raw_ortg_pre": "opp_raw_ortg_pre",
                "raw_drtg_pre": "opp_raw_drtg_pre",
                "raw_pace_pre": "opp_raw_pace_pre",
            }
        )
        sdf = sdf.merge(opp_pre, on=["game_id", "opp_id"], how="left")
        sdf["opp_raw_ortg_pre"] = sdf["opp_raw_ortg_pre"].fillna(sdf["lg_ortg_pre"])
        sdf["opp_raw_drtg_pre"] = sdf["opp_raw_drtg_pre"].fillna(sdf["lg_ortg_pre"])
        sdf["opp_raw_pace_pre"] = sdf["opp_raw_pace_pre"].fillna(sdf["lg_pace_pre"])

        # ------------------------------------------------------------------
        # PASS 2: Opponent-Adjusted Single-Game Efficiency & Pace
        # ------------------------------------------------------------------
        ortg_mult = (sdf["lg_ortg_pre"] / sdf["opp_raw_drtg_pre"]).clip(0.75, 1.35)
        drtg_mult = (sdf["lg_ortg_pre"] / sdf["opp_raw_ortg_pre"]).clip(0.75, 1.35)
        pace_mult = (sdf["lg_pace_pre"] / sdf["opp_raw_pace_pre"]).clip(0.80, 1.25)

        sdf["sos_ortg_game"] = sdf["raw_ortg"] * ortg_mult
        sdf["sos_drtg_game"] = sdf["raw_drtg"] * drtg_mult
        sdf["sos_pace_game"] = sdf["game_pace"] * pace_mult

        sdf = sdf.sort_values(["team_id", "game_date", "tipoff_utc", "game_id"]).reset_index(drop=True)
        grp2 = sdf.groupby("team_id", sort=False)

        # Season SOS Baselines (pre-game)
        cum_sos_ortg_pre = grp2["sos_ortg_game"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        cum_sos_drtg_pre = grp2["sos_drtg_game"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        cum_sos_pace_pre = grp2["sos_pace_game"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())

        sdf["sos_ortg_season_pre"] = (w_prior * sdf["prior_ortg"] + cum_sos_ortg_pre) / (w_prior + sdf["n_prev"])
        sdf["sos_drtg_season_pre"] = (w_prior * sdf["prior_drtg"] + cum_sos_drtg_pre) / (w_prior + sdf["n_prev"])
        sdf["sos_pace_season_pre"] = (w_prior * sdf["prior_pace"] + cum_sos_pace_pre) / (w_prior + sdf["n_prev"])

        # Baseline expected scoring for shot/scoring priors
        prior_pts_baseline = sdf["lg_ortg_pre"] * (sdf["lg_pace_pre"] / 100.0)
        cum_pts_for_pre = grp2["pts_for"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        cum_pts_ag_pre = grp2["pts_against"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        pts_for_season_pre = (w_prior * prior_pts_baseline + cum_pts_for_pre) / (w_prior + sdf["n_prev"])
        pts_ag_season_pre = (w_prior * prior_pts_baseline + cum_pts_ag_pre) / (w_prior + sdf["n_prev"])

        cum_fg3_pre = grp2["fg3a_rate"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        cum_fta_pre = grp2["fta_rate"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        cum_tov_pre = grp2["tov_rate"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        fg3_season_pre = (w_prior * DEFAULT_FG3A_RATE + cum_fg3_pre) / (w_prior + sdf["n_prev"])
        fta_season_pre = (w_prior * DEFAULT_FTA_RATE + cum_fta_pre) / (w_prior + sdf["n_prev"])
        tov_season_pre = (w_prior * DEFAULT_TOV_RATE + cum_tov_pre) / (w_prior + sdf["n_prev"])

        # Rolling 10G & 5G pre-game averages (strictly shifted by 1)
        w10 = config.ROLLING_WINDOW_10
        w5 = config.ROLLING_WINDOW_5

        for col, fallback_s, out10, out5 in (
            ("sos_ortg_game", sdf["sos_ortg_season_pre"], "sos_ortg_10g_pre", "sos_ortg_5g_pre"),
            ("sos_drtg_game", sdf["sos_drtg_season_pre"], "sos_drtg_10g_pre", "sos_drtg_5g_pre"),
            ("sos_pace_game", sdf["sos_pace_season_pre"], "sos_pace_10g_pre", "sos_pace_5g_pre"),
            ("pts_for", pts_for_season_pre, "pts_for_10g_pre", "pts_for_5g_pre"),
            ("pts_against", pts_ag_season_pre, "pts_against_10g_pre", "pts_against_5g_pre"),
            ("fg3a_rate", fg3_season_pre, "fg3a_rate_10g_pre", "fg3a_rate_5g_pre"),
            ("fta_rate", fta_season_pre, "fta_rate_10g_pre", "fta_rate_5g_pre"),
            ("tov_rate", tov_season_pre, "tov_rate_10g_pre", "tov_rate_5g_pre"),
        ):
            r10 = grp2[col].transform(lambda x: x.shift(1).rolling(w10, min_periods=1).mean())
            r5 = grp2[col].transform(lambda x: x.shift(1).rolling(w5, min_periods=1).mean())
            sdf[out10] = _blend_window(sdf["n_prev"], r10, fallback_s, w10)
            sdf[out5] = _blend_window(sdf["n_prev"], r5, sdf[out10], w5)

        # Horizon composites for pre-game rows
        sdf["anch_ortg_pre"] = (
            config.SPREAD_SEASON_WEIGHT * sdf["sos_ortg_season_pre"]
            + config.SPREAD_RECENT10_WEIGHT * sdf["sos_ortg_10g_pre"]
        )
        sdf["anch_drtg_pre"] = (
            config.SPREAD_SEASON_WEIGHT * sdf["sos_drtg_season_pre"]
            + config.SPREAD_RECENT10_WEIGHT * sdf["sos_drtg_10g_pre"]
        )
        sdf["anch_pace_pre"] = (
            config.SPREAD_SEASON_WEIGHT * sdf["sos_pace_season_pre"]
            + config.SPREAD_RECENT10_WEIGHT * sdf["sos_pace_10g_pre"]
        )

        sdf["rec_ortg_pre"] = (
            config.TOTAL_RECENT10_WEIGHT * sdf["sos_ortg_10g_pre"]
            + config.TOTAL_RECENT5_WEIGHT * sdf["sos_ortg_5g_pre"]
        )
        sdf["rec_drtg_pre"] = (
            config.TOTAL_RECENT10_WEIGHT * sdf["sos_drtg_10g_pre"]
            + config.TOTAL_RECENT5_WEIGHT * sdf["sos_drtg_5g_pre"]
        )
        sdf["rec_pace_pre"] = (
            config.TOTAL_RECENT10_WEIGHT * sdf["sos_pace_10g_pre"]
            + config.TOTAL_RECENT5_WEIGHT * sdf["sos_pace_5g_pre"]
        )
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
        # POST-GAME SNAPSHOTS (for next-season priors & current live slate)
        # ------------------------------------------------------------------
        end_lg_ortg = float(daily_lg.loc[daily_lg["game_date"] <= sdf["game_date"].max(), "lg_ortg_post"].iloc[-1])
        end_lg_pace = float(daily_lg.loc[daily_lg["game_date"] <= sdf["game_date"].max(), "lg_pace_post"].iloc[-1])
        end_pts_base = end_lg_ortg * (end_lg_pace / 100.0)

        season_end_priors: dict[str, dict[str, float]] = {}
        for tid, tgrp in sdf.groupby("team_id", sort=False):
            n_tot = len(tgrp)
            p_ortg = float(tgrp["prior_ortg"].iloc[0])
            p_drtg = float(tgrp["prior_drtg"].iloc[0])
            p_pace = float(tgrp["prior_pace"].iloc[0])

            sos_ortg_s = (w_prior * p_ortg + float(tgrp["sos_ortg_game"].sum())) / (w_prior + n_tot)
            sos_drtg_s = (w_prior * p_drtg + float(tgrp["sos_drtg_game"].sum())) / (w_prior + n_tot)
            sos_pace_s = (w_prior * p_pace + float(tgrp["sos_pace_game"].sum())) / (w_prior + n_tot)

            pts_for_s = (w_prior * end_pts_base + float(tgrp["pts_for"].sum())) / (w_prior + n_tot)
            pts_ag_s = (w_prior * end_pts_base + float(tgrp["pts_against"].sum())) / (w_prior + n_tot)
            fg3_s = (w_prior * DEFAULT_FG3A_RATE + float(tgrp["fg3a_rate"].sum())) / (w_prior + n_tot)
            fta_s = (w_prior * DEFAULT_FTA_RATE + float(tgrp["fta_rate"].sum())) / (w_prior + n_tot)
            tov_s = (w_prior * DEFAULT_TOV_RATE + float(tgrp["tov_rate"].sum())) / (w_prior + n_tot)

            def _post_blend(series: pd.Series, fallback_val: float, win: int) -> float:
                k = min(n_tot, win)
                tail_mean = float(series.tail(win).mean())
                return (k * tail_mean + (win - k) * fallback_val) / float(win)

            ortg_10 = _post_blend(tgrp["sos_ortg_game"], sos_ortg_s, w10)
            drtg_10 = _post_blend(tgrp["sos_drtg_game"], sos_drtg_s, w10)
            pace_10 = _post_blend(tgrp["sos_pace_game"], sos_pace_s, w10)
            pts_f_10 = _post_blend(tgrp["pts_for"], pts_for_s, w10)
            pts_a_10 = _post_blend(tgrp["pts_against"], pts_ag_s, w10)
            fg3_10 = _post_blend(tgrp["fg3a_rate"], fg3_s, w10)
            fta_10 = _post_blend(tgrp["fta_rate"], fta_s, w10)
            tov_10 = _post_blend(tgrp["tov_rate"], tov_s, w10)

            ortg_5 = _post_blend(tgrp["sos_ortg_game"], ortg_10, w5)
            drtg_5 = _post_blend(tgrp["sos_drtg_game"], drtg_10, w5)
            pace_5 = _post_blend(tgrp["sos_pace_game"], pace_10, w5)
            pts_f_5 = _post_blend(tgrp["pts_for"], pts_f_10, w5)
            pts_a_5 = _post_blend(tgrp["pts_against"], pts_a_10, w5)
            fg3_5 = _post_blend(tgrp["fg3a_rate"], fg3_10, w5)
            fta_5 = _post_blend(tgrp["fta_rate"], fta_10, w5)
            tov_5 = _post_blend(tgrp["tov_rate"], tov_10, w5)

            snap = {
                "team_id": tid,
                "season": season_yr,
                "games_played": n_tot,
                "last_game_date": str(tgrp["game_date"].iloc[-1]),
                "sos_ortg_season": sos_ortg_s,
                "sos_drtg_season": sos_drtg_s,
                "sos_pace_season": sos_pace_s,
                "anch_ortg": config.SPREAD_SEASON_WEIGHT * sos_ortg_s + config.SPREAD_RECENT10_WEIGHT * ortg_10,
                "anch_drtg": config.SPREAD_SEASON_WEIGHT * sos_drtg_s + config.SPREAD_RECENT10_WEIGHT * drtg_10,
                "anch_pace": config.SPREAD_SEASON_WEIGHT * sos_pace_s + config.SPREAD_RECENT10_WEIGHT * pace_10,
                "rec_ortg": config.TOTAL_RECENT10_WEIGHT * ortg_10 + config.TOTAL_RECENT5_WEIGHT * ortg_5,
                "rec_drtg": config.TOTAL_RECENT10_WEIGHT * drtg_10 + config.TOTAL_RECENT5_WEIGHT * drtg_5,
                "rec_pace": config.TOTAL_RECENT10_WEIGHT * pace_10 + config.TOTAL_RECENT5_WEIGHT * pace_5,
                "rec_pts_for": config.TOTAL_RECENT10_WEIGHT * pts_f_10 + config.TOTAL_RECENT5_WEIGHT * pts_f_5,
                "rec_pts_against": config.TOTAL_RECENT10_WEIGHT * pts_a_10 + config.TOTAL_RECENT5_WEIGHT * pts_a_5,
                "rec_fg3a_rate": config.TOTAL_RECENT10_WEIGHT * fg3_10 + config.TOTAL_RECENT5_WEIGHT * fg3_5,
                "rec_fta_rate": config.TOTAL_RECENT10_WEIGHT * fta_10 + config.TOTAL_RECENT5_WEIGHT * fta_5,
                "rec_tov_rate": config.TOTAL_RECENT10_WEIGHT * tov_10 + config.TOTAL_RECENT5_WEIGHT * tov_5,
            }
            season_end_priors[tid] = snap
            latest_season_snapshots[tid] = snap

        prev_team_priors = season_end_priors
        prev_lg_ortg = end_lg_ortg
        prev_lg_pace = end_lg_pace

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
        # Spread Features (Anchored 60/40 SOS + Neutral/Home + Rest)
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
        # Dedicated Totals Features (Recent 50/50 SOS + Shot/FT/TOV rates + B2B)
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
    """
    Build clean historical game-level feature dataset with targets:
      - target_home_pts
      - target_away_pts
      - target_total_pts
      - target_home_margin
    All features are strictly pre-game (.shift(1)).
    """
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

    h_sub = home_p[["game_id", "season", "game_date", "tipoff_utc", "team_id", "opp_id", "is_neutral", "pts_for", "pts_against", *rename_cols.keys()]].rename(
        columns={k: f"h_{v}" for k, v in rename_cols.items()}
    )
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
    """
    Build live prediction features for today's slate using identical pre-game
    feature alignment. Games already completed in hist_df retain their true
    pre-game features (zero lookahead even on evening re-runs).
    """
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
            # Prior season carryover for a team playing its first game of new season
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
            # Preserve exact historical pre-game features if already completed today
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
