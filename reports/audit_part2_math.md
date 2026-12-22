# Audit Part 2 — Feature Engineering & Walk-Forward Models
Generated: Dec 22, 2026 12:53 AM CST

### File: `features.py`
```python
"""Zero-lookahead NCAA D-I feature engine with Schedule Strength, Venue HCA & Team Volatility."""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

import config

DEFAULT_EFG_PCT = 0.505
DEFAULT_FG2_PCT = 0.502
DEFAULT_FG3_PCT = 0.338
DEFAULT_FG3A_RATE = 0.365
DEFAULT_OREB_PCT = 0.285
DEFAULT_FTA_RATE = 0.310
DEFAULT_TOV_RATE = 0.178
DEFAULT_STL_RATE = 0.095
DEFAULT_PF_RATE = 0.255
DEFAULT_FT_PCT = 0.715

_EPOCH_DATE = pd.Timestamp("2020-01-01")

# Strictly Anti-Symmetric, Non-Collinear Features: f(A, B) = -f(B, A) on neutral courts
MARGIN_FEATURE_COLS = [
    "kenpom_margin",
    "maturity_x_kenpom",
    "anch_ortg_diff",
    "anch_drtg_diff",
    "opp_sos_diff",
    "early_unc_x_sos_diff",
    "home_venue_hca_bonus",
    "efg_diff",
    "opp_efg_diff",
    "efg_luck_diff",
    "opp_efg_luck_diff",
    "tov_diff",
    "opp_tov_diff",
    "stl_diff",
    "oreb_diff",
    "ftr_diff",
    "ft_pct_diff",
    "is_home_court",
    "rest_diff",
    "b2b_diff",
    "fatigue_7d_diff",
]

# Era-Relative, Strictly Home/Away Swap-Invariant Features on neutral courts
TOTAL_FEATURE_COLS = [
    "tot_kp_dev",
    "maturity_x_tot_dev",
    "tot_pace_dev",
    "tot_pace_spread",
    "maturity_x_pace_dev",
    "tot_ortg_dev",
    "tot_drtg_dev",
    "abs_est_margin",
    "close_game_intensity",
    "tot_efg_mean",
    "tot_opp_efg_mean",
    "tot_efg_luck_mean",
    "tot_opp_efg_luck_mean",
    "tot_fg3a_rate_mean",
    "tot_opp_fg3r_mean",
    "tot_fta_rate_mean",
    "tot_pf_rate_mean",
    "tot_tov_rate_mean",
    "tot_stl_rate_mean",
    "tot_oreb_pct_mean",
    "tot_ft_pct_mean",
    "tot_b2b_sum",
    "tot_fatigue_7d_sum",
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


def compute_sigma_features(df: pd.DataFrame) -> np.ndarray:
    """Compute canonical game-level + team-volatility features for heteroscedastic sigma."""
    early_unc = 1.0 - np.clip(df["sample_maturity"].to_numpy(dtype=float), 0.0, 1.0)
    pace_dev = (df["tot_exp_pace"].to_numpy(dtype=float) - float(config.DEFAULT_LEAGUE_PACE)) / 10.0
    fg3_dev = (df["tot_fg3a_rate_mean"].to_numpy(dtype=float) - DEFAULT_FG3A_RATE) / 0.05
    abs_kp = np.abs(df["kenpom_margin"].to_numpy(dtype=float)) / 15.0
    close_int = df["close_game_intensity"].to_numpy(dtype=float)
    default_vol = float(getattr(config, "DEFAULT_TEAM_VOL", 13.5))
    vol_dev = (df["team_vol_mean"].to_numpy(dtype=float) - default_vol) / 4.0
    return np.column_stack([early_unc, pace_dev, fg3_dev, abs_kp, close_int, vol_dev])


def _count_prior_7d(day_arr: np.ndarray) -> np.ndarray:
    """Count strictly prior games played within [cur - 7d, cur - 1d] for workload fatigue."""
    n = len(day_arr)
    out = np.zeros(n, dtype=float)
    for i in range(n):
        cur = day_arr[i]
        cnt = 0
        j = i - 1
        while j >= 0:
            diff = cur - day_arr[j]
            if diff > 7:
                break
            if diff >= 1:
                cnt += 1
            j -= 1
        out[i] = float(cnt)
    return out


def build_team_game_panel(hist_df: pd.DataFrame) -> pd.DataFrame:
    """Explode historical games into a two-sided team-game panel keyed by team_id."""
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

    team_min = df.get("team_min", pd.Series(200.0, index=df.index)).fillna(200.0).astype(float).clip(lower=200.0)

    h_pts = df["home_pts"].astype(float).to_numpy()
    a_pts = df["away_pts"].astype(float).to_numpy()
    h_pts_sos, a_pts_sos = _damp_blowout_points(h_pts, a_pts, float(config.BLOWOUT_CAP_MARGIN))

    h_fga = df["home_fga"].astype(float).clip(lower=1.0)
    a_fga = df["away_fga"].astype(float).clip(lower=1.0)
    h_fgm = df["home_fgm"].astype(float)
    a_fgm = df["away_fgm"].astype(float)
    h_fg3m = df["home_fg3m"].astype(float)
    a_fg3m = df["away_fg3m"].astype(float)
    h_fg3a = df["home_fg3a"].astype(float).clip(lower=0.0)
    a_fg3a = df["away_fg3a"].astype(float).clip(lower=0.0)
    h_ftm = df["home_ftm"].astype(float).clip(lower=0.0)
    a_ftm = df["away_ftm"].astype(float).clip(lower=0.0)
    h_fta = df["home_fta"].astype(float).clip(lower=0.0)
    a_fta = df["away_fta"].astype(float).clip(lower=0.0)
    h_oreb = df["home_oreb"].astype(float).clip(lower=0.0)
    a_oreb = df["away_oreb"].astype(float).clip(lower=0.0)
    h_dreb = df["home_dreb"].astype(float).clip(lower=0.0)
    a_dreb = df["away_dreb"].astype(float).clip(lower=0.0)
    h_tov = df["home_tov"].astype(float).clip(lower=0.0)
    a_tov = df["away_tov"].astype(float).clip(lower=0.0)
    h_stl = df.get("home_stl", pd.Series(0.0, index=df.index)).fillna(0.0).astype(float).clip(lower=0.0)
    a_stl = df.get("away_stl", pd.Series(0.0, index=df.index)).fillna(0.0).astype(float).clip(lower=0.0)
    h_pf = df.get("home_pf", pd.Series(0.0, index=df.index)).fillna(0.0).astype(float).clip(lower=0.0)
    a_pf = df.get("away_pf", pd.Series(0.0, index=df.index)).fillna(0.0).astype(float).clip(lower=0.0)
    h_poss = df["home_poss"].astype(float).clip(lower=10.0)
    a_poss = df["away_poss"].astype(float).clip(lower=10.0)

    h_fg2m = (h_fgm - h_fg3m).clip(lower=0.0)
    a_fg2m = (a_fgm - a_fg3m).clip(lower=0.0)
    h_fg2a = (h_fga - h_fg3a).clip(lower=1.0)
    a_fg2a = (a_fga - a_fg3a).clip(lower=1.0)

    h_efg = ((h_fgm + 0.5 * h_fg3m) / h_fga).clip(0.25, 0.80)
    a_efg = ((a_fgm + 0.5 * a_fg3m) / a_fga).clip(0.25, 0.80)
    h_fg2_pct = (h_fg2m / h_fg2a).clip(0.25, 0.80)
    a_fg2_pct = (a_fg2m / a_fg2a).clip(0.25, 0.80)
    h_fg3r = (h_fg3a / h_fga).clip(0.05, 0.75)
    a_fg3r = (a_fg3a / a_fga).clip(0.05, 0.75)
    h_oreb_pct = (h_oreb / (h_oreb + a_dreb).clip(lower=1.0)).clip(0.05, 0.65)
    a_oreb_pct = (a_oreb / (a_oreb + h_dreb).clip(lower=1.0)).clip(0.05, 0.65)
    h_tov_rate = (h_tov / h_poss).clip(0.04, 0.40)
    a_tov_rate = (a_tov / a_poss).clip(0.04, 0.40)
    h_fta_rate = (h_fta / h_fga).clip(0.05, 0.90)
    a_fta_rate = (a_fta / a_fga).clip(0.05, 0.90)
    h_stl_rate = (h_stl / a_poss).clip(0.01, 0.25)
    a_stl_rate = (a_stl / h_poss).clip(0.01, 0.25)
    h_pf_rate = (h_pf / a_poss).clip(0.10, 0.45)
    a_pf_rate = (a_pf / h_poss).clip(0.10, 0.45)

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
            "team_min": team_min,
            "pts_for": h_pts,
            "pts_against": a_pts,
            "pts_for_sos": h_pts_sos,
            "pts_against_sos": a_pts_sos,
            "efg_pct": h_efg,
            "opp_efg_pct": a_efg,
            "fg2_pct": h_fg2_pct,
            "opp_fg2_pct": a_fg2_pct,
            "fg3a_rate": h_fg3r,
            "opp_fg3a_rate": a_fg3r,
            "oreb_pct": h_oreb_pct,
            "opp_oreb_pct": a_oreb_pct,
            "fta_rate": h_fta_rate,
            "opp_fta_rate": a_fta_rate,
            "tov_rate": h_tov_rate,
            "opp_tov_rate": a_tov_rate,
            "stl_rate": h_stl_rate,
            "opp_stl_rate": a_stl_rate,
            "pf_rate": h_pf_rate,
            "opp_pf_rate": a_pf_rate,
            "fg3m": h_fg3m.clip(lower=0.0),
            "fg3a": h_fg3a,
            "opp_fg3m": a_fg3m.clip(lower=0.0),
            "opp_fg3a": a_fg3a,
            "ftm": h_ftm,
            "fta": h_fta,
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
            "team_min": team_min,
            "pts_for": a_pts,
            "pts_against": h_pts,
            "pts_for_sos": a_pts_sos,
            "pts_against_sos": h_pts_sos,
            "efg_pct": a_efg,
            "opp_efg_pct": h_efg,
            "fg2_pct": a_fg2_pct,
            "opp_fg2_pct": h_fg2_pct,
            "fg3a_rate": a_fg3r,
            "opp_fg3a_rate": h_fg3r,
            "oreb_pct": a_oreb_pct,
            "opp_oreb_pct": h_oreb_pct,
            "fta_rate": a_fta_rate,
            "opp_fta_rate": h_fta_rate,
            "tov_rate": a_tov_rate,
            "opp_tov_rate": h_tov_rate,
            "stl_rate": a_stl_rate,
            "opp_stl_rate": h_stl_rate,
            "pf_rate": a_pf_rate,
            "opp_pf_rate": h_pf_rate,
            "fg3m": a_fg3m.clip(lower=0.0),
            "fg3a": a_fg3a,
            "opp_fg3m": h_fg3m.clip(lower=0.0),
            "opp_fg3a": h_fg3a,
            "ftm": a_ftm,
            "fta": a_fta,
            "game_poss": df["game_poss"].astype(float).clip(lower=10.0),
            "game_pace": df["game_pace"].astype(float).clip(lower=40.0, upper=100.0),
        }
    )

    panel = pd.concat([home_side, away_side], ignore_index=True)
    panel["raw_ortg"] = 100.0 * (panel["pts_for"] / panel["game_poss"])
    panel["raw_drtg"] = 100.0 * (panel["pts_against"] / panel["game_poss"])
    panel["game_date_dt"] = pd.to_datetime(panel["game_date"])
    return panel


def _compute_trailing_league_baselines(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-date seasonal trailing league baselines anchored to prior season."""
    seasons = sorted(panel["season"].unique().tolist())
    prior_n = 200.0
    anchors = {
        "lg_ortg": float(config.DEFAULT_LEAGUE_ORTG),
        "lg_pace": float(config.DEFAULT_LEAGUE_PACE),
        "lg_efg": DEFAULT_EFG_PCT,
        "lg_fg2": DEFAULT_FG2_PCT,
        "lg_fg3r": DEFAULT_FG3A_RATE,
        "lg_tov": DEFAULT_TOV_RATE,
        "lg_oreb": DEFAULT_OREB_PCT,
        "lg_ftr": DEFAULT_FTA_RATE,
        "lg_stl": DEFAULT_STL_RATE,
        "lg_pf": DEFAULT_PF_RATE,
        "lg_ft_pct": DEFAULT_FT_PCT,
        "lg_fg3_pct": DEFAULT_FG3_PCT,
    }

    parts: list[pd.DataFrame] = []
    for s_yr in seasons:
        sub = panel[panel["season"] == s_yr]
        daily = (
            sub.groupby("game_date", as_index=False)
            .agg(
                n_obs=("raw_ortg", "count"),
                sum_ortg=("raw_ortg", "sum"),
                sum_pace=("game_pace", "sum"),
                sum_efg=("efg_pct", "sum"),
                sum_fg2=("fg2_pct", "sum"),
                sum_fg3r=("fg3a_rate", "sum"),
                sum_tov=("tov_rate", "sum"),
                sum_oreb=("oreb_pct", "sum"),
                sum_ftr=("fta_rate", "sum"),
                sum_stl=("stl_rate", "sum"),
                sum_pf=("pf_rate", "sum"),
                sum_ftm=("ftm", "sum"),
                sum_fta=("fta", "sum"),
                sum_fg3m=("fg3m", "sum"),
                sum_fg3a=("fg3a", "sum"),
            )
            .sort_values("game_date")
            .reset_index(drop=True)
        )
        daily["season"] = s_yr
        cum_n_pre = daily["n_obs"].shift(1).fillna(0.0).cumsum()
        cum_n_post = daily["n_obs"].cumsum()

        for sum_col, name in (
            ("sum_ortg", "lg_ortg"),
            ("sum_pace", "lg_pace"),
            ("sum_efg", "lg_efg"),
            ("sum_fg2", "lg_fg2"),
            ("sum_fg3r", "lg_fg3r"),
            ("sum_tov", "lg_tov"),
            ("sum_oreb", "lg_oreb"),
            ("sum_ftr", "lg_ftr"),
            ("sum_stl", "lg_stl"),
            ("sum_pf", "lg_pf"),
        ):
            s_pre = daily[sum_col].shift(1).fillna(0.0).cumsum()
            s_post = daily[sum_col].cumsum()
            daily[f"{name}_pre"] = (prior_n * anchors[name] + s_pre) / (prior_n + cum_n_pre)
            daily[f"{name}_post"] = (prior_n * anchors[name] + s_post) / (prior_n + cum_n_post)

        prior_fta = 4000.0
        ftm_pre = daily["sum_ftm"].shift(1).fillna(0.0).cumsum()
        fta_pre = daily["sum_fta"].shift(1).fillna(0.0).cumsum()
        ftm_post = daily["sum_ftm"].cumsum()
        fta_post = daily["sum_fta"].cumsum()
        daily["lg_ft_pct_pre"] = (prior_fta * anchors["lg_ft_pct"] + ftm_pre) / (prior_fta + fta_pre)
        daily["lg_ft_pct_post"] = (prior_fta * anchors["lg_ft_pct"] + ftm_post) / (prior_fta + fta_post)

        prior_fg3a = 6000.0
        fg3m_pre = daily["sum_fg3m"].shift(1).fillna(0.0).cumsum()
        fg3a_pre = daily["sum_fg3a"].shift(1).fillna(0.0).cumsum()
        fg3m_post = daily["sum_fg3m"].cumsum()
        fg3a_post = daily["sum_fg3a"].cumsum()
        daily["lg_fg3_pct_pre"] = (prior_fg3a * anchors["lg_fg3_pct"] + fg3m_pre) / (prior_fg3a + fg3a_pre)
        daily["lg_fg3_pct_post"] = (prior_fg3a * anchors["lg_fg3_pct"] + fg3m_post) / (prior_fg3a + fg3a_post)

        for name in anchors:
            anchors[name] = float(daily[f"{name}_post"].iloc[-1])
        parts.append(daily)

    return pd.concat(parts, ignore_index=True)


def _solve_sos_state(
    ti_sub: np.ndarray,
    oi_sub: np.ndarray,
    og_sub: np.ndarray,
    dg_sub: np.ndarray,
    pg_sub: np.ndarray,
    w_sub: np.ndarray,
    prior_o: np.ndarray,
    prior_d: np.ndarray,
    prior_p: np.ndarray,
    lg_o: float,
    n_teams: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Canonical point-in-time iterative efficiency & pace SOS solver."""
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

    w_sum = np.bincount(ti_sub, weights=w_sub, minlength=n_teams).astype(float)
    po = prior_o.copy()
    pd_ = prior_d.copy()
    pp = prior_p.copy()
    for _ in range(n_iters):
        ao = og_sub * np.clip(lg_o / pd_[oi_sub], 0.70, 1.40)
        ad = dg_sub * np.clip(lg_o / po[oi_sub], 0.70, 1.40)
        ap = np.clip(pg_sub + pace_coef * (pg_sub - pp[oi_sub]), 48.0, 92.0)

        po = (w_prior * prior_o + np.bincount(ti_sub, weights=w_sub * ao, minlength=n_teams)) / (w_prior + w_sum)
        pd_ = (w_prior * prior_d + np.bincount(ti_sub, weights=w_sub * ad, minlength=n_teams)) / (w_prior + w_sum)
        pp_target = (w_prior * prior_p + np.bincount(ti_sub, weights=w_sub * ap, minlength=n_teams)) / (w_prior + w_sum)
        pp = 0.5 * pp + 0.5 * pp_target

    g_sos_o = og_sub * np.clip(lg_o / pd_[oi_sub], 0.70, 1.40)
    g_sos_d = dg_sub * np.clip(lg_o / po[oi_sub], 0.70, 1.40)
    g_sos_p = np.clip(pg_sub + pace_coef * (pg_sub - pp[oi_sub]), 48.0, 92.0)
    return po, pd_, pp, g_sos_o, g_sos_d, g_sos_p


def _solve_factor_sos_state(
    ti_sub: np.ndarray,
    oi_sub: np.ndarray,
    off_sub: np.ndarray,
    def_sub: np.ndarray,
    w_sub: np.ndarray,
    prior_off: np.ndarray,
    prior_def: np.ndarray,
    lg_val: float,
    lo: float,
    hi: float,
    n_teams: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Point-in-time additive opponent-adjusted Four Factor solver."""
    w_prior = float(config.FOUR_FACTOR_PRIOR_WEIGHT)
    n_iters = int(config.FOUR_FACTOR_SOS_ITERATIONS)

    if len(ti_sub) == 0:
        return (
            prior_off.copy(),
            prior_def.copy(),
            np.empty(0, dtype=float),
            np.empty(0, dtype=float),
        )

    w_sum = np.bincount(ti_sub, weights=w_sub, minlength=n_teams).astype(float)
    po = prior_off.copy()
    pd_ = prior_def.copy()
    for _ in range(n_iters):
        ao = np.clip(off_sub - (pd_[oi_sub] - lg_val), lo, hi)
        ad = np.clip(def_sub - (po[oi_sub] - lg_val), lo, hi)
        po = (w_prior * prior_off + np.bincount(ti_sub, weights=w_sub * ao, minlength=n_teams)) / (w_prior + w_sum)
        pd_ = (w_prior * prior_def + np.bincount(ti_sub, weights=w_sub * ad, minlength=n_teams)) / (w_prior + w_sum)

    g_off = np.clip(off_sub - (pd_[oi_sub] - lg_val), lo, hi)
    g_def = np.clip(def_sub - (po[oi_sub] - lg_val), lo, hi)
    return po, pd_, g_off, g_def


def _compute_contextual_team_states(
    end: int,
    ti_sub: np.ndarray,
    oi_sub: np.ndarray,
    is_true_home_sub: np.ndarray,
    po: np.ndarray,
    pd_: np.ndarray,
    g_sos_o: np.ndarray,
    g_sos_d: np.ndarray,
    prior_hca: np.ndarray,
    prior_vol: np.ndarray,
    n_teams: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute point-in-time schedule strength, empirical venue HCA & team volatility."""
    w_prior = float(config.PRIOR_GAMES_WEIGHT)
    w_hca = float(getattr(config, "PRIOR_HCA_GAMES_WEIGHT", 25.0))
    w_vol = float(getattr(config, "PRIOR_VOL_WEIGHT", 8.0))

    if end == 0:
        return (
            np.zeros(n_teams, dtype=float),
            np.clip(prior_hca, -4.0, 4.0),
            np.clip(prior_vol, 8.0, 22.0),
        )

    cnt_all = np.bincount(ti_sub, minlength=n_teams).astype(float)
    net_day = po - pd_
    opp_sos = np.bincount(ti_sub, weights=net_day[oi_sub], minlength=n_teams) / (w_prior + cnt_all)

    th_ti = ti_sub[is_true_home_sub]
    th_cnt = np.bincount(th_ti, minlength=n_teams).astype(float)
    g_net = g_sos_o - g_sos_d
    th_dev = g_net[is_true_home_sub] - net_day[th_ti]
    hca_res = np.clip(
        (w_hca * prior_hca + np.bincount(th_ti, weights=th_dev, minlength=n_teams)) / (w_hca + th_cnt),
        -4.0,
        4.0,
    )

    g_vol_obs = np.abs(g_net - net_day[ti_sub]) * 0.685 * math.sqrt(math.pi / 2.0)
    team_vol = np.clip(
        (w_vol * prior_vol + np.bincount(ti_sub, weights=g_vol_obs, minlength=n_teams)) / (w_vol + cnt_all),
        8.0,
        22.0,
    )
    return opp_sos, hca_res, team_vol


def compute_team_panel_with_sos(
    hist_df: pd.DataFrame,
    snapshot_before_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Run Point-in-Time HCA-Neutralized Iterative KenPom SOS + Context & Volatility."""
    panel = build_team_game_panel(hist_df)
    if panel.empty:
        return pd.DataFrame(), pd.DataFrame(), {
            "lg_ortg": config.DEFAULT_LEAGUE_ORTG,
            "lg_pace": config.DEFAULT_LEAGUE_PACE,
            "lg_ft_pct": DEFAULT_FT_PCT,
            "lg_fg3_pct": DEFAULT_FG3_PCT,
        }

    daily_lg = _compute_trailing_league_baselines(panel)
    lg_pre_cols = [
        "lg_ortg_pre",
        "lg_pace_pre",
        "lg_efg_pre",
        "lg_fg2_pre",
        "lg_fg3r_pre",
        "lg_tov_pre",
        "lg_oreb_pre",
        "lg_ftr_pre",
        "lg_stl_pre",
        "lg_pf_pre",
        "lg_ft_pct_pre",
        "lg_fg3_pct_pre",
    ]
    lg_pre_map = {
        str(r["game_date"]): {c: float(r[c]) for c in lg_pre_cols}
        for r in daily_lg[["game_date", *lg_pre_cols]].to_dict(orient="records")
    }

    eff_decay = float(config.PRIOR_SEASON_CARRYOVER_DECAY)
    ff_decay = float(config.FOUR_FACTOR_CARRYOVER_DECAY)
    hca_decay = float(getattr(config, "HCA_CARRYOVER_DECAY", 0.65))
    default_vol = float(getattr(config, "DEFAULT_TEAM_VOL", 13.5))
    fta_prior_w = float(config.PRIOR_FTA_WEIGHT)
    off_3pa_prior_w = float(config.PRIOR_OFF_FG3A_WEIGHT)
    def_3pa_prior_w = float(config.PRIOR_DEF_FG3A_WEIGHT)
    sos_half_life = float(getattr(config, "SOS_RECENCY_HALF_LIFE_DAYS", 0.0) or 0.0)
    luck_damp_w = float(getattr(config, "SOS_3PT_LUCK_DAMP_WEIGHT", 0.0) or 0.0)
    trans_o_pen = float(config.TRANSITION_DI_ORTG_PENALTY)
    trans_d_pen = float(config.TRANSITION_DI_DRTG_PENALTY)

    sp_sw = float(config.SPREAD_SEASON_WEIGHT)
    sp_r10 = float(config.SPREAD_RECENT10_WEIGHT)
    te_sw = float(config.TOTAL_EFF_SEASON_WEIGHT)
    te_r10 = float(config.TOTAL_EFF_RECENT10_WEIGHT)
    tp_sw = float(config.TOTAL_PACE_SEASON_WEIGHT)
    tp_r10 = float(config.TOTAL_PACE_RECENT10_WEIGHT)
    tp_r5 = float(config.TOTAL_PACE_RECENT5_WEIGHT)

    w10 = int(config.ROLLING_WINDOW_10)
    w5 = int(config.ROLLING_WINDOW_5)
    seasons = sorted(panel["season"].unique().tolist())

    prev_team_priors: dict[str, dict[str, float]] = {}
    prev_lg = {
        "ortg": float(config.DEFAULT_LEAGUE_ORTG),
        "pace": float(config.DEFAULT_LEAGUE_PACE),
        "efg": DEFAULT_EFG_PCT,
        "fg2": DEFAULT_FG2_PCT,
        "fg3r": DEFAULT_FG3A_RATE,
        "tov": DEFAULT_TOV_RATE,
        "oreb": DEFAULT_OREB_PCT,
        "ftr": DEFAULT_FTA_RATE,
        "stl": DEFAULT_STL_RATE,
        "pf": DEFAULT_PF_RATE,
        "ft_pct": DEFAULT_FT_PCT,
        "fg3_pct": DEFAULT_FG3_PCT,
    }

    sos_factor_specs = (
        ("efg", "efg_pct", "opp_efg_pct", "lg_efg_pre", 0.35, 0.68),
        ("fg2", "fg2_pct", "opp_fg2_pct", "lg_fg2_pre", 0.34, 0.68),
        ("fg3r", "fg3a_rate", "opp_fg3a_rate", "lg_fg3r_pre", 0.14, 0.62),
        ("tov", "tov_rate", "opp_tov_rate", "lg_tov_pre", 0.08, 0.30),
        ("oreb", "oreb_pct", "opp_oreb_pct", "lg_oreb_pre", 0.14, 0.46),
        ("ftr", "fta_rate", "opp_fta_rate", "lg_ftr_pre", 0.12, 0.58),
        ("stl", "stl_rate", "opp_stl_rate", "lg_stl_pre", 0.02, 0.22),
        ("pf", "pf_rate", "opp_pf_rate", "lg_pf_pre", 0.12, 0.42),
    )

    enriched_seasons: list[pd.DataFrame] = []
    latest_season_snapshots: dict[str, dict[str, Any]] = {}

    end_lg_o = float(config.DEFAULT_LEAGUE_ORTG)
    end_lg_p = float(config.DEFAULT_LEAGUE_PACE)

    for s_idx, season_yr in enumerate(seasons):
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

        sdf["day_int"] = (sdf["game_date_dt"] - _EPOCH_DATE).dt.days.astype(np.int32)
        g7_arr = np.zeros(len(sdf), dtype=float)
        day_ints_init = sdf["day_int"].to_numpy(dtype=np.int32)
        for idx_arr in grp.indices.values():
            g7_arr[idx_arr] = _count_prior_7d(day_ints_init[idx_arr])
        sdf["games_7d_pre"] = g7_arr

        sdf["lg_ortg_pre"] = sdf["game_date"].map(lambda d: lg_pre_map[d]["lg_ortg_pre"])
        sdf["lg_pace_pre"] = sdf["game_date"].map(lambda d: lg_pre_map[d]["lg_pace_pre"])
        sdf["lg_ft_pct_pre"] = sdf["game_date"].map(lambda d: lg_pre_map[d]["lg_ft_pct_pre"])
        sdf["lg_fg3_pct_pre"] = sdf["game_date"].map(lambda d: lg_pre_map[d]["lg_fg3_pct_pre"])

        if luck_damp_w > 0.0:
            delta_3m_for = sdf["fg3m"] - (sdf["fg3a"] * sdf["lg_fg3_pct_pre"])
            delta_3m_agn = sdf["opp_fg3m"] - (sdf["opp_fg3a"] * sdf["lg_fg3_pct_pre"])
            adj_pts_for = sdf["pts_for_sos"] - (luck_damp_w * 3.0 * delta_3m_for)
            adj_pts_agn = sdf["pts_against_sos"] - (luck_damp_w * 3.0 * delta_3m_agn)
        else:
            adj_pts_for = sdf["pts_for_sos"]
            adj_pts_agn = sdf["pts_against_sos"]

        sos_ortg_raw = 100.0 * (adj_pts_for / sdf["game_poss"])
        sos_drtg_raw = 100.0 * (adj_pts_agn / sdf["game_poss"])
        hca_sign = np.where(
            sdf["is_neutral"] == 1,
            0.0,
            np.where(sdf["is_home_listed"] == 1, -1.0, 1.0),
        )
        sdf["neut_ortg"] = sos_ortg_raw + (hca_sign * config.SOS_HCA_HALF_ORTG)
        sdf["neut_drtg"] = sos_drtg_raw - (hca_sign * config.SOS_HCA_HALF_ORTG)

        season_start_lg_ft = float(daily_lg.loc[daily_lg["season"] == season_yr, "lg_ft_pct_pre"].iloc[0])
        season_start_lg_3p = float(daily_lg.loc[daily_lg["season"] == season_yr, "lg_fg3_pct_pre"].iloc[0])

        # Cumulative Bayesian FT% & 3PT% (Offense & Heavy-Shrunk Defense)
        team_ft_prior = sdf["team_id"].map(
            lambda t: season_start_lg_ft if t not in prev_team_priors else (
                season_start_lg_ft + ff_decay * (prev_team_priors[t]["ft_pct_season"] - prev_lg["ft_pct"])
            )
        )
        cum_ftm = grp["ftm"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        cum_fta = grp["fta"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        sdf["ft_pct_pre"] = ((fta_prior_w * team_ft_prior + cum_ftm) / (fta_prior_w + cum_fta)).clip(0.55, 0.88)

        team_3p_prior = sdf["team_id"].map(
            lambda t: season_start_lg_3p if t not in prev_team_priors else (
                season_start_lg_3p + ff_decay * (prev_team_priors[t]["fg3_pct_season"] - prev_lg["fg3_pct"])
            )
        )
        cum_fg3m = grp["fg3m"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        cum_fg3a = grp["fg3a"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        sdf["fg3_pct_pre"] = ((off_3pa_prior_w * team_3p_prior + cum_fg3m) / (off_3pa_prior_w + cum_fg3a)).clip(0.24, 0.44)

        team_opp_3p_prior = sdf["team_id"].map(
            lambda t: season_start_lg_3p if t not in prev_team_priors else (
                season_start_lg_3p + ff_decay * (prev_team_priors[t]["opp_fg3_pct_season"] - prev_lg["fg3_pct"])
            )
        )
        cum_opp_fg3m = grp["opp_fg3m"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        cum_opp_fg3a = grp["opp_fg3a"].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
        sdf["opp_fg3_pct_pre"] = ((def_3pa_prior_w * team_opp_3p_prior + cum_opp_fg3m) / (def_3pa_prior_w + cum_opp_fg3a)).clip(0.24, 0.44)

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
        day_ints_all = sdf["day_int"].to_numpy(dtype=np.int32)
        is_true_home_all = ((sdf["is_home_listed"] == 1) & (sdf["is_neutral"] == 0)).to_numpy(dtype=bool)

        unique_days, day_bounds = np.unique(dates_all, return_index=True)

        start_lg = lg_pre_map[str(dates_all[0])]
        season_start_lg_o = start_lg["lg_ortg_pre"]
        season_start_lg_p = start_lg["lg_pace_pre"]

        # First-year transitioning D-II programs initialized conservatively below D-I mean
        default_o_val = season_start_lg_o - (trans_o_pen if s_idx > 0 else 0.0)
        default_d_val = season_start_lg_o + (trans_d_pen if s_idx > 0 else 0.0)

        prior_o = np.full(n_teams, default_o_val, dtype=float)
        prior_d = np.full(n_teams, default_d_val, dtype=float)
        prior_p = np.full(n_teams, season_start_lg_p, dtype=float)
        prior_hca = np.zeros(n_teams, dtype=float)
        prior_vol = np.full(n_teams, default_vol + (2.0 if s_idx > 0 else 0.0), dtype=float)

        ff_arrays: dict[str, dict[str, Any]] = {}
        for f_name, off_col, def_col, lg_key, lo, hi in sos_factor_specs:
            lg_s = start_lg[lg_key]
            off_def_shift = 0.0
            if s_idx > 0 and f_name in ("efg", "fg2"):
                off_def_shift = -0.025
            elif s_idx > 0 and f_name == "tov":
                off_def_shift = 0.015
            p_off = np.full(n_teams, lg_s + off_def_shift, dtype=float)
            p_def = np.full(n_teams, lg_s - off_def_shift, dtype=float)
            ff_arrays[f_name] = {
                "off_all": sdf[off_col].to_numpy(dtype=float),
                "def_all": sdf[def_col].to_numpy(dtype=float),
                "prior_off": p_off,
                "prior_def": p_def,
                "lg_key": lg_key,
                "lo": lo,
                "hi": hi,
                "anch_off": np.zeros(len(sdf), dtype=float),
                "anch_def": np.zeros(len(sdf), dtype=float),
                "tot_off": np.zeros(len(sdf), dtype=float),
                "tot_def": np.zeros(len(sdf), dtype=float),
            }

        for t, idx_t in t_to_idx.items():
            if t in prev_team_priors:
                pr = prev_team_priors[t]
                prior_o[idx_t] = season_start_lg_o + eff_decay * (pr["sos_ortg_season"] - prev_lg["ortg"])
                prior_d[idx_t] = season_start_lg_o + eff_decay * (pr["sos_drtg_season"] - prev_lg["ortg"])
                prior_p[idx_t] = season_start_lg_p + eff_decay * (pr["sos_pace_season"] - prev_lg["pace"])
                prior_hca[idx_t] = hca_decay * float(pr.get("hca_res_season", 0.0))
                prior_vol[idx_t] = default_vol + 0.35 * (float(pr.get("team_vol_season", default_vol)) - default_vol)
                for f_name, _, _, lg_key, _, _ in sos_factor_specs:
                    lg_s = start_lg[lg_key]
                    ff_arrays[f_name]["prior_off"][idx_t] = lg_s + ff_decay * (pr[f"{f_name}_season"] - prev_lg[f_name])
                    ff_arrays[f_name]["prior_def"][idx_t] = lg_s + ff_decay * (pr[f"opp_{f_name}_season"] - prev_lg[f_name])

        team_rows = [np.where(ti_all == t)[0] for t in range(n_teams)]
        team_dates = [dates_all[idxs] for idxs in team_rows]

        n_rows = len(sdf)
        sos_o_s_arr = np.zeros(n_rows, dtype=float)
        sos_d_s_arr = np.zeros(n_rows, dtype=float)
        sos_p_s_arr = np.zeros(n_rows, dtype=float)
        sos_o_10_arr = np.zeros(n_rows, dtype=float)
        sos_d_10_arr = np.zeros(n_rows, dtype=float)
        sos_p_10_arr = np.zeros(n_rows, dtype=float)
        sos_p_5_arr = np.zeros(n_rows, dtype=float)
        opp_sos_arr = np.zeros(n_rows, dtype=float)
        hca_res_arr = np.zeros(n_rows, dtype=float)
        team_vol_arr = np.zeros(n_rows, dtype=float)

        for d_idx, d_str in enumerate(unique_days):
            end = int(day_bounds[d_idx])
            d_end = int(day_bounds[d_idx + 1]) if d_idx + 1 < len(unique_days) else n_rows
            lg_day = lg_pre_map[str(d_str)]
            lg_o = lg_day["lg_ortg_pre"]
            cur_day_int = int(day_ints_all[end])

            if end > 0:
                if sos_half_life > 0.0:
                    age_days = np.maximum(1.0, (cur_day_int - day_ints_all[:end]).astype(float))
                    w_sub = np.exp(-age_days / sos_half_life)
                else:
                    w_sub = np.ones(end, dtype=float)
            else:
                w_sub = np.empty(0, dtype=float)

            po, pd_, pp, g_sos_o, g_sos_d, g_sos_p = _solve_sos_state(
                ti_all[:end], oi_all[:end], og_all[:end], dg_all[:end], pg_all[:end],
                w_sub, prior_o, prior_d, prior_p, lg_o, n_teams,
            )

            opp_sos_day, hca_res_day, team_vol_day = _compute_contextual_team_states(
                end,
                ti_all[:end],
                oi_all[:end],
                is_true_home_all[:end],
                po,
                pd_,
                g_sos_o,
                g_sos_d,
                prior_hca,
                prior_vol,
                n_teams,
            )

            ff_day_res: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            for f_name, f_cfg in ff_arrays.items():
                ff_day_res[f_name] = _solve_factor_sos_state(
                    ti_all[:end],
                    oi_all[:end],
                    f_cfg["off_all"][:end],
                    f_cfg["def_all"][:end],
                    w_sub,
                    f_cfg["prior_off"],
                    f_cfg["prior_def"],
                    lg_day[f_cfg["lg_key"]],
                    f_cfg["lo"],
                    f_cfg["hi"],
                    n_teams,
                )

            for r in range(end, d_end):
                t = int(ti_all[r])
                sos_o_s_arr[r] = po[t]
                sos_d_s_arr[r] = pd_[t]
                sos_p_s_arr[r] = pp[t]
                opp_sos_arr[r] = opp_sos_day[t]
                hca_res_arr[r] = hca_res_day[t]
                team_vol_arr[r] = team_vol_day[t]

                k_games = int(np.searchsorted(team_dates[t], d_str, side="left"))
                if k_games <= 0:
                    sos_o_10_arr[r] = po[t]
                    sos_d_10_arr[r] = pd_[t]
                    sos_p_10_arr[r] = pp[t]
                    sos_p_5_arr[r] = pp[t]
                    for f_name, f_cfg in ff_arrays.items():
                        p_off_t = ff_day_res[f_name][0][t]
                        p_def_t = ff_day_res[f_name][1][t]
                        f_cfg["anch_off"][r] = p_off_t
                        f_cfg["anch_def"][r] = p_def_t
                        f_cfg["tot_off"][r] = p_off_t
                        f_cfg["tot_def"][r] = p_def_t
                else:
                    idxs10 = team_rows[t][max(0, k_games - w10) : k_games]
                    k10 = min(k_games, w10)
                    o10 = (k10 * float(g_sos_o[idxs10].mean()) + (w10 - k10) * po[t]) / float(w10)
                    d10 = (k10 * float(g_sos_d[idxs10].mean()) + (w10 - k10) * pd_[t]) / float(w10)
                    p10 = (k10 * float(g_sos_p[idxs10].mean()) + (w10 - k10) * pp[t]) / float(w10)

                    idxs5 = idxs10[-w5:]
                    k5 = min(k_games, w5)
                    p5 = (k5 * float(g_sos_p[idxs5].mean()) + (w5 - k5) * p10) / float(w5)

                    sos_o_10_arr[r] = o10
                    sos_d_10_arr[r] = d10
                    sos_p_10_arr[r] = p10
                    sos_p_5_arr[r] = p5

                    for f_name, f_cfg in ff_arrays.items():
                        po_f, pd_f, g_off_f, g_def_f = ff_day_res[f_name]
                        f_s_o, f_s_d = po_f[t], pd_f[t]
                        f10_o = (k10 * float(g_off_f[idxs10].mean()) + (w10 - k10) * f_s_o) / float(w10)
                        f10_d = (k10 * float(g_def_f[idxs10].mean()) + (w10 - k10) * f_s_d) / float(w10)
                        f_cfg["anch_off"][r] = sp_sw * f_s_o + sp_r10 * f10_o
                        f_cfg["anch_def"][r] = sp_sw * f_s_d + sp_r10 * f10_d
                        f_cfg["tot_off"][r] = te_sw * f_s_o + te_r10 * f10_o
                        f_cfg["tot_def"][r] = te_sw * f_s_d + te_r10 * f10_d

        sdf["anch_ortg_pre"] = sp_sw * sos_o_s_arr + sp_r10 * sos_o_10_arr
        sdf["anch_drtg_pre"] = sp_sw * sos_d_s_arr + sp_r10 * sos_d_10_arr
        sdf["anch_pace_pre"] = sp_sw * sos_p_s_arr + sp_r10 * sos_p_10_arr
        sdf["opp_sos_pre"] = opp_sos_arr
        sdf["hca_res_pre"] = hca_res_arr
        sdf["team_vol_pre"] = team_vol_arr

        # Decoupled Totals: 70/30 efficiency (stable), 60/25/15 pace (responsive style)
        sdf["tot_ortg_pre"] = te_sw * sos_o_s_arr + te_r10 * sos_o_10_arr
        sdf["tot_drtg_pre"] = te_sw * sos_d_s_arr + te_r10 * sos_d_10_arr
        sdf["tot_pace_pre"] = tp_sw * sos_p_s_arr + tp_r10 * sos_p_10_arr + tp_r5 * sos_p_5_arr

        for f_name, f_cfg in ff_arrays.items():
            sdf[f"{f_name}_anch_pre"] = f_cfg["anch_off"]
            sdf[f"opp_{f_name}_anch_pre"] = f_cfg["anch_def"]
            sdf[f"{f_name}_tot_pre"] = f_cfg["tot_off"]
            sdf[f"opp_{f_name}_tot_pre"] = f_cfg["tot_def"]

        # Orthogonal Shooting-Luck Residuals (Observed SOS eFG - Shot-Quality Expected eFG)
        q_efg_anch = (1.0 - sdf["fg3r_anch_pre"]) * sdf["fg2_anch_pre"] + 1.5 * sdf["fg3r_anch_pre"] * sdf["fg3_pct_pre"]
        q_opp_efg_anch = (1.0 - sdf["opp_fg3r_anch_pre"]) * sdf["opp_fg2_anch_pre"] + 1.5 * sdf["opp_fg3r_anch_pre"] * sdf["opp_fg3_pct_pre"]
        sdf["efg_luck_anch_pre"] = sdf["efg_anch_pre"] - q_efg_anch
        sdf["opp_efg_luck_anch_pre"] = sdf["opp_efg_anch_pre"] - q_opp_efg_anch

        q_efg_tot = (1.0 - sdf["fg3r_tot_pre"]) * sdf["fg2_tot_pre"] + 1.5 * sdf["fg3r_tot_pre"] * sdf["fg3_pct_pre"]
        q_opp_efg_tot = (1.0 - sdf["opp_fg3r_tot_pre"]) * sdf["opp_fg2_tot_pre"] + 1.5 * sdf["opp_fg3r_tot_pre"] * sdf["opp_fg3_pct_pre"]
        sdf["efg_luck_tot_pre"] = sdf["efg_tot_pre"] - q_efg_tot
        sdf["opp_efg_luck_tot_pre"] = sdf["opp_efg_tot_pre"] - q_opp_efg_tot

        enriched_seasons.append(sdf)

        if snapshot_before_date and season_yr == seasons[-1]:
            snap_end = int(np.searchsorted(dates_all, snapshot_before_date, side="left"))
            ref_day_int = int((pd.Timestamp(snapshot_before_date[:10]) - _EPOCH_DATE).days)
        else:
            snap_end = n_rows
            ref_day_int = int(day_ints_all[snap_end - 1]) + 1 if snap_end > 0 else 0

        if snap_end > 0:
            max_snap_date = str(dates_all[snap_end - 1])
            lg_row_end = daily_lg.loc[daily_lg["game_date"] <= max_snap_date].iloc[-1]
            end_lg_o = float(lg_row_end["lg_ortg_post"])
            end_lg_p = float(lg_row_end["lg_pace_post"])
            end_lg_ff = {
                f_name: float(lg_row_end[f"lg_{f_name}_post"])
                for f_name in ff_arrays
            }
            end_lg_ff["ft_pct"] = float(lg_row_end["lg_ft_pct_post"])
            end_lg_ff["fg3_pct"] = float(lg_row_end["lg_fg3_pct_post"])

            if sos_half_life > 0.0:
                age_snap = np.maximum(1.0, (ref_day_int - day_ints_all[:snap_end]).astype(float))
                w_snap = np.exp(-age_snap / sos_half_life)
            else:
                w_snap = np.ones(snap_end, dtype=float)
        else:
            end_lg_o = season_start_lg_o
            end_lg_p = season_start_lg_p
            end_lg_ff = {
                f_name: start_lg[f"lg_{f_name}_pre"]
                for f_name in ff_arrays
            }
            end_lg_ff["ft_pct"] = season_start_lg_ft
            end_lg_ff["fg3_pct"] = season_start_lg_3p
            w_snap = np.empty(0, dtype=float)

        po_full, pd_full, pp_full, full_sos_o, full_sos_d, full_sos_p = _solve_sos_state(
            ti_all[:snap_end], oi_all[:snap_end], og_all[:snap_end], dg_all[:snap_end], pg_all[:snap_end],
            w_snap, prior_o, prior_d, prior_p, end_lg_o, n_teams,
        )

        opp_sos_full, hca_res_full, team_vol_full = _compute_contextual_team_states(
            snap_end,
            ti_all[:snap_end],
            oi_all[:snap_end],
            is_true_home_all[:snap_end],
            po_full,
            pd_full,
            full_sos_o,
            full_sos_d,
            prior_hca,
            prior_vol,
            n_teams,
        )

        ff_full_res: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for f_name, f_cfg in ff_arrays.items():
            ff_full_res[f_name] = _solve_factor_sos_state(
                ti_all[:snap_end],
                oi_all[:snap_end],
                f_cfg["off_all"][:snap_end],
                f_cfg["def_all"][:snap_end],
                w_snap,
                f_cfg["prior_off"],
                f_cfg["prior_def"],
                end_lg_ff[f_name],
                f_cfg["lo"],
                f_cfg["hi"],
                n_teams,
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

            o10 = _arr_tail_blend(full_sos_o, s_ortg, w10)
            d10 = _arr_tail_blend(full_sos_d, s_drtg, w10)
            p10 = _arr_tail_blend(full_sos_p, s_pace, w10)
            p5 = _arr_tail_blend(full_sos_p, p10, w5)

            prior_ft_s = season_start_lg_ft if tid not in prev_team_priors else (
                season_start_lg_ft + ff_decay * (prev_team_priors[tid]["ft_pct_season"] - prev_lg["ft_pct"])
            )
            ft_pct_snap = float(
                np.clip(
                    (fta_prior_w * prior_ft_s + float(tgrp["ftm"].sum())) / (fta_prior_w + float(tgrp["fta"].sum())),
                    0.55,
                    0.88,
                )
            )

            prior_3p_s = season_start_lg_3p if tid not in prev_team_priors else (
                season_start_lg_3p + ff_decay * (prev_team_priors[tid]["fg3_pct_season"] - prev_lg["fg3_pct"])
            )
            fg3_pct_snap = float(
                np.clip(
                    (off_3pa_prior_w * prior_3p_s + float(tgrp["fg3m"].sum())) / (off_3pa_prior_w + float(tgrp["fg3a"].sum())),
                    0.24,
                    0.44,
                )
            )

            prior_opp_3p_s = season_start_lg_3p if tid not in prev_team_priors else (
                season_start_lg_3p + ff_decay * (prev_team_priors[tid]["opp_fg3_pct_season"] - prev_lg["fg3_pct"])
            )
            opp_fg3_pct_snap = float(
                np.clip(
                    (def_3pa_prior_w * prior_opp_3p_s + float(tgrp["opp_fg3m"].sum())) / (def_3pa_prior_w + float(tgrp["opp_fg3a"].sum())),
                    0.24,
                    0.44,
                )
            )

            snap: dict[str, Any] = {
                "team_id": tid,
                "season": season_yr,
                "games_played": n_tot,
                "last_game_date": str(tgrp["game_date"].iloc[-1]),
                "recent_game_dates": tgrp["game_date"].tail(8).tolist(),
                "sos_ortg_season": s_ortg,
                "sos_drtg_season": s_drtg,
                "sos_pace_season": s_pace,
                "anch_ortg": sp_sw * s_ortg + sp_r10 * o10,
                "anch_drtg": sp_sw * s_drtg + sp_r10 * d10,
                "anch_pace": sp_sw * s_pace + sp_r10 * p10,
                "opp_sos": float(opp_sos_full[t_idx]),
                "hca_res": float(hca_res_full[t_idx]),
                "hca_res_season": float(hca_res_full[t_idx]),
                "team_vol": float(team_vol_full[t_idx]),
                "team_vol_season": float(team_vol_full[t_idx]),
                "tot_ortg": te_sw * s_ortg + te_r10 * o10,
                "tot_drtg": te_sw * s_drtg + te_r10 * d10,
                "tot_pace": tp_sw * s_pace + tp_r10 * p10 + tp_r5 * p5,
                "ft_pct_season": ft_pct_snap,
                "ft_pct": ft_pct_snap,
                "fg3_pct_season": fg3_pct_snap,
                "opp_fg3_pct_season": opp_fg3_pct_snap,
            }

            for f_name in ff_arrays:
                po_f, pd_f, g_off_f, g_def_f = ff_full_res[f_name]
                f_so = float(po_f[t_idx])
                f_sd = float(pd_f[t_idx])
                f_10o = _arr_tail_blend(g_off_f, f_so, w10)
                f_10d = _arr_tail_blend(g_def_f, f_sd, w10)
                snap[f"{f_name}_season"] = f_so
                snap[f"opp_{f_name}_season"] = f_sd
                snap[f"{f_name}_anch"] = sp_sw * f_so + sp_r10 * f_10o
                snap[f"opp_{f_name}_anch"] = sp_sw * f_sd + sp_r10 * f_10d
                snap[f"{f_name}_tot"] = te_sw * f_so + te_r10 * f_10o
                snap[f"opp_{f_name}_tot"] = te_sw * f_sd + te_r10 * f_10d

            q_efg_a = (1.0 - snap["fg3r_anch"]) * snap["fg2_anch"] + 1.5 * snap["fg3r_anch"] * fg3_pct_snap
            q_opp_a = (1.0 - snap["opp_fg3r_anch"]) * snap["opp_fg2_anch"] + 1.5 * snap["opp_fg3r_anch"] * opp_fg3_pct_snap
            snap["efg_luck_anch"] = snap["efg_anch"] - q_efg_a
            snap["opp_efg_luck_anch"] = snap["opp_efg_anch"] - q_opp_a

            q_efg_t = (1.0 - snap["fg3r_tot"]) * snap["fg2_tot"] + 1.5 * snap["fg3r_tot"] * fg3_pct_snap
            q_opp_t = (1.0 - snap["opp_fg3r_tot"]) * snap["opp_fg2_tot"] + 1.5 * snap["opp_fg3r_tot"] * opp_fg3_pct_snap
            snap["efg_luck_tot"] = snap["efg_tot"] - q_efg_t
            snap["opp_efg_luck_tot"] = snap["opp_efg_tot"] - q_opp_t

            season_end_priors[tid] = snap
            latest_season_snapshots[tid] = snap

        prev_team_priors = season_end_priors
        prev_lg = {
            "ortg": end_lg_o,
            "pace": end_lg_p,
            **end_lg_ff,
        }

    panel_out = pd.concat(enriched_seasons, ignore_index=True)
    snapshots_df = pd.DataFrame(list(latest_season_snapshots.values()))
    league_meta = {
        "lg_ortg": float(end_lg_o),
        "lg_pace": float(end_lg_p),
        "lg_ft_pct": float(prev_lg["ft_pct"]),
        "lg_fg3_pct": float(prev_lg["fg3_pct"]),
        "latest_season": int(seasons[-1]),
    }
    return panel_out, snapshots_df, league_meta


def _assemble_matchup_row(
    home_feats: dict[str, Any],
    away_feats: dict[str, Any],
    is_neutral: bool,
    lg_ortg: float,
    lg_pace: float,
    h_gp: int,
    a_gp: int,
) -> dict[str, Any]:
    """Assemble strictly anti-symmetric Margin & era-relative invariant Totals features."""
    is_home_court = 0.0 if is_neutral else 1.0
    exp_anch_pace = 0.5 * (float(home_feats["anch_pace"]) + float(away_feats["anch_pace"]))
    tot_exp_pace = 0.5 * (float(home_feats["tot_pace"]) + float(away_feats["tot_pace"]))
    tot_pace_spread = abs(float(home_feats["tot_pace"]) - float(away_feats["tot_pace"]))
    lg_safe = max(80.0, float(lg_ortg))
    lg_pace_safe = max(50.0, float(lg_pace))

    h_kp = ((float(home_feats["anch_ortg"]) * float(away_feats["anch_drtg"])) / lg_safe / 100.0) * exp_anch_pace
    a_kp = ((float(away_feats["anch_ortg"]) * float(home_feats["anch_drtg"])) / lg_safe / 100.0) * exp_anch_pace
    kenpom_margin = h_kp - a_kp

    tot_kp = (
        (
            (float(home_feats["tot_ortg"]) * float(away_feats["tot_drtg"]))
            + (float(away_feats["tot_ortg"]) * float(home_feats["tot_drtg"]))
        )
        / (100.0 * lg_safe)
    ) * tot_exp_pace

    maturity = min(float(min(h_gp, a_gp)), 15.0) / 15.0
    opp_sos_diff = float(home_feats["opp_sos"]) - float(away_feats["opp_sos"])
    lg_tot_base = 2.0 * (lg_safe / 100.0) * lg_pace_safe
    tot_kp_dev = tot_kp - lg_tot_base
    tot_pace_dev = tot_exp_pace - lg_pace_safe
    est_true_margin = kenpom_margin + 3.0 * is_home_court

    return {
        "lg_tot_base": lg_tot_base,
        "tot_exp_pace": tot_exp_pace,
        "team_vol_mean": 0.5 * (float(home_feats["team_vol"]) + float(away_feats["team_vol"])),
        "kenpom_margin": kenpom_margin,
        "maturity_x_kenpom": maturity * kenpom_margin,
        "anch_ortg_diff": float(home_feats["anch_ortg"]) - float(away_feats["anch_ortg"]),
        "anch_drtg_diff": float(home_feats["anch_drtg"]) - float(away_feats["anch_drtg"]),
        "opp_sos_diff": opp_sos_diff,
        "early_unc_x_sos_diff": (1.0 - maturity) * opp_sos_diff,
        "home_venue_hca_bonus": is_home_court * float(home_feats["hca_res"]),
        "efg_diff": float(home_feats["efg_anch"]) - float(away_feats["efg_anch"]),
        "opp_efg_diff": float(home_feats["opp_efg_anch"]) - float(away_feats["opp_efg_anch"]),
        "efg_luck_diff": float(home_feats["efg_luck_anch"]) - float(away_feats["efg_luck_anch"]),
        "opp_efg_luck_diff": float(home_feats["opp_efg_luck_anch"]) - float(away_feats["opp_efg_luck_anch"]),
        "tov_diff": float(home_feats["tov_anch"]) - float(away_feats["tov_anch"]),
        "opp_tov_diff": float(home_feats["opp_tov_anch"]) - float(away_feats["opp_tov_anch"]),
        "stl_diff": float(home_feats["stl_anch"]) - float(away_feats["stl_anch"]),
        "oreb_diff": float(home_feats["oreb_anch"]) - float(away_feats["oreb_anch"]),
        "ftr_diff": float(home_feats["ftr_anch"]) - float(away_feats["ftr_anch"]),
        "ft_pct_diff": float(home_feats["ft_pct"]) - float(away_feats["ft_pct"]),
        "is_home_court": is_home_court,
        "rest_diff": float(home_feats["rest_days"]) - float(away_feats["rest_days"]),
        "b2b_diff": float(home_feats["is_b2b"]) - float(away_feats["is_b2b"]),
        "fatigue_7d_diff": float(home_feats["games_7d"]) - float(away_feats["games_7d"]),
        "tot_kp_dev": tot_kp_dev,
        "maturity_x_tot_dev": maturity * tot_kp_dev,
        "tot_pace_dev": tot_pace_dev,
        "tot_pace_spread": tot_pace_spread,
        "maturity_x_pace_dev": maturity * tot_pace_dev,
        "tot_ortg_dev": 0.5 * (float(home_feats["tot_ortg"]) + float(away_feats["tot_ortg"])) - lg_safe,
        "tot_drtg_dev": 0.5 * (float(home_feats["tot_drtg"]) + float(away_feats["tot_drtg"])) - lg_safe,
        "abs_est_margin": abs(est_true_margin),
        "close_game_intensity": float(np.exp(-((est_true_margin / 8.0) ** 2))),
        "tot_efg_mean": 0.5 * (float(home_feats["efg_tot"]) + float(away_feats["efg_tot"])),
        "tot_opp_efg_mean": 0.5 * (float(home_feats["opp_efg_tot"]) + float(away_feats["opp_efg_tot"])),
        "tot_efg_luck_mean": 0.5 * (float(home_feats["efg_luck_tot"]) + float(away_feats["efg_luck_tot"])),
        "tot_opp_efg_luck_mean": 0.5 * (float(home_feats["opp_efg_luck_tot"]) + float(away_feats["opp_efg_luck_tot"])),
        "tot_fg3a_rate_mean": 0.5 * (float(home_feats["fg3r_tot"]) + float(away_feats["fg3r_tot"])),
        "tot_opp_fg3r_mean": 0.5 * (float(home_feats["opp_fg3r_tot"]) + float(away_feats["opp_fg3r_tot"])),
        "tot_fta_rate_mean": 0.5 * (float(home_feats["ftr_tot"]) + float(away_feats["ftr_tot"])),
        "tot_pf_rate_mean": 0.5 * (float(home_feats["pf_tot"]) + float(away_feats["pf_tot"])),
        "tot_tov_rate_mean": 0.5 * (float(home_feats["tov_tot"]) + float(away_feats["tov_tot"])),
        "tot_stl_rate_mean": 0.5 * (float(home_feats["stl_tot"]) + float(away_feats["stl_tot"])),
        "tot_oreb_pct_mean": 0.5 * (float(home_feats["oreb_tot"]) + float(away_feats["oreb_tot"])),
        "tot_ft_pct_mean": 0.5 * (float(home_feats["ft_pct"]) + float(away_feats["ft_pct"])),
        "tot_b2b_sum": float(home_feats["is_b2b"]) + float(away_feats["is_b2b"]),
        "tot_fatigue_7d_sum": float(home_feats["games_7d"]) + float(away_feats["games_7d"]),
        "sample_maturity": maturity,
    }


def build_historical_matchup_frame(
    hist_df: pd.DataFrame,
    panel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly pre-game historical game-level feature dataset."""
    if panel is None:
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
        "opp_sos_pre": "opp_sos",
        "hca_res_pre": "hca_res",
        "team_vol_pre": "team_vol",
        "tot_ortg_pre": "tot_ortg",
        "tot_drtg_pre": "tot_drtg",
        "tot_pace_pre": "tot_pace",
        "efg_anch_pre": "efg_anch",
        "opp_efg_anch_pre": "opp_efg_anch",
        "efg_luck_anch_pre": "efg_luck_anch",
        "opp_efg_luck_anch_pre": "opp_efg_luck_anch",
        "tov_anch_pre": "tov_anch",
        "opp_tov_anch_pre": "opp_tov_anch",
        "stl_anch_pre": "stl_anch",
        "oreb_anch_pre": "oreb_anch",
        "ftr_anch_pre": "ftr_anch",
        "efg_tot_pre": "efg_tot",
        "opp_efg_tot_pre": "opp_efg_tot",
        "efg_luck_tot_pre": "efg_luck_tot",
        "opp_efg_luck_tot_pre": "opp_efg_luck_tot",
        "fg3r_tot_pre": "fg3r_tot",
        "opp_fg3r_tot_pre": "opp_fg3r_tot",
        "ftr_tot_pre": "ftr_tot",
        "pf_tot_pre": "pf_tot",
        "tov_tot_pre": "tov_tot",
        "stl_tot_pre": "stl_tot",
        "oreb_tot_pre": "oreb_tot",
        "ft_pct_pre": "ft_pct",
        "rest_days_pre": "rest_days",
        "is_b2b_pre": "is_b2b",
        "games_7d_pre": "games_7d",
    }

    h_sub = home_p[
        ["game_id", "season", "game_date", "tipoff_utc", "team_id", "opp_id", "is_neutral", "team_min", "lg_ortg_pre", "lg_pace_pre", "pts_for", "pts_against", *rename_cols.keys()]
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
    lg_safe = merged["lg_ortg_pre"].clip(lower=80.0)
    lg_pace_safe = merged["lg_pace_pre"].clip(lower=50.0)
    h_kp = ((merged["h_anch_ortg"] * merged["a_anch_drtg"]) / lg_safe / 100.0) * exp_anch_pace
    a_kp = ((merged["a_anch_ortg"] * merged["h_anch_drtg"]) / lg_safe / 100.0) * exp_anch_pace

    merged["kenpom_margin"] = h_kp - a_kp
    merged["sample_maturity"] = np.minimum(np.minimum(merged["h_n_prev"], merged["a_n_prev"]).astype(float), 15.0) / 15.0
    merged["maturity_x_kenpom"] = merged["sample_maturity"] * merged["kenpom_margin"]
    merged["anch_ortg_diff"] = merged["h_anch_ortg"] - merged["a_anch_ortg"]
    merged["anch_drtg_diff"] = merged["h_anch_drtg"] - merged["a_anch_drtg"]
    merged["opp_sos_diff"] = merged["h_opp_sos"] - merged["a_opp_sos"]
    merged["early_unc_x_sos_diff"] = (1.0 - merged["sample_maturity"]) * merged["opp_sos_diff"]
    merged["home_venue_hca_bonus"] = merged["is_home_court"] * merged["h_hca_res"]
    merged["team_vol_mean"] = 0.5 * (merged["h_team_vol"] + merged["a_team_vol"])
    merged["efg_diff"] = merged["h_efg_anch"] - merged["a_efg_anch"]
    merged["opp_efg_diff"] = merged["h_opp_efg_anch"] - merged["a_opp_efg_anch"]
    merged["efg_luck_diff"] = merged["h_efg_luck_anch"] - merged["a_efg_luck_anch"]
    merged["opp_efg_luck_diff"] = merged["h_opp_efg_luck_anch"] - merged["a_opp_efg_luck_anch"]
    merged["tov_diff"] = merged["h_tov_anch"] - merged["a_tov_anch"]
    merged["opp_tov_diff"] = merged["h_opp_tov_anch"] - merged["a_opp_tov_anch"]
    merged["stl_diff"] = merged["h_stl_anch"] - merged["a_stl_anch"]
    merged["oreb_diff"] = merged["h_oreb_anch"] - merged["a_oreb_anch"]
    merged["ftr_diff"] = merged["h_ftr_anch"] - merged["a_ftr_anch"]
    merged["ft_pct_diff"] = merged["h_ft_pct"] - merged["a_ft_pct"]
    merged["rest_diff"] = merged["h_rest_days"] - merged["a_rest_days"]
    merged["b2b_diff"] = merged["h_is_b2b"] - merged["a_is_b2b"]
    merged["fatigue_7d_diff"] = merged["h_games_7d"] - merged["a_games_7d"]

    merged["tot_exp_pace"] = 0.5 * (merged["h_tot_pace"] + merged["a_tot_pace"])
    merged["tot_pace_spread"] = np.abs(merged["h_tot_pace"] - merged["a_tot_pace"])
    tot_kp = (
        ((merged["h_tot_ortg"] * merged["a_tot_drtg"]) + (merged["a_tot_ortg"] * merged["h_tot_drtg"]))
        / (100.0 * lg_safe)
    ) * merged["tot_exp_pace"]
    lg_tot_base = 2.0 * (lg_safe / 100.0) * lg_pace_safe
    merged["lg_tot_base"] = lg_tot_base
    merged["tot_kp_dev"] = tot_kp - lg_tot_base
    merged["tot_pace_dev"] = merged["tot_exp_pace"] - lg_pace_safe
    merged["maturity_x_tot_dev"] = merged["sample_maturity"] * merged["tot_kp_dev"]
    merged["maturity_x_pace_dev"] = merged["sample_maturity"] * merged["tot_pace_dev"]

    merged["tot_ortg_dev"] = 0.5 * (merged["h_tot_ortg"] + merged["a_tot_ortg"]) - lg_safe
    merged["tot_drtg_dev"] = 0.5 * (merged["h_tot_drtg"] + merged["a_tot_drtg"]) - lg_safe
    est_true_margin = merged["kenpom_margin"] + 3.0 * merged["is_home_court"]
    merged["abs_est_margin"] = np.abs(est_true_margin)
    merged["close_game_intensity"] = np.exp(-((est_true_margin / 8.0) ** 2))

    merged["tot_efg_mean"] = 0.5 * (merged["h_efg_tot"] + merged["a_efg_tot"])
    merged["tot_opp_efg_mean"] = 0.5 * (merged["h_opp_efg_tot"] + merged["a_opp_efg_tot"])
    merged["tot_efg_luck_mean"] = 0.5 * (merged["h_efg_luck_tot"] + merged["a_efg_luck_tot"])
    merged["tot_opp_efg_luck_mean"] = 0.5 * (merged["h_opp_efg_luck_tot"] + merged["a_opp_efg_luck_tot"])
    merged["tot_fg3a_rate_mean"] = 0.5 * (merged["h_fg3r_tot"] + merged["a_fg3r_tot"])
    merged["tot_opp_fg3r_mean"] = 0.5 * (merged["h_opp_fg3r_tot"] + merged["a_opp_fg3r_tot"])
    merged["tot_fta_rate_mean"] = 0.5 * (merged["h_ftr_tot"] + merged["a_ftr_tot"])
    merged["tot_pf_rate_mean"] = 0.5 * (merged["h_pf_tot"] + merged["a_pf_tot"])
    merged["tot_tov_rate_mean"] = 0.5 * (merged["h_tov_tot"] + merged["a_tov_tot"])
    merged["tot_stl_rate_mean"] = 0.5 * (merged["h_stl_tot"] + merged["a_stl_tot"])
    merged["tot_oreb_pct_mean"] = 0.5 * (merged["h_oreb_tot"] + merged["a_oreb_tot"])
    merged["tot_ft_pct_mean"] = 0.5 * (merged["h_ft_pct"] + merged["a_ft_pct"])
    merged["tot_b2b_sum"] = merged["h_is_b2b"] + merged["a_is_b2b"]
    merged["tot_fatigue_7d_sum"] = merged["h_games_7d"] + merged["a_games_7d"]

    merged["home_n_prev"] = merged["h_n_prev"].astype(int)
    merged["away_n_prev"] = merged["a_n_prev"].astype(int)
    merged["target_total_pts"] = merged["target_home_pts"] + merged["target_away_pts"]
    game_min = merged["team_min"].astype(float).clip(lower=200.0) / 5.0
    merged["target_reg_total_pts"] = 40.0 * (merged["target_total_pts"] / game_min)
    merged["target_reg_total_rel"] = merged["target_reg_total_pts"] - lg_tot_base
    merged["target_home_margin"] = merged["target_home_pts"] - merged["target_away_pts"]

    keep_cols = list(
        dict.fromkeys(
            [
                "game_id",
                "season",
                "game_date",
                "tipoff_utc",
                "home_team_id",
                "away_team_id",
                "is_neutral",
                "home_n_prev",
                "away_n_prev",
                "lg_tot_base",
                "tot_exp_pace",
                "team_vol_mean",
                "target_home_pts",
                "target_away_pts",
                "target_total_pts",
                "target_reg_total_pts",
                "target_reg_total_rel",
                "target_home_margin",
                *MARGIN_FEATURE_COLS,
                *TOTAL_FEATURE_COLS,
            ]
        )
    )
    return (
        merged[keep_cols]
        .sort_values(["game_date", "tipoff_utc", "game_id"])
        .reset_index(drop=True)
    )


def build_slate_features(
    hist_df: pd.DataFrame,
    slate_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build live prediction features strictly < slate_date with single SOS computation."""
    if slate_df.empty:
        return pd.DataFrame()

    slate_date = str(slate_df["game_date"].min())
    panel, snapshots_df, league_meta = compute_team_panel_with_sos(
        hist_df, snapshot_before_date=slate_date
    )
    hist_matchups = build_historical_matchup_frame(hist_df, panel=panel)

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
    lg_ft_pct = float(league_meta.get("lg_ft_pct", DEFAULT_FT_PCT))
    lg_fg3_pct = float(league_meta.get("lg_fg3_pct", DEFAULT_FG3_PCT))
    current_season = int(league_meta.get("latest_season", max(config.SEASONS.keys())))
    eff_decay = float(config.PRIOR_SEASON_CARRYOVER_DECAY)
    ff_decay = float(config.FOUR_FACTOR_CARRYOVER_DECAY)
    hca_decay = float(getattr(config, "HCA_CARRYOVER_DECAY", 0.65))
    default_vol = float(getattr(config, "DEFAULT_TEAM_VOL", 13.5))
    trans_o_pen = float(config.TRANSITION_DI_ORTG_PENALTY)
    trans_d_pen = float(config.TRANSITION_DI_DRTG_PENALTY)

    def _get_live_team_feats(tid: str, game_date_str: str) -> tuple[dict[str, Any], int]:
        g_dt = date.fromisoformat(str(game_date_str)[:10])
        if tid in snap_map:
            s = snap_map[tid]
            if int(s["season"]) == current_season:
                last_dt = date.fromisoformat(s["last_game_date"])
                delta_days = (g_dt - last_dt).days
                rest_days = float(min(14, max(1, delta_days)))
                is_b2b = 1.0 if delta_days <= 1 else 0.0
                recent_dates = s.get("recent_game_dates") or []
                games_7d = float(
                    sum(1 for d in recent_dates if 1 <= (g_dt - date.fromisoformat(str(d)[:10])).days <= 7)
                )
                return {**s, "rest_days": rest_days, "is_b2b": is_b2b, "games_7d": games_7d}, int(s["games_played"])

            adj_o = lg_ortg + eff_decay * (float(s["sos_ortg_season"]) - lg_ortg)
            adj_d = lg_ortg + eff_decay * (float(s["sos_drtg_season"]) - lg_ortg)
            adj_p = lg_pace + eff_decay * (float(s["sos_pace_season"]) - lg_pace)
            adj_efg = DEFAULT_EFG_PCT + ff_decay * (float(s.get("efg_season", DEFAULT_EFG_PCT)) - DEFAULT_EFG_PCT)
            adj_opp_efg = DEFAULT_EFG_PCT + ff_decay * (float(s.get("opp_efg_season", DEFAULT_EFG_PCT)) - DEFAULT_EFG_PCT)
            adj_fg2 = DEFAULT_FG2_PCT + ff_decay * (float(s.get("fg2_season", DEFAULT_FG2_PCT)) - DEFAULT_FG2_PCT)
            adj_opp_fg2 = DEFAULT_FG2_PCT + ff_decay * (float(s.get("opp_fg2_season", DEFAULT_FG2_PCT)) - DEFAULT_FG2_PCT)
            adj_fg3r = DEFAULT_FG3A_RATE + ff_decay * (float(s.get("fg3r_season", DEFAULT_FG3A_RATE)) - DEFAULT_FG3A_RATE)
            adj_opp_fg3r = DEFAULT_FG3A_RATE + ff_decay * (float(s.get("opp_fg3r_season", DEFAULT_FG3A_RATE)) - DEFAULT_FG3A_RATE)
            adj_tov = DEFAULT_TOV_RATE + ff_decay * (float(s.get("tov_season", DEFAULT_TOV_RATE)) - DEFAULT_TOV_RATE)
            adj_opp_tov = DEFAULT_TOV_RATE + ff_decay * (float(s.get("opp_tov_season", DEFAULT_TOV_RATE)) - DEFAULT_TOV_RATE)
            adj_oreb = DEFAULT_OREB_PCT + ff_decay * (float(s.get("oreb_season", DEFAULT_OREB_PCT)) - DEFAULT_OREB_PCT)
            adj_ftr = DEFAULT_FTA_RATE + ff_decay * (float(s.get("ftr_season", DEFAULT_FTA_RATE)) - DEFAULT_FTA_RATE)
            adj_stl = DEFAULT_STL_RATE + ff_decay * (float(s.get("stl_season", DEFAULT_STL_RATE)) - DEFAULT_STL_RATE)
            adj_pf = DEFAULT_PF_RATE + ff_decay * (float(s.get("pf_season", DEFAULT_PF_RATE)) - DEFAULT_PF_RATE)
            adj_ft = lg_ft_pct + ff_decay * (float(s.get("ft_pct_season", lg_ft_pct)) - lg_ft_pct)
            adj_3p = lg_fg3_pct + ff_decay * (float(s.get("fg3_pct_season", lg_fg3_pct)) - lg_fg3_pct)
            adj_opp_3p = lg_fg3_pct + ff_decay * (float(s.get("opp_fg3_pct_season", lg_fg3_pct)) - lg_fg3_pct)
            q_efg = (1.0 - adj_fg3r) * adj_fg2 + 1.5 * adj_fg3r * adj_3p
            q_opp_efg = (1.0 - adj_opp_fg3r) * adj_opp_fg2 + 1.5 * adj_opp_fg3r * adj_opp_3p
            return {
                "anch_ortg": adj_o,
                "anch_drtg": adj_d,
                "anch_pace": adj_p,
                "opp_sos": 0.0,
                "hca_res": hca_decay * float(s.get("hca_res_season", 0.0)),
                "team_vol": default_vol + 0.35 * (float(s.get("team_vol_season", default_vol)) - default_vol),
                "tot_ortg": adj_o,
                "tot_drtg": adj_d,
                "tot_pace": adj_p,
                "efg_anch": adj_efg,
                "opp_efg_anch": adj_opp_efg,
                "efg_luck_anch": adj_efg - q_efg,
                "opp_efg_luck_anch": adj_opp_efg - q_opp_efg,
                "tov_anch": adj_tov,
                "opp_tov_anch": adj_opp_tov,
                "stl_anch": adj_stl,
                "oreb_anch": adj_oreb,
                "ftr_anch": adj_ftr,
                "efg_tot": adj_efg,
                "opp_efg_tot": adj_opp_efg,
                "efg_luck_tot": adj_efg - q_efg,
                "opp_efg_luck_tot": adj_opp_efg - q_opp_efg,
                "fg3r_tot": adj_fg3r,
                "opp_fg3r_tot": adj_opp_fg3r,
                "ftr_tot": adj_ftr,
                "pf_tot": adj_pf,
                "tov_tot": adj_tov,
                "stl_tot": adj_stl,
                "oreb_tot": adj_oreb,
                "ft_pct": adj_ft,
                "rest_days": 7.0,
                "is_b2b": 0.0,
                "games_7d": 0.0,
            }, 0

        # Zero D-I history: conservative transitioning D-II baseline
        t_efg = DEFAULT_EFG_PCT - 0.025
        t_opp_efg = DEFAULT_EFG_PCT + 0.025
        t_fg2 = DEFAULT_FG2_PCT - 0.025
        t_opp_fg2 = DEFAULT_FG2_PCT + 0.025
        t_tov = DEFAULT_TOV_RATE + 0.015
        t_opp_tov = DEFAULT_TOV_RATE - 0.015
        q_efg_t = (1.0 - DEFAULT_FG3A_RATE) * t_fg2 + 1.5 * DEFAULT_FG3A_RATE * lg_fg3_pct
        q_opp_efg_t = (1.0 - DEFAULT_FG3A_RATE) * t_opp_fg2 + 1.5 * DEFAULT_FG3A_RATE * lg_fg3_pct
        return {
            "anch_ortg": lg_ortg - trans_o_pen,
            "anch_drtg": lg_ortg + trans_d_pen,
            "anch_pace": lg_pace,
            "opp_sos": 0.0,
            "hca_res": 0.0,
            "team_vol": default_vol + 2.0,
            "tot_ortg": lg_ortg - trans_o_pen,
            "tot_drtg": lg_ortg + trans_d_pen,
            "tot_pace": lg_pace,
            "efg_anch": t_efg,
            "opp_efg_anch": t_opp_efg,
            "efg_luck_anch": t_efg - q_efg_t,
            "opp_efg_luck_anch": t_opp_efg - q_opp_efg_t,
            "tov_anch": t_tov,
            "opp_tov_anch": t_opp_tov,
            "stl_anch": DEFAULT_STL_RATE,
            "oreb_anch": DEFAULT_OREB_PCT,
            "ftr_anch": DEFAULT_FTA_RATE,
            "efg_tot": t_efg,
            "opp_efg_tot": t_opp_efg,
            "efg_luck_tot": t_efg - q_efg_t,
            "opp_efg_luck_tot": t_opp_efg - q_opp_efg_t,
            "fg3r_tot": DEFAULT_FG3A_RATE,
            "opp_fg3r_tot": DEFAULT_FG3A_RATE,
            "ftr_tot": DEFAULT_FTA_RATE,
            "pf_tot": DEFAULT_PF_RATE,
            "tov_tot": t_tov,
            "stl_tot": DEFAULT_STL_RATE,
            "oreb_tot": DEFAULT_OREB_PCT,
            "ft_pct": lg_ft_pct,
            "rest_days": 7.0,
            "is_b2b": 0.0,
            "games_7d": 0.0,
        }, 0

    feature_rows: list[dict[str, Any]] = []
    copy_cols = (
        set(MARGIN_FEATURE_COLS)
        | set(TOTAL_FEATURE_COLS)
        | {"lg_tot_base", "tot_exp_pace", "team_vol_mean"}
    )
    for row in slate_df.to_dict(orient="records"):
        gid = str(row["game_id"])
        if gid in hist_by_gid:
            h_row = hist_by_gid[gid]
            feats = {col: h_row[col] for col in copy_cols}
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
            lg_pace=lg_pace,
            h_gp=h_gp,
            a_gp=a_gp,
        )
        feats["game_id"] = gid
        feats["home_games_played"] = h_gp
        feats["away_games_played"] = a_gp
        feature_rows.append(feats)

    feat_df = pd.DataFrame(feature_rows)
    return slate_df.merge(feat_df, on="game_id", how="left")
```

### File: `models.py`
```python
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
```
