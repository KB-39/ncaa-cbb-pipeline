"""Zero-leakage probability calibration & sportsbook/Kalshi/Polymarket historical backtester."""

from __future__ import annotations

import argparse
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import RidgeCV
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error
from sklearn.preprocessing import StandardScaler

import config
from data_fetcher import (
    build_espn_session,
    extract_odds_from_list,
    fetch_json,
    get_central_now_str,
    safe_float,
)
from exchange_client import (
    _kalshi_get,
    _parse_kalshi_event_date,
    _pick_price,
    build_di_team_matcher,
    compute_binary_kelly_units,
    enrich_kalshi_pretip_prices,
    enrich_polymarket_pretip_prices,
    evaluate_binary_contract_ev,
    exchange_fee_for_venue,
    fetch_kalshi_cbb_markets,
    fetch_polymarket_cbb_markets,
    match_team_id_in_text,
    match_two_teams_in_title,
)
from features import (
    MARGIN_FEATURE_COLS,
    TOTAL_FEATURE_COLS,
    build_historical_matchup_frame,
    compute_sigma_features,
)
from models import (
    _RIDGE_ALPHAS,
    _build_regime_pure_folds,
    _compute_recency_weights,
    _fit_sigma_model,
    compute_ot_prob,
    mixture_over_prob,
    predict_sigma_from_meta,
)
from predict import (
    _TOTAL_COVER_PRECISION_WEIGHT,
    _fair_market_margin_from_spread,
    american_to_implied_prob,
    american_to_profit_per_unit,
    power_devig_probs,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

HIST_ODDS_CACHE_FILE = config.DATA_DIR / "historical_odds_cache.parquet"
EXCHANGE_ODDS_CACHE_FILE = config.DATA_DIR / "exchange_odds_cache.parquet"
BACKTEST_REPORT_FILE = config.REPORTS_DIR / "backtest_report.md"

ESPN_CORE_ODDS_TMPL = (
    "https://sports.core.api.espn.com/v2/sports/basketball/"
    "leagues/mens-college-basketball/events/{gid}/competitions/{gid}/odds"
)

_NON_FULLGAME_TT_RE = re.compile(
    r"\b(1st half|2nd half|first half|second half|1h|2h|half|quarter|1q|2q|3q|4q)\b",
    re.IGNORECASE,
)


def team_mixture_over_prob(
    line: np.ndarray | float,
    mu_team_reg: np.ndarray | float,
    sigma_team_reg: np.ndarray | float,
    p_ot: np.ndarray | float,
) -> np.ndarray:
    """Two-component Regulation + half-OT mixture P(Team Score > line)."""
    team_ot_pts = 0.5 * float(getattr(config, "OT_AVG_ADDED_PTS", 16.5))
    team_ot_extra_sig = 4.25
    l_arr = np.asarray(line, dtype=float)
    mu = np.asarray(mu_team_reg, dtype=float)
    sig_r = np.maximum(1.0, np.asarray(sigma_team_reg, dtype=float))
    sig_ot = np.sqrt(sig_r ** 2 + team_ot_extra_sig ** 2)
    pot = np.asarray(p_ot, dtype=float)
    p_over_reg = 1.0 - norm.cdf((l_arr - mu) / sig_r)
    p_over_ot = 1.0 - norm.cdf((l_arr - (mu + team_ot_pts)) / sig_ot)
    return np.clip((1.0 - pot) * p_over_reg + pot * p_over_ot, 0.01, 0.99)


# ==============================================================================
# 1. STRICTLY OUT-OF-SAMPLE WALK-FORWARD PREDICTIONS (INCLUDING OOS SIGMA)
# ==============================================================================
def generate_strict_oos_frame(hist_df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate row-by-row strictly out-of-sample predictions across all CV folds,
    including out-of-fold 6-feature heteroscedastic sigmas & Cov(T_reg, Margin).
    """
    matchups = build_historical_matchup_frame(hist_df)
    if matchups.empty:
        raise ValueError("Historical matchup dataset is empty.")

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

    folds = _build_regime_pure_folds(train_df)
    ot_pts = float(getattr(config, "OT_AVG_ADDED_PTS", 16.5))

    prior_x_sig: list[np.ndarray] = []
    prior_m_resid: list[np.ndarray] = []
    prior_t_resid: list[np.ndarray] = []

    oos_parts: list[pd.DataFrame] = []
    for f_idx, regime_lbl, f_start, f_end in folds:
        f_tr = train_df[train_df["game_date"] < f_start]
        f_val = train_df[(train_df["game_date"] >= f_start) & (train_df["game_date"] <= f_end)].copy()
        if len(f_tr) < 150 or len(f_val) == 0:
            continue

        sw = _compute_recency_weights(f_tr["game_date"])
        X_tr_m, y_tr_m = f_tr[MARGIN_FEATURE_COLS].to_numpy(float), f_tr["target_home_margin"].to_numpy(float)
        X_val_m, y_val_m = f_val[MARGIN_FEATURE_COLS].to_numpy(float), f_val["target_home_margin"].to_numpy(float)

        X_tr_t, y_tr_t_rel = f_tr[TOTAL_FEATURE_COLS].to_numpy(float), f_tr["target_reg_total_rel"].to_numpy(float)
        X_val_t = f_val[TOTAL_FEATURE_COLS].to_numpy(float)
        lg_base_val = f_val["lg_tot_base"].to_numpy(float)
        y_val_t_reg = f_val["target_reg_total_pts"].to_numpy(float)

        scaler_m = StandardScaler(with_mean=False).fit(X_tr_m, sample_weight=sw)
        ridge_m = RidgeCV(alphas=_RIDGE_ALPHAS, fit_intercept=False).fit(
            scaler_m.transform(X_tr_m), y_tr_m, sample_weight=sw
        )
        pm = ridge_m.predict(scaler_m.transform(X_val_m))

        scaler_t = StandardScaler(with_mean=True).fit(X_tr_t, sample_weight=sw)
        ridge_t = RidgeCV(alphas=_RIDGE_ALPHAS, fit_intercept=True).fit(
            scaler_t.transform(X_tr_t), y_tr_t_rel, sample_weight=sw
        )
        pt_reg = lg_base_val + ridge_t.predict(scaler_t.transform(X_val_t))
        p_ot = compute_ot_prob(pm)
        pt_final = pt_reg + p_ot * ot_pts

        x_sig_val = compute_sigma_features(f_val)
        if prior_x_sig:
            X_sig_hist = np.vstack(prior_x_sig)
            p_m_arr = np.concatenate(prior_m_resid)
            p_t_arr = np.concatenate(prior_t_resid)
            sp_sig_meta = _fit_sigma_model(X_sig_hist, p_m_arr, lo=9.0, hi=15.5)
            tot_sig_meta = _fit_sigma_model(X_sig_hist, p_t_arr, lo=11.5, hi=19.5)
            eff_sp_std = predict_sigma_from_meta(x_sig_val, sp_sig_meta, config.DEFAULT_SPREAD_SIGMA, 9.0, 15.5)
            eff_tot_std = predict_sigma_from_meta(x_sig_val, tot_sig_meta, config.DEFAULT_TOTAL_SIGMA, 11.5, 19.5)
            cov_tm = float(np.cov(p_t_arr, p_m_arr, ddof=1)[0, 1]) if len(p_m_arr) >= 50 else 0.0
        else:
            eff_sp_std = np.full(len(f_val), float(config.DEFAULT_SPREAD_SIGMA), dtype=float)
            eff_tot_std = np.full(len(f_val), float(config.DEFAULT_TOTAL_SIGMA), dtype=float)
            cov_tm = 0.0

        prior_x_sig.append(x_sig_val)
        prior_m_resid.append(y_val_m - pm)
        prior_t_resid.append(y_val_t_reg - pt_reg)

        var_h_tt = np.clip(0.25 * (eff_tot_std ** 2 + eff_sp_std ** 2 + 2.0 * cov_tm), 49.0, 225.0)
        var_a_tt = np.clip(0.25 * (eff_tot_std ** 2 + eff_sp_std ** 2 - 2.0 * cov_tm), 49.0, 225.0)

        f_val["fold"] = f_idx
        f_val["regime"] = regime_lbl
        f_val["proj_home_margin"] = pm
        f_val["proj_reg_total"] = pt_reg
        f_val["proj_total_pts"] = pt_final
        f_val["proj_home_reg"] = 0.5 * (pt_reg + pm)
        f_val["proj_away_reg"] = 0.5 * (pt_reg - pm)
        f_val["proj_home_pts"] = f_val["proj_home_reg"] + 0.5 * p_ot * ot_pts
        f_val["proj_away_pts"] = f_val["proj_away_reg"] + 0.5 * p_ot * ot_pts
        f_val["p_ot"] = p_ot
        f_val["eff_spread_std"] = eff_sp_std
        f_val["eff_total_std"] = eff_tot_std
        f_val["eff_home_tt_std"] = np.sqrt(var_h_tt)
        f_val["eff_away_tt_std"] = np.sqrt(var_a_tt)
        f_val["cov_tm_prior"] = cov_tm
        f_val["pred_home_win_prob"] = np.clip(norm.cdf(pm / eff_sp_std), 0.01, 0.99)
        oos_parts.append(f_val)

    return pd.concat(oos_parts, ignore_index=True)


# ==============================================================================
# 2. SECTION A: PROBABILITY & HETEROSCEDASTIC SIGMA CALIBRATION AUDIT
# ==============================================================================
def compute_calibration_audit(oos_df: pd.DataFrame) -> dict[str, Any]:
    """Verify win-prob reliability, 6-feature sigma Z-scores, and OT-Mixture totals."""
    non_tie = oos_df[oos_df["target_home_margin"] != 0.0].copy()
    p_fav = np.where(
        non_tie["pred_home_win_prob"] >= 0.5,
        non_tie["pred_home_win_prob"],
        1.0 - non_tie["pred_home_win_prob"],
    )
    fav_won = np.where(
        non_tie["pred_home_win_prob"] >= 0.5,
        non_tie["target_home_margin"] > 0.0,
        non_tie["target_home_margin"] < 0.0,
    ).astype(float)

    bins = [(0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 1.01)]
    rel_rows: list[dict[str, Any]] = []
    for lo, hi in bins:
        mask = (p_fav >= lo) & (p_fav < hi)
        if not mask.any():
            continue
        mean_p = float(np.mean(p_fav[mask]))
        emp_w = float(np.mean(fav_won[mask]))
        rel_rows.append(
            {
                "bucket": f"{int(lo * 100)}–{min(99, int(hi * 100))}%",
                "n": int(mask.sum()),
                "pred_pct": round(mean_p * 100.0, 2),
                "actual_pct": round(emp_w * 100.0, 2),
                "gap_pct": round((emp_w - mean_p) * 100.0, 2),
            }
        )

    m_res = oos_df["target_home_margin"].to_numpy(float) - oos_df["proj_home_margin"].to_numpy(float)
    sp_sig = oos_df["eff_spread_std"].to_numpy(float)
    t_res = oos_df["target_reg_total_pts"].to_numpy(float) - oos_df["proj_reg_total"].to_numpy(float)
    tot_sig = oos_df["eff_total_std"].to_numpy(float)

    q_sp = np.quantile(sp_sig, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    q_tot = np.quantile(tot_sig, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    z_rows: list[dict[str, Any]] = []
    for lbl, idx_t in (("Low Vol", 0), ("Mid Vol", 1), ("High Vol", 2)):
        m_mask = (sp_sig >= q_sp[idx_t]) & (sp_sig <= q_sp[idx_t + 1] + (1e-6 if idx_t == 2 else -1e-9))
        t_mask = (tot_sig >= q_tot[idx_t]) & (tot_sig <= q_tot[idx_t + 1] + (1e-6 if idx_t == 2 else -1e-9))
        if int(m_mask.sum()) < 2 or int(t_mask.sum()) < 2:
            continue
        z_rows.append(
            {
                "tier": lbl,
                "n": int(m_mask.sum()),
                "sp_pred_sig": round(float(np.mean(sp_sig[m_mask])), 2),
                "sp_emp_std": round(float(np.std(m_res[m_mask], ddof=1)), 2),
                "sp_z_std": round(float(np.std(m_res[m_mask] / sp_sig[m_mask], ddof=1)), 3),
                "tot_pred_sig": round(float(np.mean(tot_sig[t_mask])), 2),
                "tot_emp_std": round(float(np.std(t_res[t_mask], ddof=1)), 2),
                "tot_z_std": round(float(np.std(t_res[t_mask] / tot_sig[t_mask], ddof=1)), 3),
            }
        )

    abs_m = np.abs(oos_df["proj_home_margin"].to_numpy(float))
    y_tot = oos_df["target_total_pts"].to_numpy(float)
    p_tot = oos_df["proj_total_pts"].to_numpy(float)
    p_over_at_proj = mixture_over_prob(p_tot, oos_df["proj_reg_total"], tot_sig, oos_df["p_ot"])
    tot_rows: list[dict[str, Any]] = []
    for lbl, lo_m, hi_m in (("Close (<5 pt)", 0.0, 5.0), ("Medium (5–15 pt)", 5.0, 15.0), ("Blowout (>15 pt)", 15.0, 99.0)):
        mk = (abs_m >= lo_m) & (abs_m < hi_m)
        if not mk.any():
            continue
        tot_rows.append(
            {
                "bucket": lbl,
                "n": int(mk.sum()),
                "pred_mean": round(float(np.mean(p_tot[mk])), 2),
                "actual_mean": round(float(np.mean(y_tot[mk])), 2),
                "bias": round(float(np.mean(y_tot[mk] - p_tot[mk])), 2),
                "pred_over_proj_pct": round(float(np.mean(p_over_at_proj[mk])) * 100.0, 1),
                "actual_over_proj_pct": round(float(np.mean(y_tot[mk] > p_tot[mk])) * 100.0, 1),
            }
        )

    return {
        "n_oos": int(len(oos_df)),
        "spread_mae": round(float(mean_absolute_error(oos_df["target_home_margin"], oos_df["proj_home_margin"])), 2),
        "total_mae": round(float(mean_absolute_error(y_tot, p_tot)), 2),
        "log_loss": round(float(log_loss((non_tie["target_home_margin"] > 0).astype(int), non_tie["pred_home_win_prob"], labels=[0, 1])), 4),
        "brier": round(float(brier_score_loss((non_tie["target_home_margin"] > 0).astype(int), non_tie["pred_home_win_prob"])), 4),
        "reliability": rel_rows,
        "sigma_z": z_rows,
        "totals_closeness": tot_rows,
    }


# ==============================================================================
# 3. HISTORICAL ESPN CORE V2 ODDS FETCHER & CACHE
# ==============================================================================
def fetch_historical_espn_odds(
    oos_df: pd.DataFrame,
    max_games: int = 1500,
) -> pd.DataFrame:
    """Fetch & cache real historical closing odds from ESPN Core v2 + summary fallback."""
    config.ensure_directories()
    if HIST_ODDS_CACHE_FILE.exists():
        cache_df = pd.read_parquet(HIST_ODDS_CACHE_FILE)
        cache_df["game_id"] = cache_df["game_id"].astype(str)
    else:
        cache_df = pd.DataFrame(columns=["game_id", "odds_found"])

    cached_gids = set(cache_df["game_id"].tolist())
    uncached = oos_df[~oos_df["game_id"].astype(str).isin(cached_gids)].copy()

    if len(uncached) > max_games and max_games > 0:
        step = max(1, len(uncached) // max_games)
        uncached = uncached.iloc[::step].head(max_games).copy()

    target_gids = uncached["game_id"].astype(str).tolist()
    if not target_gids:
        return cache_df

    logger.info("Fetching real historical odds for %d OOS games via ESPN Core v2...", len(target_gids))
    session = build_espn_session()

    def _pull_odds(gid: str) -> dict[str, Any]:
        core = fetch_json(session, ESPN_CORE_ODDS_TMPL.format(gid=gid))
        items = (core or {}).get("items") or []
        inline_items = [it for it in items if isinstance(it, dict) and ("provider" in it or "spread" in it or "pointSpread" in it)]
        parsed = extract_odds_from_list(inline_items)
        if parsed.get("book_spread") is None and parsed.get("book_total") is None:
            summ = fetch_json(session, config.ESPN_SUMMARY_URL, params={"event": gid})
            pc = extract_odds_from_list((summ or {}).get("pickcenter"))
            if pc.get("book_spread") is not None or pc.get("book_total") is not None:
                parsed = pc
        found = bool(parsed.get("book_spread") is not None or parsed.get("book_total") is not None)
        return {"game_id": gid, "odds_found": found, **parsed}

    new_rows: list[dict[str, Any]] = []
    try:
        with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
            futures = [pool.submit(_pull_odds, gid) for gid in target_gids]
            for fut in as_completed(futures):
                try:
                    new_rows.append(fut.result())
                except Exception:
                    pass
    finally:
        session.close()

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        cache_df = pd.concat([cache_df, new_df], ignore_index=True) if not cache_df.empty else new_df
        cache_df = cache_df.drop_duplicates(subset=["game_id"], keep="last").reset_index(drop=True)
        cache_df.to_parquet(HIST_ODDS_CACHE_FILE, index=False)
        n_found = int(new_df["odds_found"].sum())
        logger.info("Cached +%d historical odds rows (%d/%d with lines).", len(new_df), n_found, len(new_df))

    return cache_df


# ==============================================================================
# 4. SPORTSBOOK & KALSHI / POLYMARKET FEE-ADJUSTED REPLAY ENGINE
# ==============================================================================
def _summarize_bets(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"n": 0, "record": "0W–0L (0P)", "win_pct": "—", "units": "+0.00u", "roi": "—"}
    w = sum(1 for r in records if r["result"] == "WIN")
    l = sum(1 for r in records if r["result"] == "LOSS")
    p = sum(1 for r in records if r["result"] == "PUSH")
    decided = w + l
    units = sum(float(r["units"]) for r in records)
    risked = sum(float(r.get("risk", 1.0)) for r in records if r["result"] in ("WIN", "LOSS"))
    win_pct = f"{(w / decided) * 100.0:.1f}%" if decided > 0 else "—"
    roi = f"{(units / risked) * 100.0:+.1f}%" if risked > 0 else "—"
    return {
        "n": len(records),
        "record": f"{w}W–{l}L ({p}P)",
        "win_pct": win_pct,
        "units": f"{units:+.2f}u",
        "roi": roi,
    }


def replay_sportsbook_and_exchange_sim(merged_df: pd.DataFrame) -> dict[str, Any]:
    """
    Replay 5.2-production Spread, OT-Mixture Total, and Probit ML rules against
    real book lines, plus venue-accurate Kalshi & Polymarket US contract simulation.
    """
    trust_scale = max(1.0, float(getattr(config, "SPREAD_CONCAVE_SCALE", 7.5)))
    spread_prec_w = float(getattr(config, "SPREAD_PRECISION_WEIGHT", 0.48))
    ot_pts = float(getattr(config, "OT_AVG_ADDED_PTS", 16.5))
    ml_post_w = float(getattr(config, "ML_POSTERIOR_WEIGHT", 0.22))
    ml_min_gap = float(getattr(config, "ML_MIN_SPREAD_GAP", 4.3))
    ml_max_dog = int(getattr(config, "ML_MAX_DOG_ODDS", 300))

    sp_sweet, sp_all, sp_shadow_excl = [], [], []
    sp_buckets: dict[str, list[dict[str, Any]]] = {
        "3.5–4.3": [], "4.3–5.5": [], "5.5–6.5": [], "6.5–7.4 (Shadow)": []
    }
    tot_plays, ml_plays = [], []
    regime_sp: dict[str, list[dict[str, Any]]] = {}

    ex_sim: dict[str, list[dict[str, Any]]] = {
        "Poly US Maker (0% fee, Spread >=3.5%)": [],
        "Kalshi Maker (0.0175x, Spread >=3.5%)": [],
        "Kalshi Taker (0.07x, Spread >=3.5%)": [],
        "Poly US App Taker (0.11x, Spread >=3.5%)": [],
        "Poly US Maker (0% fee, ML Sweet Spot)": [],
        "Kalshi Maker (0.0175x, ML Sweet Spot)": [],
        "Kalshi Taker (0.07x, ML Sweet Spot)": [],
        "Poly US App Taker (0.11x, ML Sweet Spot)": [],
    }

    for r in merged_df.to_dict(orient="records"):
        act_m = float(r["target_home_pts"]) - float(r["target_away_pts"])
        act_t = float(r["target_home_pts"]) + float(r["target_away_pts"])
        p_m = float(r["proj_home_margin"])
        p_t = float(r["proj_total_pts"])
        mu_reg = float(r["proj_reg_total"])
        p_ot = float(r["p_ot"])
        sp_std = float(r["eff_spread_std"])
        tot_std = float(r["eff_total_std"])
        regime = str(r.get("regime") or "Active")

        b_sp = r.get("book_spread")
        b_tot = r.get("book_total")
        h_sj = r.get("home_spread_juice")
        a_sj = r.get("away_spread_juice")
        o_j = r.get("over_juice")
        u_j = r.get("under_juice")
        h_ml = r.get("home_ml")
        a_ml = r.get("away_ml")

        min_sp_edge = max(config.SPREAD_EDGE_THRESHOLD, config.SPREAD_EDGE_SIGMA_MULT * sp_std)
        min_tot_edge = max(config.TOTAL_EDGE_THRESHOLD, config.TOTAL_EDGE_SIGMA_MULT * tot_std)

        picked_sp_side = "PASS"
        if b_sp is not None and not pd.isna(b_sp):
            b_sp = float(b_sp)
            h_cov = p_m + b_sp
            edge = round(abs(h_cov), 2)
            cand_side = "HOME" if h_cov > 0 else "AWAY"
            cand_juice = (h_sj if cand_side == "HOME" else a_sj)
            cand_juice = float(cand_juice) if cand_juice is not None and not pd.isna(cand_juice) and abs(float(cand_juice)) >= 100 else float(config.DEFAULT_JUICE)

            if abs(b_sp) <= 16.5 and edge <= 7.4:
                eff_e = trust_scale * float(np.tanh(edge / trust_scale))
                cov_p = float(np.clip(norm.cdf((spread_prec_w * eff_e) / sp_std), 0.01, 0.99))
                imp_p = american_to_implied_prob(cand_juice) or 0.5238
                edge_pct = (cov_p - imp_p) * 100.0

                cov_marg = (act_m + b_sp) if cand_side == "HOME" else (-act_m - b_sp)
                res = "WIN" if cov_marg > 0 else ("LOSS" if cov_marg < 0 else "PUSH")
                u = american_to_profit_per_unit(cand_juice) if res == "WIN" else (-1.0 if res == "LOSS" else 0.0)
                bet_rec = {"result": res, "units": u, "risk": 1.0}

                is_active_cap = (abs(b_sp) <= config.MAX_ACTIVE_BOOK_SPREAD) and (edge <= config.SPREAD_MAX_SANE_EDGE)

                if edge_pct >= config.MIN_SPREAD_EDGE_PCT:
                    if 3.5 <= edge < min_sp_edge and is_active_cap:
                        sp_buckets["3.5–4.3"].append(bet_rec)
                    elif edge >= min_sp_edge and not is_active_cap:
                        sp_shadow_excl.append(bet_rec)
                        if edge > config.SPREAD_MAX_SANE_EDGE:
                            sp_buckets["6.5–7.4 (Shadow)"].append(bet_rec)
                    elif edge >= min_sp_edge and is_active_cap:
                        picked_sp_side = cand_side
                        sp_all.append(bet_rec)
                        regime_sp.setdefault(regime, []).append(bet_rec)
                        if edge <= config.SWEET_SPOT_EDGE_MAX and abs(b_sp) <= config.SWEET_SPOT_MAX_BOOK_SPREAD:
                            sp_sweet.append(bet_rec)
                        if edge < 5.5:
                            sp_buckets["4.3–5.5"].append(bet_rec)
                        else:
                            sp_buckets["5.5–6.5"].append(bet_rec)

                        if res != "PUSH":
                            bin_win = 1.0 if res == "WIN" else 0.0
                            for lbl, px, venue, mode in (
                                ("Poly US Maker (0% fee, Spread >=3.5%)", 0.50, "polymarket us", "maker"),
                                ("Kalshi Maker (0.0175x, Spread >=3.5%)", 0.50, "kalshi", "maker"),
                                ("Kalshi Taker (0.07x, Spread >=3.5%)", 0.51, "kalshi", "taker"),
                                ("Poly US App Taker (0.11x, Spread >=3.5%)", 0.51, "polymarket us", "taker"),
                            ):
                                fee = exchange_fee_for_venue(venue, px, mode)
                                ev_info = evaluate_binary_contract_ev(cov_p, px, fee)
                                if ev_info["edge_pct"] >= 3.5:
                                    pnl = (1.0 - ev_info["cost"]) if bin_win > 0 else -ev_info["cost"]
                                    ex_sim[lbl].append({"result": res, "units": pnl, "risk": ev_info["cost"]})

        if b_tot is not None and not pd.isna(b_tot):
            b_tot = float(b_tot)
            t_diff = p_t - b_tot
            abs_td = round(abs(t_diff), 2)
            if min_tot_edge <= abs_td <= config.TOTAL_MAX_SANE_EDGE:
                book_reg_eq = b_tot - (p_ot * ot_pts)
                mu_post = (1.0 - _TOTAL_COVER_PRECISION_WEIGHT) * book_reg_eq + _TOTAL_COVER_PRECISION_WEIGHT * mu_reg
                p_over = float(mixture_over_prob(b_tot, mu_post, tot_std, p_ot))
                cand_t = "OVER" if t_diff > 0 else "UNDER"
                cov_p = p_over if cand_t == "OVER" else (1.0 - p_over)
                tj = (o_j if cand_t == "OVER" else u_j)
                tj = float(tj) if tj is not None and not pd.isna(tj) and abs(float(tj)) >= 100 else float(config.DEFAULT_JUICE)
                imp_t = american_to_implied_prob(tj) or 0.5238
                if (cov_p - imp_t) * 100.0 >= config.MIN_TOTAL_EDGE_PCT:
                    td = (act_t - b_tot) if cand_t == "OVER" else (b_tot - act_t)
                    res = "WIN" if td > 0 else ("LOSS" if td < 0 else "PUSH")
                    u = american_to_profit_per_unit(tj) if res == "WIN" else (-1.0 if res == "LOSS" else 0.0)
                    tot_plays.append({"result": res, "units": u, "risk": 1.0})

        if (
            h_ml is not None and a_ml is not None
            and not pd.isna(h_ml) and not pd.isna(a_ml)
            and abs(float(h_ml)) >= 100 and abs(float(a_ml)) >= 100
            and b_sp is not None and not pd.isna(b_sp)
            and abs(float(b_sp)) <= config.MAX_ACTIVE_BOOK_SPREAD
            and act_m != 0.0
        ):
            imp_h = american_to_implied_prob(h_ml)
            imp_a = american_to_implied_prob(a_ml)
            if imp_h and imp_a:
                nv_h, nv_a = power_devig_probs(imp_h, imp_a)
                fair_m = _fair_market_margin_from_spread(
                    float(b_sp),
                    int(h_sj) if h_sj is not None and not pd.isna(h_sj) else None,
                    int(a_sj) if a_sj is not None and not pd.isna(a_sj) else None,
                    sp_std,
                )
                disagree = p_m - fair_m
                eff_gap = round(abs(disagree), 2)
                if max(min_sp_edge, ml_min_gap) <= eff_gap <= config.SPREAD_MAX_SANE_EDGE:
                    z_post = float(norm.ppf(np.clip(nv_h, 0.01, 0.99))) + ml_post_w * (disagree / sp_std)
                    bh = float(np.clip(norm.cdf(z_post), 0.01, 0.99))
                    ba = 1.0 - bh
                    for side_l, ml_o, imp_v, bp, nv in (("HOME", int(h_ml), imp_h, bh, nv_h), ("AWAY", int(a_ml), imp_a, ba, nv_a)):
                        if ml_o < config.ML_MAX_CHALK_ODDS or ml_o > ml_max_dog or bp < config.ML_MIN_WIN_PROB:
                            continue
                        won = (act_m > 0.0) if side_l == "HOME" else (act_m < 0.0)
                        res = "WIN" if won else "LOSS"

                        if picked_sp_side != side_l and (bp - imp_v) >= config.ML_EDGE_THRESHOLD:
                            u = american_to_profit_per_unit(ml_o) if won else -1.0
                            ml_plays.append({"result": res, "units": u, "risk": 1.0})

                        for lbl, venue, mode, slip in (
                            ("Poly US Maker (0% fee, ML Sweet Spot)", "polymarket us", "maker", 0.0),
                            ("Kalshi Maker (0.0175x, ML Sweet Spot)", "kalshi", "maker", 0.0),
                            ("Kalshi Taker (0.07x, ML Sweet Spot)", "kalshi", "taker", 0.01),
                            ("Poly US App Taker (0.11x, ML Sweet Spot)", "polymarket us", "taker", 0.01),
                        ):
                            px = float(np.clip(nv + slip, 0.04, 0.96))
                            fee = exchange_fee_for_venue(venue, px, mode)
                            ev_info = evaluate_binary_contract_ev(bp, px, fee)
                            if ev_info["edge_pct"] >= 2.5:
                                pnl = (1.0 - ev_info["cost"]) if won else -ev_info["cost"]
                                ex_sim[lbl].append({"result": res, "units": pnl, "risk": ev_info["cost"]})
                        break

    return {
        "sweet_spot": _summarize_bets(sp_sweet),
        "all_spreads": _summarize_bets(sp_all),
        "shadow_excluded": _summarize_bets(sp_shadow_excl),
        "totals": _summarize_bets(tot_plays),
        "moneylines": _summarize_bets(ml_plays),
        "spread_buckets": {k: _summarize_bets(v) for k, v in sp_buckets.items()},
        "regime_spreads": {k: _summarize_bets(v) for k, v in regime_sp.items()},
        "exchange_sim": {k: _summarize_bets(v) for k, v in ex_sim.items()},
    }


# ==============================================================================
# 5. SETTLED KALSHI & POLYMARKET CONTRACT REPLAY (DEAD-ZONE GATED & FEE-EXACT)
# ==============================================================================
def replay_settled_exchange_contracts(
    oos_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    book_odds_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Fetch settled Kalshi & Polymarket contracts and evaluate strictly pre-tip EV
    using sportsbook-anchored posteriors, Dead-Zone Disagreement Gate, OT-Mixture CDF,
    and exact venue fees.
    """
    di_teams = None
    if config.DI_TEAMS_FILE.exists():
        with open(config.DI_TEAMS_FILE, "r", encoding="utf-8") as fh:
            di_teams = json.load(fh)

    kalshi_settled = fetch_kalshi_cbb_markets(status="settled", max_pages_per_series=5, di_teams=di_teams)
    poly_settled = fetch_polymarket_cbb_markets(closed=True, di_teams=di_teams, fetch_us_bbo=False)

    tipoff_lookup: dict[tuple[str, str, str], str] = {}
    for r in hist_df[["game_date", "home_team_id", "away_team_id", "tipoff_utc"]].to_dict(orient="records"):
        tipoff_lookup[(str(r["game_date"])[:10], str(r["home_team_id"]), str(r["away_team_id"]))] = str(r["tipoff_utc"])

    if kalshi_settled:
        kalshi_settled = enrich_kalshi_pretip_prices(kalshi_settled, tipoff_lookup, max_requests=400)
    if poly_settled:
        poly_settled = enrich_polymarket_pretip_prices(poly_settled, tipoff_lookup, max_requests=250)

    all_contracts = kalshi_settled + poly_settled
    if all_contracts:
        try:
            ex_df = pd.DataFrame(all_contracts)
            if "settled_yes" in ex_df.columns:
                ex_df["settled_yes"] = ex_df["settled_yes"].astype("boolean")
            if "line" in ex_df.columns:
                ex_df["line"] = pd.to_numeric(ex_df["line"], errors="coerce")
            for str_col in ("clob_token_id", "contract_side", "target_team_id"):
                if str_col in ex_df.columns:
                    ex_df[str_col] = ex_df[str_col].fillna("").astype(str)
            ex_df.to_parquet(EXCHANGE_ODDS_CACHE_FILE, index=False)
        except Exception as exc:
            logger.warning("Could not write exchange cache parquet (%s); continuing.", exc)

    book_by_gid: dict[str, dict[str, Any]] = {}
    if book_odds_df is not None and not book_odds_df.empty:
        for r in book_odds_df.drop_duplicates("game_id").to_dict(orient="records"):
            book_by_gid[str(r["game_id"])] = r

    oos_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in oos_df.to_dict(orient="records"):
        gd = str(r["game_date"])[:10]
        h_id, a_id = str(r["home_team_id"]), str(r["away_team_id"])
        key = (gd, min(h_id, a_id), max(h_id, a_id))
        oos_lookup[key] = r

    matched_pretip = 0
    maker_cands: list[dict[str, Any]] = []
    taker_cands: list[dict[str, Any]] = []

    ml_post_w = float(getattr(config, "ML_POSTERIOR_WEIGHT", 0.22))
    trust_scale = max(1.0, float(getattr(config, "SPREAD_CONCAVE_SCALE", 7.5)))
    spread_prec_w = float(getattr(config, "SPREAD_PRECISION_WEIGHT", 0.48))
    ot_pts = float(getattr(config, "OT_AVG_ADDED_PTS", 16.5))

    for c in all_contracts:
        if c.get("settled_yes") is None:
            continue
        t1, t2 = str(c["team1_id"]), str(c["team2_id"])
        gd = str(c["event_date"])[:10]
        game = oos_lookup.get((gd, min(t1, t2), max(t1, t2)))
        if game is None:
            continue

        mid_px = safe_float(c.get("yes_mid"))
        bid_px = safe_float(c.get("yes_bid"))
        ask_px = safe_float(c.get("yes_ask"))
        is_verified_pretip = bool(c.get("pretip_verified", False))
        if not is_verified_pretip or mid_px is None or not (0.04 <= mid_px <= 0.96):
            continue

        matched_pretip += 1
        gid = str(game["game_id"])
        h_id = str(game["home_team_id"])
        p_m = float(game["proj_home_margin"])
        sp_std = float(game["eff_spread_std"])
        tot_std = float(game["eff_total_std"])
        mu_reg = float(game["proj_reg_total"])
        p_ot = float(game["p_ot"])
        p_tot = float(game["proj_total_pts"])

        min_sp_edge = max(config.SPREAD_EDGE_THRESHOLD, config.SPREAD_EDGE_SIGMA_MULT * sp_std)
        min_tot_edge = max(config.TOTAL_EDGE_THRESHOLD, config.TOTAL_EDGE_SIGMA_MULT * tot_std)

        book_row = book_by_gid.get(gid, {})
        b_sp = safe_float(book_row.get("book_spread"))
        b_tot = safe_float(book_row.get("book_total"))
        h_sj = book_row.get("home_spread_juice")
        a_sj = book_row.get("away_spread_juice")
        h_ml = book_row.get("home_ml")
        a_ml = book_row.get("away_ml")

        if b_sp is not None and abs(b_sp) > config.MAX_ACTIVE_BOOK_SPREAD:
            continue

        mtype = str(c["market_type"])
        q_prob: float | None = None
        side_dedup = ""
        is_pure_arb = False

        if mtype == "moneyline":
            is_home_t = str(c["target_team_id"]) == h_id
            side_dedup = f"ML_{c['target_team_id']}"
            imp_h = american_to_implied_prob(h_ml)
            imp_a = american_to_implied_prob(a_ml)
            if imp_h is not None and imp_a is not None:
                nv_h, _ = power_devig_probs(imp_h, imp_a)
                fair_m = (
                    _fair_market_margin_from_spread(
                        b_sp,
                        int(h_sj) if h_sj is not None and not pd.isna(h_sj) else None,
                        int(a_sj) if a_sj is not None and not pd.isna(a_sj) else None,
                        sp_std,
                    )
                    if b_sp is not None
                    else sp_std * float(norm.ppf(np.clip(nv_h, 0.02, 0.98)))
                )
                disagree = p_m - fair_m
                if abs(disagree) > config.SPREAD_MAX_SANE_EDGE:
                    continue
                if abs(disagree) >= min_sp_edge:
                    z_post_h = float(norm.ppf(np.clip(nv_h, 0.01, 0.99))) + ml_post_w * (disagree / sp_std)
                    post_h = float(np.clip(norm.cdf(z_post_h), 0.01, 0.99))
                else:
                    post_h = nv_h
                    is_pure_arb = True
                q_prob = post_h if is_home_t else (1.0 - post_h)
            else:
                model_p_raw = float(game["pred_home_win_prob"]) if is_home_t else (1.0 - float(game["pred_home_win_prob"]))
                fair_m_mid = sp_std * float(norm.ppf(np.clip(mid_px, 0.04, 0.96)))
                disagree_mid = (p_m if is_home_t else -p_m) - fair_m_mid
                if abs(disagree_mid) > config.SPREAD_MAX_SANE_EDGE or abs(disagree_mid) < min_sp_edge:
                    continue
                z_mkt = float(norm.ppf(np.clip(mid_px, 0.04, 0.96)))
                z_mod = float(norm.ppf(np.clip(model_p_raw, 0.02, 0.98)))
                q_prob = float(np.clip(norm.cdf(z_mkt + ml_post_w * (z_mod - z_mkt)), 0.01, 0.99))

        elif mtype == "spread":
            is_home_t = str(c["target_team_id"]) == h_id
            side_dedup = f"SP_{c['target_team_id']}"
            line_v = float(c["line"])
            if b_sp is not None:
                fair_m = _fair_market_margin_from_spread(
                    b_sp,
                    int(h_sj) if h_sj is not None and not pd.isna(h_sj) else None,
                    int(a_sj) if a_sj is not None and not pd.isna(a_sj) else None,
                    sp_std,
                )
            elif 0.38 <= mid_px <= 0.62:
                fair_team_m = -line_v + sp_std * float(norm.ppf(mid_px))
                fair_m = fair_team_m if is_home_t else -fair_team_m
            else:
                continue
            disagree = p_m - fair_m
            if abs(disagree) > config.SPREAD_MAX_SANE_EDGE:
                continue
            if abs(disagree) >= min_sp_edge:
                eff_dis = trust_scale * float(np.tanh(disagree / trust_scale))
                mu_post_h = fair_m + spread_prec_w * eff_dis
            else:
                if b_sp is None:
                    continue
                mu_post_h = fair_m
                is_pure_arb = True
            mu_post_t = mu_post_h if is_home_t else -mu_post_h
            q_prob = float(np.clip(norm.cdf((mu_post_t + line_v) / sp_std), 0.01, 0.99))

        elif mtype == "total":
            line_v = float(c["line"])
            s_lbl = str(c["side_label"]).upper()
            side_dedup = f"TOT_{s_lbl}"
            if b_tot is not None:
                if abs(p_tot - b_tot) > config.TOTAL_MAX_SANE_EDGE:
                    continue
                book_reg_eq = b_tot - (p_ot * ot_pts)
                tot_diff = p_tot - b_tot
            elif 0.38 <= mid_px <= 0.62:
                p_over_mid = mid_px if s_lbl == "OVER" else (1.0 - mid_px)
                implied_line_adj = line_v - (p_ot * ot_pts) - tot_std * float(norm.ppf(np.clip(p_over_mid, 0.05, 0.95)))
                tot_diff = mu_reg - implied_line_adj
                if abs(tot_diff) > config.TOTAL_MAX_SANE_EDGE or abs(tot_diff) < min_tot_edge:
                    continue
                book_reg_eq = implied_line_adj
            else:
                continue

            if abs(tot_diff) >= min_tot_edge:
                mu_reg_post = book_reg_eq + _TOTAL_COVER_PRECISION_WEIGHT * (mu_reg - book_reg_eq)
            else:
                mu_reg_post = book_reg_eq
                is_pure_arb = True
            p_ov = float(mixture_over_prob(line_v, mu_reg_post, tot_std, p_ot))
            q_prob = p_ov if s_lbl == "OVER" else (1.0 - p_ov)
        else:
            continue

        if q_prob is None or not (0.15 <= q_prob <= 0.85):
            continue
        if is_pure_arb and (q_prob - mid_px) > 0.12:
            continue

        won_yes = bool(c["settled_yes"])
        res_lbl = "WIN" if won_yes else "LOSS"
        venue = str(c["venue"])
        dedup_key = (gid, venue, side_dedup)

        has_two_sided = (
            bid_px is not None and ask_px is not None
            and 0.03 <= bid_px < ask_px <= 0.97
            and (ask_px - bid_px) <= 0.12
        )
        if has_two_sided:
            maker_px = round(min(bid_px + 0.01, ask_px - 0.01), 2) if (ask_px - bid_px) >= 0.02 else round(bid_px, 2)
        elif bid_px is not None and 0.04 <= bid_px <= 0.96:
            maker_px = round(bid_px, 2)
        else:
            maker_px = round(mid_px, 2)

        fee_m = exchange_fee_for_venue(venue, maker_px, "maker")
        ev_m = evaluate_binary_contract_ev(q_prob, maker_px, fee_m)
        req_edge = 4.5 if is_pure_arb else 3.5
        if ev_m["edge_pct"] >= req_edge:
            k_u = compute_binary_kelly_units(q_prob, ev_m["cost"])
            pnl = (1.0 - ev_m["cost"]) if won_yes else -ev_m["cost"]
            maker_cands.append({
                "key": dedup_key,
                "edge": ev_m["edge_pct"],
                "result": res_lbl,
                "units": pnl * max(0.25, k_u),
                "risk": ev_m["cost"] * max(0.25, k_u),
                "flat_units": pnl,
                "flat_risk": ev_m["cost"],
            })

        if ask_px is not None and (has_two_sided or 0.04 <= ask_px <= 0.96):
            taker_px = float(ask_px)
            fee_t = exchange_fee_for_venue(venue, taker_px, "taker")
            ev_t = evaluate_binary_contract_ev(q_prob, taker_px, fee_t)
            if ev_t["edge_pct"] >= 3.0:
                pnl = (1.0 - ev_t["cost"]) if won_yes else -ev_t["cost"]
                taker_cands.append({
                    "key": dedup_key,
                    "edge": ev_t["edge_pct"],
                    "result": res_lbl,
                    "units": pnl,
                    "risk": ev_t["cost"],
                })

    def _dedup_best(cands: list[dict[str, Any]], use_flat: bool = True) -> list[dict[str, Any]]:
        best: dict[tuple[str, str, str], dict[str, Any]] = {}
        for item in cands:
            k = item["key"]
            if k not in best or item["edge"] > best[k]["edge"]:
                best[k] = item
        out: list[dict[str, Any]] = []
        for item in best.values():
            out.append({
                "result": item["result"],
                "units": item["flat_units"] if (use_flat and "flat_units" in item) else item["units"],
                "risk": item["flat_risk"] if (use_flat and "flat_risk" in item) else item["risk"],
            })
        return out

    return {
        "kalshi_fetched": len(kalshi_settled),
        "poly_fetched": len(poly_settled),
        "matched_pretip": matched_pretip,
        "maker": _summarize_bets(_dedup_best(maker_cands, use_flat=True)),
        "taker": _summarize_bets(_dedup_best(taker_cands, use_flat=True)),
    }


# ==============================================================================
# 6. SECTION 7: MEN'S FULL-GAME TEAM TOTALS RESEARCH & KXNCAAMBTEAMTOTAL REPLAY
# ==============================================================================
def _fetch_kalshi_team_totals_settled(
    di_teams: dict[str, dict[str, str]] | None,
    max_pages: int = 5,
) -> list[dict[str, Any]]:
    """Fetch settled Kalshi KXNCAAMBTEAMTOTAL contracts directly for research backtesting."""
    matcher = build_di_team_matcher(di_teams)
    if not matcher:
        return []

    series_ticker = "KXNCAAMBTEAMTOTAL"
    session = build_espn_session()
    contracts: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _parse_tt(m: dict[str, Any], archived: bool) -> None:
        ticker = str(m.get("ticker") or "").strip()
        event_ticker = str(m.get("event_ticker") or "").strip()
        title = str(m.get("title") or "").strip()
        yes_sub = str(m.get("yes_sub_title") or m.get("subtitle") or "").strip()
        if not ticker or not title or _NON_FULLGAME_TT_RE.search(f"{title} {yes_sub}"):
            return
        t1, t2 = match_two_teams_in_title(title, matcher)
        if not t1 or not t2:
            return
        target_tid = match_team_id_in_text(yes_sub, matcher)
        if target_tid not in (t1, t2):
            return
        strike = safe_float(m.get("floor_strike"))
        if strike is None:
            num_m = re.search(r"(\d+(?:\.\d+)?)", yes_sub)
            strike = safe_float(num_m.group(1)) if num_m else None
        if strike is None or not (30.0 <= float(strike) <= 135.0):
            return

        ev_date = _parse_kalshi_event_date(
            event_ticker,
            fallback_iso=str(m.get("expected_expiration_time") or m.get("close_time") or ""),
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
        y_mid = round(0.5 * (y_bid + y_ask), 4) if (y_bid is not None and y_ask is not None and y_ask > 0) else last_px
        n_mid = round(0.5 * (n_bid + n_ask), 4) if (n_bid is not None and n_ask is not None and n_ask > 0) else (round(1.0 - last_px, 4) if last_px is not None else None)
        res_raw = str(m.get("result") or "").lower().strip()
        settled_yes = True if res_raw == "yes" else (False if res_raw == "no" else None)

        yes_side = "UNDER" if "under" in yes_sub.lower() else "OVER"
        no_side = "OVER" if yes_side == "UNDER" else "UNDER"

        for c_side, s_lbl, b_p, a_p, m_p, s_val in (
            ("YES", yes_side, y_bid, y_ask, y_mid, settled_yes),
            ("NO", no_side, n_bid, n_ask, n_mid, (not settled_yes) if settled_yes is not None else None),
        ):
            if (ticker, c_side) in seen:
                continue
            seen.add((ticker, c_side))
            contracts.append({
                "venue": "Kalshi",
                "series_ticker": series_ticker,
                "market_type": "team_total",
                "ticker": ticker,
                "contract_side": c_side,
                "event_ticker": event_ticker,
                "event_date": ev_date,
                "title": title,
                "team1_id": t1,
                "team2_id": t2,
                "target_team_id": target_tid,
                "side_label": s_lbl,
                "line": float(strike),
                "yes_bid": b_p,
                "yes_ask": a_p,
                "yes_mid": m_p,
                "last_price": m_p,
                "settled_yes": s_val,
                "is_historical_archive": archived,
            })

    try:
        cursor = ""
        for _ in range(max_pages):
            params: dict[str, Any] = {
                "series_ticker": series_ticker,
                "status": "settled",
                "mve_filter": "exclude",
                "limit": 1000,
            }
            if cursor:
                params["cursor"] = cursor
            payload = _kalshi_get(session, "/markets", params=params)
            if not payload:
                break
            mkts = payload.get("markets") or []
            for m in mkts:
                _parse_tt(m, archived=False)
            cursor = str(payload.get("cursor") or "")
            if not cursor or len(mkts) < 1000:
                break

        h_cursor = ""
        for _ in range(max_pages):
            h_params: dict[str, Any] = {"series_ticker": series_ticker, "limit": 200}
            if h_cursor:
                h_params["cursor"] = h_cursor
            h_payload = _kalshi_get(session, "/historical/markets", params=h_params)
            if not h_payload:
                break
            h_mkts = h_payload.get("markets") or []
            for m in h_mkts:
                _parse_tt(m, archived=True)
            h_cursor = str(h_payload.get("cursor") or "")
            if not h_cursor or len(h_mkts) < 200:
                break
    finally:
        session.close()

    logger.info("Fetched %d settled Kalshi KXNCAAMBTEAMTOTAL contract sides.", len(contracts))
    return contracts


def replay_team_totals_research(
    oos_df: pd.DataFrame,
    m_espn: pd.DataFrame,
    hist_df: pd.DataFrame,
    book_odds_df: pd.DataFrame | None = None,
    skip_exchanges: bool = False,
) -> dict[str, Any]:
    """
    Full-game Team Totals OOS calibration, 4,498-game derived sportsbook replay
    (spread/total aligned vs standalone, -110/-115 vig, Maker/Taker), plus real
    settled Kalshi KXNCAAMBTEAMTOTAL pre-tip contract replay.
    """
    # 1. Calibration Audit across all 6,725+ OOS games
    m_res = oos_df["target_home_margin"].to_numpy(float) - oos_df["proj_home_margin"].to_numpy(float)
    t_reg_res = oos_df["target_reg_total_pts"].to_numpy(float) - oos_df["proj_reg_total"].to_numpy(float)
    emp_cov_tm = float(np.cov(t_reg_res, m_res, ddof=1)[0, 1])
    emp_corr_tm = float(np.corrcoef(t_reg_res, m_res)[0, 1])

    y_h = oos_df["target_home_pts"].to_numpy(float)
    y_a = oos_df["target_away_pts"].to_numpy(float)
    team_min_arr = np.maximum(200.0, oos_df["team_min"].to_numpy(float)) if "team_min" in oos_df.columns else np.full(len(oos_df), 200.0)
    # Compute exact regulation team points from target_reg_total_pts & margin share when available
    y_h_reg = np.where(oos_df["target_total_pts"].to_numpy(float) > 0, oos_df["target_reg_total_pts"].to_numpy(float) * (y_h / oos_df["target_total_pts"].to_numpy(float)), y_h)
    y_a_reg = np.where(oos_df["target_total_pts"].to_numpy(float) > 0, oos_df["target_reg_total_pts"].to_numpy(float) * (y_a / oos_df["target_total_pts"].to_numpy(float)), y_a)
    _ = team_min_arr

    p_h_reg = oos_df["proj_home_reg"].to_numpy(float)
    p_a_reg = oos_df["proj_away_reg"].to_numpy(float)
    h_sig = oos_df["eff_home_tt_std"].to_numpy(float)
    a_sig = oos_df["eff_away_tt_std"].to_numpy(float)
    h_res_reg = y_h_reg - p_h_reg
    a_res_reg = y_a_reg - p_a_reg

    p_h_ov = team_mixture_over_prob(oos_df["proj_home_pts"], p_h_reg, h_sig, oos_df["p_ot"])
    p_a_ov = team_mixture_over_prob(oos_df["proj_away_pts"], p_a_reg, a_sig, oos_df["p_ot"])

    tt_cal = {
        "cov_tm": round(emp_cov_tm, 2),
        "corr_tm": round(emp_corr_tm, 3),
        "home_mae": round(float(mean_absolute_error(y_h, oos_df["proj_home_pts"])), 2),
        "away_mae": round(float(mean_absolute_error(y_a, oos_df["proj_away_pts"])), 2),
        "home_pred_sig": round(float(np.mean(h_sig)), 2),
        "home_emp_sig": round(float(np.std(h_res_reg, ddof=1)), 2),
        "home_z_std": round(float(np.std(h_res_reg / h_sig, ddof=1)), 3),
        "away_pred_sig": round(float(np.mean(a_sig)), 2),
        "away_emp_sig": round(float(np.std(a_res_reg, ddof=1)), 2),
        "away_z_std": round(float(np.std(a_res_reg / a_sig, ddof=1)), 3),
        "home_pred_ov_pct": round(float(np.mean(p_h_ov)) * 100.0, 1),
        "home_act_ov_pct": round(float(np.mean(y_h > oos_df["proj_home_pts"].to_numpy(float))) * 100.0, 1),
        "away_pred_ov_pct": round(float(np.mean(p_a_ov)) * 100.0, 1),
        "away_act_ov_pct": round(float(np.mean(y_a > oos_df["proj_away_pts"].to_numpy(float))) * 100.0, 1),
    }

    # 2. Derived Sportsbook Team Total Replay on m_espn
    trust_scale = max(1.0, float(getattr(config, "SPREAD_CONCAVE_SCALE", 7.5)))
    spread_prec_w = float(getattr(config, "SPREAD_PRECISION_WEIGHT", 0.48))
    ot_pts = float(getattr(config, "OT_AVG_ADDED_PTS", 16.5))

    buckets: dict[str, list[dict[str, Any]]] = {
        "2.5–3.5": [], "3.5–4.5": [], "4.5–5.5": [], "5.5–6.5": [], ">6.5 (Shadow)": [],
    }
    aligned_35: list[dict[str, Any]] = []
    standalone_35: list[dict[str, Any]] = []
    buy_game_shadow: list[dict[str, Any]] = []
    vig_115_35: list[dict[str, Any]] = []
    ex_tt_sim: dict[str, list[dict[str, Any]]] = {
        "Poly US Maker (0%, 3.5–6.5)": [],
        "Kalshi Maker (0.0175x, 3.5–6.5)": [],
        "Kalshi Taker (0.07x, 3.5–6.5)": [],
        "Poly US Maker (0%, Double-Aligned 3.5+)": [],
        "Kalshi Maker (0.0175x, Double-Aligned 3.5+)": [],
    }

    p_110 = american_to_profit_per_unit(-110)
    p_115 = american_to_profit_per_unit(-115)

    for r in m_espn.to_dict(orient="records"):
        b_sp = safe_float(r.get("book_spread"))
        b_tot = safe_float(r.get("book_total"))
        if b_sp is None or b_tot is None:
            continue

        sp_std = float(r["eff_spread_std"])
        p_m = float(r["proj_home_margin"])
        p_t = float(r["proj_total_pts"])
        mu_reg = float(r["proj_reg_total"])
        p_ot = float(r["p_ot"])
        h_sj = r.get("home_spread_juice")
        a_sj = r.get("away_spread_juice")

        fair_m = _fair_market_margin_from_spread(
            b_sp,
            int(h_sj) if h_sj is not None and not pd.isna(h_sj) else None,
            int(a_sj) if a_sj is not None and not pd.isna(a_sj) else None,
            sp_std,
        )
        book_reg_tot = b_tot - p_ot * ot_pts
        dis_m = p_m - fair_m
        dis_t = p_t - b_tot

        mu_post_m = fair_m + spread_prec_w * (trust_scale * float(np.tanh(dis_m / trust_scale)))
        mu_post_t_reg = book_reg_tot + _TOTAL_COVER_PRECISION_WEIGHT * (mu_reg - book_reg_tot)

        for is_home in (True, False):
            book_tt = 0.5 * (b_tot - b_sp) if is_home else 0.5 * (b_tot + b_sp)
            proj_tt = float(r["proj_home_pts"] if is_home else r["proj_away_pts"])
            act_tt = float(r["target_home_pts"] if is_home else r["target_away_pts"])
            tt_sig = float(r["eff_home_tt_std"] if is_home else r["eff_away_tt_std"])
            mu_tt_post_reg = 0.5 * (mu_post_t_reg + (mu_post_m if is_home else -mu_post_m))

            tt_diff = proj_tt - book_tt
            abs_d = round(abs(tt_diff), 2)
            if abs_d < 2.5:
                continue

            is_over = tt_diff > 0
            p_ov = float(team_mixture_over_prob(book_tt, mu_tt_post_reg, tt_sig, p_ot))
            cov_p = p_ov if is_over else (1.0 - p_ov)
            diff_pts = (act_tt - book_tt) if is_over else (book_tt - act_tt)
            res = "WIN" if diff_pts > 0 else ("LOSS" if diff_pts < 0 else "PUSH")
            u_110 = p_110 if res == "WIN" else (-1.0 if res == "LOSS" else 0.0)
            u_115 = p_115 if res == "WIN" else (-1.0 if res == "LOSS" else 0.0)
            rec = {"result": res, "units": u_110, "risk": 1.0}

            if abs(b_sp) > config.MAX_ACTIVE_BOOK_SPREAD:
                if 3.5 <= abs_d <= 6.5:
                    buy_game_shadow.append(rec)
                continue

            if abs_d < 3.5:
                buckets["2.5–3.5"].append(rec)
                continue
            if abs_d < 4.5:
                buckets["3.5–4.5"].append(rec)
            elif abs_d < 5.5:
                buckets["4.5–5.5"].append(rec)
            elif abs_d <= 6.5:
                buckets["5.5–6.5"].append(rec)
            else:
                buckets[">6.5 (Shadow)"].append(rec)
                continue

            # Inside competitive 3.5-6.5 team-total window
            team_m_dis = dis_m if is_home else -dis_m
            sgn = 1.0 if is_over else -1.0
            is_aligned = (team_m_dis * sgn > 0.0) and (dis_t * sgn > 0.0)
            if is_aligned:
                aligned_35.append(rec)
            else:
                standalone_35.append(rec)
            vig_115_35.append({"result": res, "units": u_115, "risk": 1.0})

            if res != "PUSH":
                bin_win = 1.0 if res == "WIN" else 0.0
                for lbl, px, venue, mode, need_al in (
                    ("Poly US Maker (0%, 3.5–6.5)", 0.50, "polymarket us", "maker", False),
                    ("Kalshi Maker (0.0175x, 3.5–6.5)", 0.50, "kalshi", "maker", False),
                    ("Kalshi Taker (0.07x, 3.5–6.5)", 0.51, "kalshi", "taker", False),
                    ("Poly US Maker (0%, Double-Aligned 3.5+)", 0.50, "polymarket us", "maker", True),
                    ("Kalshi Maker (0.0175x, Double-Aligned 3.5+)", 0.50, "kalshi", "maker", True),
                ):
                    if need_al and not is_aligned:
                        continue
                    fee = exchange_fee_for_venue(venue, px, mode)
                    ev = evaluate_binary_contract_ev(cov_p, px, fee)
                    if ev["edge_pct"] >= 3.5:
                        pnl = (1.0 - ev["cost"]) if bin_win > 0 else -ev["cost"]
                        ex_tt_sim[lbl].append({"result": res, "units": pnl, "risk": ev["cost"]})

    # 3. Real Settled Kalshi KXNCAAMBTEAMTOTAL Archive Replay
    kalshi_tt_res: dict[str, Any] | None = None
    if not skip_exchanges:
        di_teams = None
        if config.DI_TEAMS_FILE.exists():
            with open(config.DI_TEAMS_FILE, "r", encoding="utf-8") as fh:
                di_teams = json.load(fh)
        tt_contracts = _fetch_kalshi_team_totals_settled(di_teams, max_pages=5)
        tipoff_lookup: dict[tuple[str, str, str], str] = {}
        for r in hist_df[["game_date", "home_team_id", "away_team_id", "tipoff_utc"]].to_dict(orient="records"):
            tipoff_lookup[(str(r["game_date"])[:10], str(r["home_team_id"]), str(r["away_team_id"]))] = str(r["tipoff_utc"])
        if tt_contracts:
            tt_contracts = enrich_kalshi_pretip_prices(tt_contracts, tipoff_lookup, max_requests=400)

        book_by_gid: dict[str, dict[str, Any]] = {}
        if book_odds_df is not None and not book_odds_df.empty:
            for r in book_odds_df.drop_duplicates("game_id").to_dict(orient="records"):
                book_by_gid[str(r["game_id"])] = r
        oos_lookup = {
            (str(r["game_date"])[:10], min(str(r["home_team_id"]), str(r["away_team_id"])), max(str(r["home_team_id"]), str(r["away_team_id"]))): r
            for r in oos_df.to_dict(orient="records")
        }

        matched = 0
        m_cands: list[dict[str, Any]] = []
        t_cands: list[dict[str, Any]] = []
        for c in tt_contracts:
            if c.get("settled_yes") is None or not bool(c.get("pretip_verified", False)):
                continue
            mid_px = safe_float(c.get("yes_mid"))
            bid_px = safe_float(c.get("yes_bid"))
            ask_px = safe_float(c.get("yes_ask"))
            if mid_px is None or not (0.04 <= mid_px <= 0.96):
                continue
            t1, t2 = str(c["team1_id"]), str(c["team2_id"])
            game = oos_lookup.get((str(c["event_date"])[:10], min(t1, t2), max(t1, t2)))
            if game is None:
                continue
            matched += 1
            gid = str(game["game_id"])
            h_id = str(game["home_team_id"])
            is_home = str(c["target_team_id"]) == h_id
            line_v = float(c["line"])
            s_lbl = str(c["side_label"]).upper()

            p_m = float(game["proj_home_margin"])
            p_t = float(game["proj_total_pts"])
            mu_reg = float(game["proj_reg_total"])
            p_ot = float(game["p_ot"])
            sp_std = float(game["eff_spread_std"])
            tt_sig = float(game["eff_home_tt_std"] if is_home else game["eff_away_tt_std"])
            proj_tt = float(game["proj_home_pts"] if is_home else game["proj_away_pts"])

            b_row = book_by_gid.get(gid, {})
            b_sp = safe_float(b_row.get("book_spread"))
            b_tot = safe_float(b_row.get("book_total"))
            if b_sp is not None and abs(b_sp) > config.MAX_ACTIVE_BOOK_SPREAD:
                continue

            is_pure_arb = False
            if b_sp is not None and b_tot is not None:
                book_tt = 0.5 * (b_tot - b_sp) if is_home else 0.5 * (b_tot + b_sp)
                if abs(proj_tt - book_tt) > 6.5:
                    continue
                fair_m = -b_sp
                book_reg_tot = b_tot - p_ot * ot_pts
                mu_post_m = fair_m + (spread_prec_w * trust_scale * float(np.tanh((p_m - fair_m) / trust_scale)) if abs(p_m - fair_m) >= 4.3 else 0.0)
                mu_post_t_reg = book_reg_tot + (_TOTAL_COVER_PRECISION_WEIGHT * (mu_reg - book_reg_tot) if abs(p_t - b_tot) >= 6.0 else 0.0)
                if abs(p_m - fair_m) < 4.3 and abs(p_t - b_tot) < 6.0:
                    is_pure_arb = True
                mu_tt_post_reg = 0.5 * (mu_post_t_reg + (mu_post_m if is_home else -mu_post_m))
            elif 0.35 <= mid_px <= 0.65:
                p_ov_mid = mid_px if s_lbl == "OVER" else (1.0 - mid_px)
                imp_tt_reg = line_v - 0.5 * p_ot * ot_pts - tt_sig * float(norm.ppf(np.clip(p_ov_mid, 0.05, 0.95)))
                tt_edge = (proj_tt - (imp_tt_reg + 0.5 * p_ot * ot_pts))
                if not (3.5 <= abs(tt_edge) <= 6.5):
                    continue
                mu_tt_post_reg = imp_tt_reg + 0.44 * (float(game["proj_home_reg"] if is_home else game["proj_away_reg"]) - imp_tt_reg)
            else:
                continue

            p_ov = float(team_mixture_over_prob(line_v, mu_tt_post_reg, tt_sig, p_ot))
            q_prob = p_ov if s_lbl == "OVER" else (1.0 - p_ov)
            if not (0.15 <= q_prob <= 0.85):
                continue
            if is_pure_arb and (q_prob - mid_px) > 0.12:
                continue

            won_yes = bool(c["settled_yes"])
            res_lbl = "WIN" if won_yes else "LOSS"
            dkey = (gid, c["target_team_id"], s_lbl)
            has_two = bid_px is not None and ask_px is not None and 0.03 <= bid_px < ask_px <= 0.97 and (ask_px - bid_px) <= 0.12
            if has_two:
                maker_px = round(min(bid_px + 0.01, ask_px - 0.01), 2) if (ask_px - bid_px) >= 0.02 else round(bid_px, 2)
            elif bid_px is not None and 0.04 <= bid_px <= 0.96:
                maker_px = round(bid_px, 2)
            else:
                maker_px = round(mid_px, 2)
            fee_m = exchange_fee_for_venue("kalshi", maker_px, "maker")
            ev_m = evaluate_binary_contract_ev(q_prob, maker_px, fee_m)
            if ev_m["edge_pct"] >= (4.5 if is_pure_arb else 3.5):
                m_cands.append({"key": dkey, "edge": ev_m["edge_pct"], "result": res_lbl, "units": (1.0 - ev_m["cost"]) if won_yes else -ev_m["cost"], "risk": ev_m["cost"]})
            if ask_px is not None and (has_two or 0.04 <= ask_px <= 0.96):
                fee_t = exchange_fee_for_venue("kalshi", ask_px, "taker")
                ev_t = evaluate_binary_contract_ev(q_prob, ask_px, fee_t)
                if ev_t["edge_pct"] >= 3.0:
                    t_cands.append({"key": dkey, "edge": ev_t["edge_pct"], "result": res_lbl, "units": (1.0 - ev_t["cost"]) if won_yes else -ev_t["cost"], "risk": ev_t["cost"]})

        def _dedup(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            best: dict[tuple[str, str, str], dict[str, Any]] = {}
            for it in items:
                if it["key"] not in best or it["edge"] > best[it["key"]]["edge"]:
                    best[it["key"]] = it
            return list(best.values())

        kalshi_tt_res = {
            "fetched": len(tt_contracts),
            "matched_pretip": matched,
            "maker": _summarize_bets(_dedup(m_cands)),
            "taker": _summarize_bets(_dedup(t_cands)),
        }

    return {
        "cal": tt_cal,
        "buckets": {k: _summarize_bets(v) for k, v in buckets.items()},
        "aligned_35": _summarize_bets(aligned_35),
        "standalone_35": _summarize_bets(standalone_35),
        "buy_game_shadow": _summarize_bets(buy_game_shadow),
        "vig_115_35": _summarize_bets(vig_115_35),
        "ex_tt_sim": {k: _summarize_bets(v) for k, v in ex_tt_sim.items()},
        "kalshi_tt": kalshi_tt_res,
    }


# ==============================================================================
# 7. REPORT GENERATOR (reports/backtest_report.md)
# ==============================================================================
def render_backtest_report(
    cal: dict[str, Any],
    proj_replay: dict[str, Any] | None,
    espn_replay: dict[str, Any] | None,
    n_espn_matched: int,
    ex_replay: dict[str, Any] | None,
    tt_replay: dict[str, Any] | None = None,
) -> str:
    now_ct = get_central_now_str()
    lines = [
        f"# NCAA D-I CBB Calibration & Prediction-Market Backtest (`{config.MODEL_VERSION}`)",
        f"Generated: {now_ct} | OOS Games Evaluated: **{cal['n_oos']:,}**",
        "",
        f"- **OOS Spread MAE:** `{cal['spread_mae']:.2f}` | **OOS Total MAE:** `{cal['total_mae']:.2f}` | **LogLoss:** `{cal['log_loss']:.4f}` | **Brier:** `{cal['brier']:.4f}`",
        "",
        "---",
        "",
        "## 1. Win-Probability Reliability Curve (Critical for Binary 0–100¢ Contracts)",
        "",
        "| Pred Prob Bin | Games | Mean Pred % | Actual Win % | Calibration Gap |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in cal["reliability"]:
        lines.append(
            f"| {r['bucket']} | {r['n']:,} | {r['pred_pct']:.1f}% | {r['actual_pct']:.1f}% | {r['gap_pct']:+.2f}% |"
        )

    lines.extend([
        "",
        "## 2. Out-of-Fold 6-Feature Sigma ($Z$-Score) Calibration",
        "*(Target $Z$-score std = `1.000`; >1.05 means under-predicted variance, <0.95 means over-cautious.)*",
        "",
        "| Volatility Tier | Games | Spread $\\hat{\\sigma}$ | Spread Emp $\\sigma$ | Spread $Z$-Std | Reg Total $\\hat{\\sigma}$ | Reg Total Emp $\\sigma$ | Total $Z$-Std |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in cal["sigma_z"]:
        lines.append(
            f"| {r['tier']} | {r['n']:,} | {r['sp_pred_sig']:.2f} | {r['sp_emp_std']:.2f} | **{r['sp_z_std']:.3f}** "
            f"| {r['tot_pred_sig']:.2f} | {r['tot_emp_std']:.2f} | **{r['tot_z_std']:.3f}** |"
        )

    lines.extend([
        "",
        "## 3. OT-Mixture Totals Calibration by Game Closeness",
        "",
        "| Margin Tier | Games | Proj Mean | Actual Mean | Bias | Pred Over % | Actual Over % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in cal["totals_closeness"]:
        lines.append(
            f"| {r['bucket']} | {r['n']:,} | {r['pred_mean']:.1f} | {r['actual_mean']:.1f} | {r['bias']:+.2f} "
            f"| {r['pred_over_proj_pct']:.1f}% | {r['actual_over_proj_pct']:.1f}% |"
        )

    if proj_replay:
        lines.extend([
            "",
            "---",
            "",
            "## 4. `5.2` Replay on Captured Pre-Game Lines (`data/historical_projections.csv`)",
            "*(Strictly OOS Fold-7 model predictions without in-season refit, daily injuries, or steam guard.)*",
            "",
            "| Segment | Bets | Record | Win % | Net Units | ROI % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for label, key in (
            ("Sweet Spot Spreads (4.3–6.5, ≤14)", "sweet_spot"),
            ("All Spreads ATS", "all_spreads"),
            ("OT-Mixture Totals", "totals"),
            ("Probit Moneylines", "moneylines"),
        ):
            b = proj_replay[key]
            lines.append(f"| {label} | {b['n']} | {b['record']} | {b['win_pct']} | {b['units']} | **{b['roi']}** |")

    if espn_replay:
        lines.extend([
            "",
            "---",
            "",
            f"## 5. Multi-Season ESPN Historical Closing-Odds Backtest ({n_espn_matched:,} OOS Games)",
            "*(Note: Closing lines are sharper than morning openers and omit historical daily injury tags.)*",
            "",
            "| Segment | Bets | Record | Win % | Net Units | ROI % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for label, key in (
            ("Active Spreads (Sweet Spot 4.3–6.5, ≤14)", "all_spreads"),
            ("Shadow Excluded (>6.5 or >14)", "shadow_excluded"),
            ("OT-Mixture Totals", "totals"),
            ("Probit Moneylines", "moneylines"),
        ):
            b = espn_replay[key]
            lines.append(f"| {label} | {b['n']} | {b['record']} | {b['win_pct']} | {b['units']} | **{b['roi']}** |")

        lines.extend([
            "",
            "### Spread Performance by Edge Bucket & Season Regime",
            "",
            "| Bucket / Regime | Bets | Record | Win % | Net Units | ROI % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for k, b in espn_replay["spread_buckets"].items():
            lines.append(f"| Edge {k} pts | {b['n']} | {b['record']} | {b['win_pct']} | {b['units']} | **{b['roi']}** |")
        for k, b in espn_replay["regime_spreads"].items():
            lines.append(f"| Regime: {k} | {b['n']} | {b['record']} | {b['win_pct']} | {b['units']} | **{b['roi']}** |")

        lines.extend([
            "",
            "### Kalshi & Polymarket Fee-Adjusted Binary Execution Simulation",
            "*(Compares Poly US 0% Maker & Kalshi 0.0175x Maker vs. Kalshi 0.07x & Poly US App 0.11x Taker + 1¢ spread.)*",
            "",
            "| Venue / Execution | Bets | Record | Win % | Net Units | ROI % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for k, b in espn_replay["exchange_sim"].items():
            lines.append(f"| {k} | {b['n']} | {b['record']} | {b['win_pct']} | {b['units']} | **{b['roi']}** |")

    if ex_replay:
        lines.extend([
            "",
            "---",
            "",
            "## 6. Settled Kalshi & Polymarket Pre-Tip Contract Replay",
            f"- **Fetched Contract Sides:** Kalshi `{ex_replay['kalshi_fetched']}` | Polymarket `{ex_replay['poly_fetched']}` | **Matched Verified Pre-Tip:** `{ex_replay['matched_pretip']}`",
            "",
            "| Execution Mode | Bets | Record | Win % | Net Units | ROI % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| Maker Limit (Venue Fee-Adjusted ≥3.5%) | {ex_replay['maker']['n']} | {ex_replay['maker']['record']} | {ex_replay['maker']['win_pct']} | {ex_replay['maker']['units']} | **{ex_replay['maker']['roi']}** |",
            f"| Taker Market (After Venue Fees ≥3.0%) | {ex_replay['taker']['n']} | {ex_replay['taker']['record']} | {ex_replay['taker']['win_pct']} | {ex_replay['taker']['units']} | **{ex_replay['taker']['roi']}** |",
        ])

    if tt_replay:
        c = tt_replay["cal"]
        lines.extend([
            "",
            "---",
            "",
            f"## 7. Men's Full-Game Team Totals Research (`KXNCAAMBTEAMTOTAL` + {n_espn_matched:,} Derived Book Games)",
            f"- **Residual Covariance:** `Cov(Total_reg, Margin) = {c['cov_tm']:+.2f}` (`corr = {c['corr_tm']:+.3f}`)",
            f"- **Home TT:** MAE `{c['home_mae']:.2f}` | Pred $\\hat{{\\sigma}}$ `{c['home_pred_sig']:.2f}` vs Emp `{c['home_emp_sig']:.2f}` (**Z = `{c['home_z_std']:.3f}`**) | Pred Over `{c['home_pred_ov_pct']:.1f}%` vs Actual `{c['home_act_ov_pct']:.1f}%`",
            f"- **Away TT:** MAE `{c['away_mae']:.2f}` | Pred $\\hat{{\\sigma}}$ `{c['away_pred_sig']:.2f}` vs Emp `{c['away_emp_sig']:.2f}` (**Z = `{c['away_z_std']:.3f}`**) | Pred Over `{c['away_pred_ov_pct']:.1f}%` vs Actual `{c['away_act_ov_pct']:.1f}%`",
            "",
            "### Derived Sportsbook Team Totals (`0.5 * (book_total ∓ book_spread)`, `-110` unless noted)",
            "",
            "| Segment / Edge Bucket | Bets | Record | Win % | Net Units | ROI % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for k, b in tt_replay["buckets"].items():
            lines.append(f"| TT Edge {k} pts | {b['n']} | {b['record']} | {b['win_pct']} | {b['units']} | **{b['roi']}** |")
        for lbl, key in (
            ("Double-Aligned (3.5–6.5, ≤14)", "aligned_35"),
            ("Standalone (3.5–6.5, ≤14)", "standalone_35"),
            ("Realistic -115 Vig (3.5–6.5, ≤14)", "vig_115_35"),
            ("Buy-Game Shadow (3.5–6.5, >14)", "buy_game_shadow"),
        ):
            b = tt_replay[key]
            lines.append(f"| {lbl} | {b['n']} | {b['record']} | {b['win_pct']} | {b['units']} | **{b['roi']}** |")

        lines.extend([
            "",
            "### Team Totals Exchange Simulation (Maker vs Taker)",
            "",
            "| Venue / Execution | Bets | Record | Win % | Net Units | ROI % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for k, b in tt_replay["ex_tt_sim"].items():
            lines.append(f"| {k} | {b['n']} | {b['record']} | {b['win_pct']} | {b['units']} | **{b['roi']}** |")

        if tt_replay.get("kalshi_tt"):
            kt = tt_replay["kalshi_tt"]
            lines.extend([
                "",
                "### Settled Kalshi `KXNCAAMBTEAMTOTAL` Pre-Tip Replay",
                f"- **Fetched Contract Sides:** `{kt['fetched']}` | **Matched Verified Pre-Tip:** `{kt['matched_pretip']}`",
                "",
                "| Execution Mode | Bets | Record | Win % | Net Units | ROI % |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
                f"| Kalshi Maker (0.0175x fee) | {kt['maker']['n']} | {kt['maker']['record']} | {kt['maker']['win_pct']} | {kt['maker']['units']} | **{kt['maker']['roi']}** |",
                f"| Kalshi Taker (0.07x fee) | {kt['taker']['n']} | {kt['taker']['record']} | {kt['taker']['win_pct']} | {kt['taker']['units']} | **{kt['taker']['roi']}** |",
            ])

    report_txt = "\n".join(lines).strip() + "\n"
    BACKTEST_REPORT_FILE.write_text(report_txt, encoding="utf-8")
    logger.info("Saved backtest report to %s.", BACKTEST_REPORT_FILE)
    return report_txt


def main(max_odds_games: int = 1500, skip_exchanges: bool = False) -> None:
    config.ensure_directories()
    if not config.HISTORICAL_GAMES_FILE.exists():
        raise RuntimeError("Missing data/historical_games.parquet; run run_pipeline.py first.")

    hist_df = pd.read_parquet(config.HISTORICAL_GAMES_FILE)
    hist_df["game_id"] = hist_df["game_id"].astype(str)
    hist_df["home_team_id"] = hist_df["home_team_id"].astype(str)
    hist_df["away_team_id"] = hist_df["away_team_id"].astype(str)

    logger.info("Generating strictly OOS walk-forward predictions on %d historical games...", len(hist_df))
    oos_df = generate_strict_oos_frame(hist_df)
    cal = compute_calibration_audit(oos_df)

    odds_cols = [
        "game_id", "book_spread", "book_total", "home_spread_juice",
        "away_spread_juice", "over_juice", "under_juice", "home_ml", "away_ml",
    ]
    proj_log = pd.DataFrame()
    proj_replay = None
    if config.PROJECTIONS_LOG_FILE.exists():
        proj_log = pd.read_csv(config.PROJECTIONS_LOG_FILE, dtype={"game_id": str})
        avail = [c for c in odds_cols if c in proj_log.columns]
        m_proj = oos_df.merge(proj_log[avail].drop_duplicates("game_id"), on="game_id", how="inner")
        if not m_proj.empty:
            proj_replay = replay_sportsbook_and_exchange_sim(m_proj)

    odds_cache = fetch_historical_espn_odds(oos_df, max_games=max_odds_games)
    espn_valid = odds_cache[odds_cache["odds_found"] == True]  # noqa: E712
    m_espn = oos_df.merge(espn_valid, on="game_id", how="inner")
    espn_replay = replay_sportsbook_and_exchange_sim(m_espn) if not m_espn.empty else None

    anchor_parts: list[pd.DataFrame] = []
    if not proj_log.empty:
        avail = [c for c in odds_cols if c in proj_log.columns]
        anchor_parts.append(proj_log[avail])
    if not espn_valid.empty:
        avail_e = [c for c in odds_cols if c in espn_valid.columns]
        anchor_parts.append(espn_valid[avail_e])
    combined_anchors = (
        pd.concat(anchor_parts, ignore_index=True).drop_duplicates("game_id", keep="first")
        if anchor_parts
        else pd.DataFrame()
    )

    ex_replay = None
    if not skip_exchanges:
        try:
            ex_replay = replay_settled_exchange_contracts(oos_df, hist_df, book_odds_df=combined_anchors)
        except Exception as exc:
            logger.warning("Exchange replay failed safely: %s", exc)

    tt_replay = None
    if not m_espn.empty:
        try:
            tt_replay = replay_team_totals_research(
                oos_df=oos_df,
                m_espn=m_espn,
                hist_df=hist_df,
                book_odds_df=combined_anchors,
                skip_exchanges=skip_exchanges,
            )
        except Exception as exc:
            logger.warning("Team Totals research failed safely: %s", exc)

    render_backtest_report(
        cal=cal,
        proj_replay=proj_replay,
        espn_replay=espn_replay,
        n_espn_matched=int(len(m_espn)),
        ex_replay=ex_replay,
        tt_replay=tt_replay,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NCAA CBB Calibration & Exchange Backtest")
    parser.add_argument("--max-odds-games", type=int, default=1500, help="Max uncached ESPN historical odds games to fetch")
    parser.add_argument("--skip-exchanges", action="store_true", help="Skip settled Kalshi/Polymarket API fetch")
    args = parser.parse_args()
    main(max_odds_games=args.max_odds_games, skip_exchanges=args.skip_exchanges)
