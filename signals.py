"""NBA-style quantitative cockpit renderer for NCAA D-I Basketball."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import joblib
import pandas as pd

import config
from data_fetcher import get_central_now_str
from forward_log import (
    compute_live_performance_summary,
    get_previous_slate_results,
)

logger = logging.getLogger(__name__)


def _fmt_odds(val: Any) -> str:
    if val is None or pd.isna(val) or str(val).strip() == "":
        return ""
    iv = int(round(float(val)))
    if abs(iv) < config.MIN_AMERICAN_ODDS_ABS:
        return ""
    return f"+{iv}" if iv > 0 else str(iv)


def _fmt_spread(val: Any) -> str:
    if val is None or pd.isna(val) or str(val).strip() == "":
        return "—"
    fv = float(val)
    if abs(fv) < 0.05:
        return "PK"
    return f"+{fv:.1f}" if fv > 0 else f"{fv:.1f}"


def _fmt_date_long(date_iso: str) -> str:
    try:
        d = date.fromisoformat(str(date_iso)[:10])
        return d.strftime("%A, %B %d, %Y").replace(" 0", " ")
    except Exception:
        return str(date_iso)


def _fmt_fav_spread(team_name: str, opp_name: str, home_spread: float | None) -> str:
    """Format spread clearly from the favored team's perspective (e.g., 'St John's -3.5')."""
    if home_spread is None or pd.isna(home_spread):
        return "—"
    sp = float(home_spread)
    if abs(sp) < 0.05:
        return "PK"
    if sp < 0:
        return f"{team_name} {sp:.1f}"
    return f"{opp_name} -{sp:.1f}"


def _format_graded_inline(
    res: Any,
    units: Any,
    margin: Any = None,
    clv: Any = None,
    is_ml: bool = False,
) -> str:
    r = str(res or "")
    if r not in ("WIN", "LOSS", "PUSH"):
        return ""
    u = float(units) if units is not None and not pd.isna(units) else 0.0
    icon = "✅" if r == "WIN" else ("❌" if r == "LOSS" else "➖")

    margin_str = ""
    if margin is not None and not pd.isna(margin):
        m_val = float(margin)
        if is_ml:
            margin_str = (
                f" +{int(abs(m_val))}"
                if m_val > 0
                else (f" -{int(abs(m_val))}" if m_val < 0 else " Tie")
            )
        else:
            margin_str = f" {m_val:+.1f}"

    clv_str = ""
    if clv is not None and not pd.isna(clv):
        c_val = float(clv)
        c_suf = "%" if is_ml else "p"
        clv_str = f" · CLV {c_val:+.1f}{c_suf}"

    return f"{icon}{margin_str} ({u:+.2f}u{clv_str})"


def _format_matchup_cell(
    row: dict[str, Any],
    news_alerts: dict[str, list[str]] | None = None,
) -> str:
    away = str(row["away_team_name"])
    home = str(row["home_team_name"])
    sep = "vs" if bool(row.get("is_neutral", False)) else "@"
    neutral_tag = " (N)" if bool(row.get("is_neutral", False)) else ""
    state = str(row.get("game_state", "pre")).lower()

    if state == "post" and pd.notna(row.get("home_pts")) and pd.notna(row.get("away_pts")):
        tag = f"Final {int(row['away_pts'])}–{int(row['home_pts'])}"
    elif state == "in" and pd.notna(row.get("home_pts")) and pd.notna(row.get("away_pts")):
        tag = f"Live {int(row['away_pts'])}–{int(row['home_pts'])}"
    else:
        tag = str(row.get("tipoff_ct") or "TBD")

    warn = ""
    if state == "pre" and news_alerts:
        h_id = str(row.get("home_team_id") or "")
        a_id = str(row.get("away_team_id") or "")
        if (h_id in news_alerts) or (a_id in news_alerts):
            warn = " ⚠️"

    return f"**{away} {sep} {home}**{neutral_tag}{warn} *({tag})*"


def _format_spread_cell(row: dict[str, Any], graded_info: dict[str, Any] | None = None) -> str:
    s_side = str(row.get("spread_pick_side") or "PASS")
    if s_side == "PASS":
        return "—"

    team = str(row.get("spread_pick_team") or "")
    line_val = float(row.get("spread_pick_line") or 0.0)
    line_str = _fmt_spread(line_val)
    juice = _fmt_odds(row.get("spread_pick_juice")) or str(config.DEFAULT_JUICE)
    edge = float(row.get("spread_edge_pts") or 0.0)
    dog_or_fav = "🛡️ " if line_val > 0 else "⚔️ "
    tier = "⭐" if bool(row.get("is_sweet_spot", False)) else "🎯"

    cell = f"{dog_or_fav}**{team} {line_str}** ({juice}) • `+{edge:.1f}` {tier}"
    if graded_info and graded_info.get("graded"):
        g = _format_graded_inline(
            graded_info.get("spread_result"),
            graded_info.get("spread_units"),
            margin=graded_info.get("spread_cover_margin"),
            clv=graded_info.get("spread_clv"),
            is_ml=False,
        )
        if g:
            cell += f"<br><sub>{g}</sub>"
    return cell


def _format_total_cell(row: dict[str, Any], graded_info: dict[str, Any] | None = None) -> str:
    t_side = str(row.get("total_pick_side") or "PASS")
    if t_side == "PASS":
        return "—"

    line = float(row.get("total_pick_line") or 0.0)
    juice = _fmt_odds(row.get("total_pick_juice")) or str(config.DEFAULT_JUICE)
    edge = float(row.get("total_edge_pts") or 0.0)
    arrow = "🔺 " if t_side == "OVER" else "🔻 "
    signed_edge = f"+{edge:.1f}" if t_side == "OVER" else f"-{edge:.1f}"
    tier = "💎" if edge >= 7.0 else "🔥"

    cell = f"{arrow}**{t_side} {line:.1f}** ({juice}) • `{signed_edge}` {tier}"
    if graded_info and graded_info.get("graded"):
        g = _format_graded_inline(
            graded_info.get("total_result"),
            graded_info.get("total_units"),
            margin=graded_info.get("total_cover_margin"),
            clv=graded_info.get("total_clv"),
            is_ml=False,
        )
        if g:
            cell += f"<br><sub>{g}</sub>"
    return cell


def _format_winner_ml_cell(row: dict[str, Any], graded_info: dict[str, Any] | None = None) -> str:
    ml_side = str(row.get("ml_pick_side") or "PASS")
    if ml_side != "PASS":
        ml_team = str(row.get("ml_pick_team") or "")
        ml_odds_val = row.get("ml_pick_odds")
        ml_odds_str = _fmt_odds(ml_odds_val)
        ml_edge = float(row.get("ml_edge_pct") or 0.0)
        k_u = float(row.get("kelly_stake") or 0.0)
        k_tag = f" ({k_u:.2f}u)" if k_u > 0.0 else ""
        icon = "🐶 " if (ml_odds_val is not None and pd.notna(ml_odds_val) and float(ml_odds_val) > 0) else "⚔️ "
        cell = f"{icon}**{ml_team} ({ml_odds_str})** • `+{ml_edge:.1f}%`{k_tag} 💰"
        if graded_info and graded_info.get("graded"):
            g = _format_graded_inline(
                graded_info.get("ml_result"),
                graded_info.get("ml_units"),
                margin=graded_info.get("ml_win_margin"),
                clv=graded_info.get("ml_clv"),
                is_ml=True,
            )
            if g:
                cell += f"<br><sub>{g}</sub>"
        return cell

    p_margin = float(row.get("proj_home_margin") or 0.0)
    if p_margin >= 0:
        w_name = str(row["home_team_name"])
        w_prob = float(row.get("home_win_prob") or 50.0)
        w_ml = _fmt_odds(row.get("home_ml"))
    else:
        w_name = str(row["away_team_name"])
        w_prob = float(row.get("away_win_prob") or 50.0)
        w_ml = _fmt_odds(row.get("away_ml"))

    crown = "👑 " if w_prob >= 65.0 else ""
    ml_tag = f" ({w_ml})" if w_ml else ""
    return f"{crown}{w_name}{ml_tag} • {w_prob:.0f}%"


def _format_exchange_action(row: dict[str, Any]) -> str:
    venue = str(row.get("venue") or "")
    c_side = str(row.get("contract_side") or "YES").upper()
    target = str(row.get("target_label") or "")
    if "kalshi" in venue.lower():
        return f"`BUY {c_side}` • **{target}**"
    return f"`BUY` **{target}**"


def _build_top_edges_lines(
    upcoming_active_df: pd.DataFrame,
    exchange_df: pd.DataFrame | None = None,
) -> list[str]:
    """Build NBA-style Best Spread, Total, Moneyline & Prediction Market lines."""
    best_spread_txt = "— No qualifying Spread edges remaining today."
    best_total_txt = "— No qualifying Total edges remaining today."
    best_ml_txt = "— No qualifying +EV ML edges remaining today."
    best_ex_txt = "— No qualifying Kalshi/Polymarket Maker edges right now."

    if not upcoming_active_df.empty:
        sp_rows = upcoming_active_df[upcoming_active_df["spread_pick_side"] != "PASS"]
        if not sp_rows.empty:
            r = sp_rows.sort_values(["spread_edge_pts", "spread_edge_pct"], ascending=[False, False]).iloc[0]
            juice = _fmt_odds(r.get("spread_pick_juice")) or str(config.DEFAULT_JUICE)
            line_str = _fmt_spread(r.get("spread_pick_line"))
            edge = float(r.get("spread_edge_pts") or 0.0)
            edge_pct = float(r.get("spread_edge_pct") or 0.0)
            tier = "⭐" if bool(r.get("is_sweet_spot", False)) else "🎯"
            best_spread_txt = f"**{r['spread_pick_team']} {line_str}** ({juice}) • +{edge:.1f} pts ({edge_pct:+.1f}% Edge) {tier}"

        tot_rows = upcoming_active_df[upcoming_active_df["total_pick_side"] != "PASS"]
        if not tot_rows.empty:
            r = tot_rows.sort_values(["total_edge_pts", "total_edge_pct"], ascending=[False, False]).iloc[0]
            juice = _fmt_odds(r.get("total_pick_juice")) or str(config.DEFAULT_JUICE)
            t_side = str(r.get("total_pick_side"))
            line = float(r.get("total_pick_line") or 0.0)
            edge = float(r.get("total_edge_pts") or 0.0)
            edge_pct = float(r.get("total_edge_pct") or 0.0)
            signed = f"+{edge:.1f}" if t_side == "OVER" else f"-{edge:.1f}"
            tier = "💎" if edge >= 7.0 else "🔥"
            matchup = f"{r['away_team_name']}/{r['home_team_name']}"
            best_total_txt = f"**{matchup} {t_side} {line:.1f}** ({juice}) • {signed} pts ({edge_pct:+.1f}% Edge) {tier}"

        ml_rows = upcoming_active_df[upcoming_active_df["ml_pick_side"] != "PASS"]
        if not ml_rows.empty:
            r = ml_rows.sort_values("ml_edge_pct", ascending=False).iloc[0]
            odds_str = _fmt_odds(r.get("ml_pick_odds"))
            ml_edge = float(r.get("ml_edge_pct") or 0.0)
            k_u = float(r.get("kelly_stake") or 0.0)
            k_tag = f" · {k_u:.2f}u Kelly" if k_u > 0.0 else ""
            best_ml_txt = f"**{r['ml_pick_team']} ({odds_str})** (+{ml_edge:.1f}% Edge{k_tag})"

    if exchange_df is not None and not exchange_df.empty:
        r = exchange_df.sort_values(["maker_edge_pct", "taker_edge_pct"], ascending=[False, False]).iloc[0]
        venue = str(r["venue"])
        side_tag = f" `BUY {r['contract_side']}`" if "kalshi" in venue.lower() else ""
        k_u = float(r.get("kelly_units") or 0.0)
        k_tag = f" · {k_u:.2f}u" if k_u > 0.0 else ""
        best_ex_txt = (
            f"**{r['target_label']}** on {venue}{side_tag} @ `{int(r['maker_bid_cents'])}¢` "
            f"(Fair `{float(r['model_fair_pct']):.1f}%` • **+{float(r['maker_edge_pct']):.1f}%** Maker Edge{k_tag})"
        )

    return [
        f"- ⭐ **Best Spread:** {best_spread_txt}",
        f"- 💎 **Best Total:** {best_total_txt}",
        f"- 💰 **Best Moneyline Value:** {best_ml_txt}",
        f"- 🪙 **Best Prediction Market:** {best_ex_txt}",
    ]


def _summarize_prev_day(prev_df: pd.DataFrame) -> str:
    if prev_df.empty:
        return "0W–0L • +0.00u"
    wins = losses = pushes = 0
    net_u = 0.0
    for res_col, u_col in (
        ("spread_result", "spread_units"),
        ("total_result", "total_units"),
        ("ml_result", "ml_units"),
    ):
        sub = prev_df[prev_df[res_col].isin(["WIN", "LOSS", "PUSH"])]
        wins += int((sub[res_col] == "WIN").sum())
        losses += int((sub[res_col] == "LOSS").sum())
        pushes += int((sub[res_col] == "PUSH").sum())
        net_u += float(sub[u_col].fillna(0.0).sum())
    rec = f"{wins}W–{losses}L ({pushes}P)" if pushes else f"{wins}W–{losses}L"
    return f"{rec} • {net_u:+.2f}u"


def render_dashboard(
    pred_df: pd.DataFrame,
    log_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    slate_date_et: str,
    pipeline_alert: str | None = None,
    news_alerts: dict[str, list[str]] | None = None,
    exchange_df: pd.DataFrame | None = None,
) -> str:
    """Build NBA-style CBB dashboard synced to README.md and reports/cbb_signals.md."""
    config.ensure_directories()
    now_ct = get_central_now_str()
    updated_time = " ".join(now_ct.split()[-3:]) if len(now_ct.split()) >= 3 else now_ct
    long_date = _fmt_date_long(slate_date_et)
    perf = compute_live_performance_summary(log_df)

    meta: dict[str, Any] = {}
    if config.MODEL_META_FILE.exists():
        try:
            meta = joblib.load(config.MODEL_META_FILE)
        except Exception:
            meta = {}
    cv = meta.get("cv_metrics") or {}
    model_ver = str(meta.get("model_version", config.MODEL_VERSION))
    w_m = float(meta.get("margin_ridge_weight", 1.0))
    arch_lbl = (
        "Anti-Symmetric RidgeCV"
        if w_m >= 1.0
        else f"Anti-Symmetric Ridge+HGBR ({w_m:.0%}/{1.0 - w_m:.0%})"
    )

    log_by_gid: dict[str, dict[str, Any]] = {}
    if not log_df.empty:
        for r in log_df.to_dict(orient="records"):
            log_by_gid[str(r["game_id"])] = r

    total_games = int(len(pred_df)) if not pred_df.empty else 0

    if not pred_df.empty:
        is_pre = pred_df["game_state"].astype(str).str.lower() == "pre"
        is_active = pred_df["has_active_pick"] == True  # noqa: E712

        upcoming_active_df = (
            pred_df[is_pre & is_active]
            .sort_values(["tipoff_utc", "max_edge_score", "game_id"], ascending=[True, False, True])
            .copy()
        )
        live_finished_df = (
            pred_df[~is_pre]
            .sort_values(["has_active_pick", "tipoff_utc", "game_id"], ascending=[False, True, True])
            .copy()
        )
        full_math_df = pred_df.sort_values(
            ["has_active_pick", "tipoff_utc", "game_id"], ascending=[False, True, True]
        ).copy()
    else:
        upcoming_active_df = pd.DataFrame()
        live_finished_df = pd.DataFrame()
        full_math_df = pd.DataFrame()

    team_name_map: dict[str, str] = {}
    game_team_ids: dict[str, tuple[str, str]] = {}
    if not pred_df.empty:
        for r in pred_df[
            ["game_id", "home_team_id", "home_team_name", "away_team_id", "away_team_name"]
        ].to_dict(orient="records"):
            h_id = str(r["home_team_id"])
            a_id = str(r["away_team_id"])
            team_name_map[h_id] = str(r["home_team_name"])
            team_name_map[a_id] = str(r["away_team_name"])
            game_team_ids[str(r["game_id"])] = (h_id, a_id)

    n_ex = int(len(exchange_df)) if exchange_df is not None and not exchange_df.empty else 0
    lines: list[str] = []

    # 1. Header Banner
    lines.append("# 🏀 NCAA D-I Basketball Quantitative Dashboard")
    status_tag = f"⚠️ **ALERT:** {pipeline_alert}" if pipeline_alert else "🟢 **LIVE**"
    ex_tag = f" • {n_ex} Exchange" if n_ex > 0 else ""
    lines.append(
        f"{status_tag} &nbsp;|&nbsp; **{long_date}** &nbsp;|&nbsp; **Updated:** {updated_time} &nbsp;|&nbsp; "
        f"**Slate:** {total_games} Games ({len(upcoming_active_df)} Active{ex_tag})"
    )
    lines.append("")
    lines.append(
        f"*Real 2026–27 ESPN Box Scores • {arch_lbl} (`{model_ver}`) • "
        "Multi-Source Injuries, Steam Guard, OT-Mixture & Kalshi/Polymarket Limits*"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # 2. Live Performance & P&L Table
    since_tag = f" (Since {perf['start_date']})" if perf.get("start_date") else ""
    lines.append(f"### 📈 Live Model Performance & P&L{since_tag}")
    lines.append("")
    lines.append("| Model Segment | Record | Win % | Net Profit | ROI | Avg CLV |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    segments = (
        (f"⭐ **Sweet Spot Spreads ({config.SWEET_SPOT_EDGE_MIN:.1f}–{config.SWEET_SPOT_EDGE_MAX:.1f})**", "sweet_spot"),
        ("🛡️ **All Spreads ATS**", "all_spreads"),
        ("🔺 **Dedicated Totals**", "totals"),
        ("🐶 **+EV Moneylines**", "moneylines"),
    )
    for label, key in segments:
        b = perf[key]
        lines.append(
            f"| {label} | **{b['record']}** | **{b['win_pct']}** | **{b['units']}** | **{b['roi']}** | {b.get('avg_clv', '—')} |"
        )
    lines.append("")

    live_s_mae = f"{perf['live_spread_mae']:.2f}" if perf["live_spread_mae"] is not None else "—"
    live_t_mae = f"{perf['live_total_mae']:.2f}" if perf["live_total_mae"] is not None else "—"
    cv_s_mae = f"{cv['spread_mae']:.2f}" if "spread_mae" in cv else "—"
    cv_t_mae = f"{cv['total_mae']:.2f}" if "total_mae" in cv else "—"
    cv_win = f"{cv['winner_acc'] * 100.0:.1f}%" if "winner_acc" in cv else "—"
    n_train = meta.get("n_train_games", 0)
    lines.append(
        f"*(Audited: {perf['n_graded_games']} games • Outright Winners: {perf['su_wins']}W–{perf['su_losses']}L [{perf['su_pct']}] "
        f"• Live Error: {live_s_mae} / {live_t_mae} pts • OOS CV: {cv_win} SU [{cv_s_mae}/{cv_t_mae}] across {n_train:,} games)*"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # 3. Today's Top Edges
    lines.append("### ⚡ Today's Top Edges")
    lines.extend(_build_top_edges_lines(upcoming_active_df, exchange_df=exchange_df))
    lines.append("")

    # 4. Today's Action Board (Sportsbooks)
    lines.append("### 🎯 Today's Action Board (Upcoming Active Plays)")
    lines.append("")
    if upcoming_active_df.empty:
        lines.append("_No unstarted qualifying plays remaining right now. Check Live & Finished or Full Math drawers below._")
    else:
        lines.append("| Matchup (CT) | Spread Play (Juice) | Total Play (Juice) | Winner & Book ML |")
        lines.append("| :--- | :--- | :--- | :---: |")
        for row in upcoming_active_df.to_dict(orient="records"):
            lines.append(
                f"| {_format_matchup_cell(row, news_alerts=news_alerts)} "
                f"| {_format_spread_cell(row)} "
                f"| {_format_total_cell(row)} "
                f"| {_format_winner_ml_cell(row)} |"
            )
    lines.append("")
    lines.append(
        f"> **Legend:** ⭐ Sweet Spot ({config.SWEET_SPOT_EDGE_MIN:.1f}–{config.SWEET_SPOT_EDGE_MAX:.1f}, ≤{config.SWEET_SPOT_MAX_BOOK_SPREAD:.0f}) • "
        f"🎯 Value Spread ({config.SPREAD_EDGE_THRESHOLD:.1f}+, cap {config.SPREAD_MAX_SANE_EDGE:.1f}) • "
        f"💎 Diamond Total (7.0+) • 🔥 Strong Total ({config.TOTAL_EDGE_THRESHOLD:.1f}–6.9) • "
        "🛡️ Dog Pts • ⚔️ Fav Pts • 🔺 Over • 🔻 Under • 💰 +EV ML • ⚠️ News Watch • `—` Pass"
    )
    lines.append("")

    # 4.5. Kalshi & Polymarket Maker Limit Targets
    lines.append("### 🪙 Prediction Market Maker Limit Targets (Kalshi & Polymarket US)")
    lines.append("")
    if exchange_df is None or exchange_df.empty:
        lines.append("_No qualifying ≥3.5% fee-adjusted Maker limit targets across open Kalshi/Polymarket CBB markets right now._")
    else:
        top_ex = exchange_df.head(20)
        lines.append(
            "| Matchup (CT) | Venue & Contract | Order Ticket | Anchor / Model | Quote (Bid/Ask) | Maker Bid (Max) | Net Edge (Maker / Taker) |"
        )
        lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :--- |")
        for r in top_ex.to_dict(orient="records"):
            gid = str(r.get("game_id") or "")
            tids = game_team_ids.get(gid, ("", ""))
            warn = " ⚠️" if (news_alerts and (tids[0] in news_alerts or tids[1] in news_alerts)) else ""
            pin = " 📌" if bool(r.get("overlaps_book", False)) else ""
            match_cell = f"**{r['matchup']}**{warn}{pin} *({r['tipoff_ct']})*"

            raw_ticker = str(r.get("ticker") or "").split("::", 1)[0]
            mtype_lbl = str(r.get("market_type") or "").title()
            venue_cell = f"**{r['venue']}** ({mtype_lbl})<br><sub>`{raw_ticker}`</sub>"

            action_cell = _format_exchange_action(r)
            anchor_cell = f"{r['book_ref']} • **{float(r['model_fair_pct']):.1f}%**"
            quote_cell = f"`{int(r['bid_cents'])}¢ / {int(r['ask_cents'])}¢`"

            k_u = float(r.get("kelly_units") or 0.0)
            k_tag = f" • {k_u:.2f}u" if k_u > 0.0 else ""
            limit_cell = f"**`{int(r['maker_bid_cents'])}¢`** *(max {int(r['max_bid_cents'])}¢)*{k_tag}"

            m_edge = float(r["maker_edge_pct"])
            t_edge = float(r["taker_edge_pct"])
            mode = str(r.get("exec_mode") or "MAKER LIMIT")
            badge = "🟢" if mode == "TAKER / LIMIT" else "🟡"
            edge_cell = f"{badge} **`+{m_edge:.1f}%`** *(Taker `{t_edge:+.1f}%` • {mode})*"

            lines.append(
                f"| {match_cell} | {venue_cell} | {action_cell} | {anchor_cell} "
                f"| {quote_cell} | {limit_cell} | {edge_cell} |"
            )
        if len(exchange_df) > 20:
            lines.append("")
            lines.append(f"*(Showing top 20 of {len(exchange_df)} qualifying contracts sorted by net Maker edge.)*")
        lines.append("")
        lines.append(
            "> **Execution Guide:** 🟢 `TAKER / LIMIT` clears net edge even crossing the Ask (post fee) • "
            "🟡 `MAKER LIMIT` requires resting a passive limit at `Maker Bid` (do **not** cross the Ask) • "
            "Kalshi Maker fee `0.0175*p*(1-p)` & Polymarket US Maker `$0.00` factored in • 📌 Same side as Sportsbook Action Board"
        )
    lines.append("")
    lines.append("---")
    lines.append("")

    # 5. Live & Finished Today Drawer
    n_lf_active = int((live_finished_df["has_active_pick"] == True).sum()) if not live_finished_df.empty else 0  # noqa: E712
    g_word = "Game" if len(live_finished_df) == 1 else "Games"
    p_word = "Play" if n_lf_active == 1 else "Plays"
    lines.append("<details>")
    lines.append(
        f"<summary><b>🔴 Live & Finished Today ({len(live_finished_df)} {g_word} • {n_lf_active} Active {p_word})</b></summary>"
    )
    lines.append("")
    if live_finished_df.empty:
        lines.append("_No games have tipped off yet today._")
    else:
        lines.append("| Matchup & Score | Spread Play | Total Play | Winner & Book ML |")
        lines.append("| :--- | :--- | :--- | :---: |")
        for row in live_finished_df.to_dict(orient="records"):
            gid = str(row["game_id"])
            g_info = log_by_gid.get(gid)
            lines.append(
                f"| {_format_matchup_cell(row)} "
                f"| {_format_spread_cell(row, graded_info=g_info)} "
                f"| {_format_total_cell(row, graded_info=g_info)} "
                f"| {_format_winner_ml_cell(row, graded_info=g_info)} |"
            )
    lines.append("")
    lines.append("</details>")
    lines.append("")

    # 6. Previous Slate Results Drawer
    prev_date, prev_df = get_previous_slate_results(log_df, slate_date_et)
    lines.append("<details>")
    if prev_date is None or prev_df.empty:
        lines.append("<summary><b>📅 Previous Slate Results (Pending)</b></summary>")
        lines.append("")
        lines.append("_Awaiting first completed prior-day slate for automated grading._")
    else:
        prev_summary = _summarize_prev_day(prev_df)
        lines.append(f"<summary><b>📅 Previous Slate Results ({prev_date} • {prev_summary})</b></summary>")
        lines.append("")
        lines.append("| Matchup | Final Score | Spread | Total | ML / Winner |")
        lines.append("| :--- | :---: | :--- | :--- | :--- |")
        for row in prev_df.to_dict(orient="records"):
            sep = "vs" if row.get("is_neutral") else "@"
            matchup = f"**{row['away_team_name']} {sep} {row['home_team_name']}**"
            if pd.notna(row.get("actual_home_pts")) and pd.notna(row.get("actual_away_pts")):
                a_pt = int(row["actual_away_pts"])
                h_pt = int(row["actual_home_pts"])
                score = f"{row['away_team_name']} {a_pt} – {row['home_team_name']} {h_pt}"
                su_winner = str(row["home_team_name"] if h_pt > a_pt else row["away_team_name"])
                pred_winner = str(
                    row["home_team_name"] if float(row.get("proj_home_margin") or 0.0) >= 0 else row["away_team_name"]
                )
                su_icon = "✅" if su_winner == pred_winner else "❌"
                su_str = f"{su_icon} {pred_winner}"
            else:
                score = "Pending"
                su_str = "—"

            sb = _format_graded_inline(
                row.get("spread_result"),
                row.get("spread_units"),
                margin=row.get("spread_cover_margin"),
                clv=row.get("spread_clv"),
                is_ml=False,
            )
            sp_cell = f"{sb.split()[0]} {row['spread_pick_team']} {_fmt_spread(row['spread_pick_line'])} • {sb.split(' ', 1)[1]}" if sb else "—"

            tb = _format_graded_inline(
                row.get("total_result"),
                row.get("total_units"),
                margin=row.get("total_cover_margin"),
                clv=row.get("total_clv"),
                is_ml=False,
            )
            tot_cell = f"{tb.split()[0]} {row['total_pick_side']} {float(row['total_pick_line']):.1f} • {tb.split(' ', 1)[1]}" if tb else "—"

            mb = _format_graded_inline(
                row.get("ml_result"),
                row.get("ml_units"),
                margin=row.get("ml_win_margin"),
                clv=row.get("ml_clv"),
                is_ml=True,
            )
            ml_cell = f"{mb.split()[0]} {row['ml_pick_team']} {_fmt_odds(row['ml_pick_odds'])} • {mb.split(' ', 1)[1]}" if mb else su_str

            lines.append(f"| {matchup} | {score} | {sp_cell} | {tot_cell} | {ml_cell} |")
    lines.append("")
    lines.append("</details>")
    lines.append("")

    # 7. Active Injuries, Rotation DNP & News Watch Drawer
    inj_count = int(len(inj_df)) if inj_df is not None and not inj_df.empty else 0
    news_count = sum(len(v) for v in (news_alerts or {}).values())
    news_tag = f" • {news_count} News Alert{'s' if news_count != 1 else ''}" if news_count > 0 else ""
    lines.append("<details>")
    lines.append(f"<summary><b>🚨 Active Injuries & Rotation Watch ({inj_count} Listed{news_tag})</b></summary>")
    lines.append("")
    if (inj_df is None or inj_df.empty) and not news_alerts:
        lines.append("_No active Out/Doubtful injuries, rotation DNP watches, or news alerts affecting today's D-I slate._")
    else:
        if inj_df is not None and not inj_df.empty:
            lines.append("| Team / Player | Status | Model Impact & Season Stats |")
            lines.append("| :--- | :---: | :--- |")
            for r in inj_df.sort_values(["is_ghost", "impact_pts"], ascending=[True, False]).to_dict(
                orient="records"
            ):
                t_id = str(r["team_id"])
                t_name = team_name_map.get(t_id, t_id)
                imp_val = float(r.get("impact_pts") or 0.0)
                if r.get("is_ghost"):
                    tag = "Ghost / Cleared (0.0)"
                elif imp_val <= 0.0:
                    tag = "Watch Only (0.0)"
                else:
                    tag = f"**-{imp_val:.2f} pts**"
                apg_str = f" / {float(r.get('apg_14d') or 0.0):.1f}a" if "apg_14d" in r else ""
                stats_szn = f"{float(r.get('mpg_14d') or 0.0):.1f}m / {float(r.get('ppg_14d') or 0.0):.1f}p{apg_str}"
                lines.append(
                    f"| **{t_name}** — {r.get('athlete_name', 'Player')} "
                    f"| {r.get('status_clean', '')} "
                    f"| {tag} ({stats_szn}) |"
                )

        if news_alerts:
            lines.append("")
            lines.append("**⚠️ Active-Pick News Watch (48h Injury / Illness Headlines — Verify Before Betting):**")
            lines.append("")
            for tid, headlines in news_alerts.items():
                t_name = team_name_map.get(str(tid), str(tid))
                for hl in headlines:
                    lines.append(f"- **{t_name}:** {hl}")
    lines.append("")
    lines.append("</details>")
    lines.append("")

    # 8. Full Model Math, Projections & Real Book Odds Drawer
    lines.append("<details>")
    lines.append(f"<summary><b>🔬 Full Model Math, Projections & Real Book Odds ({total_games} Games)</b></summary>")
    lines.append("")
    if full_math_df.empty:
        lines.append("_No games scheduled on today's D-I slate._")
    else:
        lines.append(
            "| Matchup | Proj Score | Model Total | Book Total | Total Edge | Model Spread | Book Spread | Book ML (A/H) | Home Win % |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for row in full_math_df.to_dict(orient="records"):
            away = str(row["away_team_name"])
            home = str(row["home_team_name"])
            sep = "vs" if bool(row.get("is_neutral", False)) else "@"
            n_tag = " (N)" if bool(row.get("is_neutral", False)) else ""
            matchup = f"**{away} {sep} {home}**{n_tag}"

            p_away = float(row.get("proj_away_pts") or 0.0)
            p_home = float(row.get("proj_home_pts") or 0.0)
            p_tot = float(row.get("proj_total_pts") or 0.0)
            p_marg = float(row.get("proj_home_margin") or 0.0)

            b_tot_val = row.get("book_total")
            if pd.notna(b_tot_val):
                b_tot_f = float(b_tot_val)
                b_tot_str = f"{b_tot_f:.1f}"
                t_diff = p_tot - b_tot_f
                if t_diff >= config.TOTAL_EDGE_THRESHOLD:
                    tot_edge_str = f"**Over +{t_diff:.1f}**"
                elif t_diff <= -config.TOTAL_EDGE_THRESHOLD:
                    tot_edge_str = f"**Under {t_diff:.1f}**"
                else:
                    tot_edge_str = f"Over +{t_diff:.1f}" if t_diff >= 0 else f"Under {t_diff:.1f}"
            else:
                b_tot_str = "—"
                tot_edge_str = "—"

            mod_sp_str = _fmt_fav_spread(home, away, -p_marg)
            b_sp_str = _fmt_fav_spread(home, away, row.get("book_spread"))
            fnote = f" *({row['filter_note']})*" if row.get("filter_note") else ""

            a_ml = _fmt_odds(row.get("away_ml")) or "—"
            h_ml = _fmt_odds(row.get("home_ml")) or "—"
            ml_pair = f"`{a_ml} / {h_ml}`"
            h_wp = float(row.get("home_win_prob") or 50.0)

            lines.append(
                f"| {matchup} | {p_away:.1f} - {p_home:.1f} | {p_tot:.1f} | {b_tot_str} | {tot_edge_str} "
                f"| {mod_sp_str} | {b_sp_str}{fnote} | {ml_pair} | {h_wp:.1f}% |"
            )
    lines.append("")
    lines.append("</details>")

    markdown_text = "\n".join(lines).strip() + "\n"
    config.SIGNALS_REPORT_FILE.write_text(markdown_text, encoding="utf-8")
    config.README_FILE.write_text(markdown_text, encoding="utf-8")
    logger.info(
        "Synced dashboard to %s and %s (%d upcoming active, %d live/final, %d exchange).",
        config.README_FILE,
        config.SIGNALS_REPORT_FILE,
        len(upcoming_active_df),
        len(live_finished_df),
        n_ex,
    )
    return markdown_text
