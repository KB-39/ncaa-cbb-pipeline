# Audit Part 4 — Dashboard UI, CV Metadata & Graded CSV
Generated: Dec 28, 2026 10:23 PM CST

### File: `signals.py`
```python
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
```

## Model Metadata & Regime-Pure Nested Walk-Forward CV (`models/model_meta.pkl`)
```json
{
  "schema_rev": 11,
  "model_version": "5.2-production",
  "total_target_mode": "reg_era_centered",
  "n_sigma_features": 6,
  "apply_cv_resid_bias_live": false,
  "ot_model": {
    "base_prob": 0.085,
    "scale_margin": 10.0,
    "avg_added_pts": 16.5,
    "extra_sigma": 6.5
  },
  "n_train_games": 11837,
  "latest_game_date": "2026-12-28",
  "trained_at_ct": "Dec 28, 2026 6:44 PM CST",
  "margin_feature_cols": [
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
    "fatigue_7d_diff"
  ],
  "total_feature_cols": [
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
    "sample_maturity"
  ],
  "margin_ridge_weight": 1.0,
  "total_ridge_weight": 1.0,
  "spread_resid_mean": -0.2123,
  "spread_resid_mean_home": -0.2123,
  "spread_resid_mean_neutral": 0.0,
  "spread_resid_mean_global": -0.2547,
  "spread_resid_std": 11.7354,
  "spread_rmse_raw": 11.7373,
  "spread_sigma": 11.7354,
  "spread_sigma_model": {
    "intercept": 11.23269,
    "coef": [
      0.9076,
      0.73245,
      0.58695,
      0.46476,
      0.04859,
      0.62816
    ],
    "lo": 9.0,
    "hi": 15.5
  },
  "total_resid_mean": 0.461,
  "total_reg_resid_mean": 0.0259,
  "total_resid_std": 16.1061,
  "total_rmse_raw": 17.0331,
  "total_sigma": 16.1061,
  "total_sigma_model": {
    "intercept": 16.5732,
    "coef": [
      0.07301,
      1.05102,
      0.31653,
      -0.16633,
      -0.48173,
      0.21787
    ],
    "lo": 11.5,
    "hi": 19.5
  },
  "cv_metrics": {
    "n_oos_games": 6726,
    "val_start_date": "2025-11-13",
    "val_end_date": "2026-12-28",
    "spread_mae": 9.27,
    "ridge_only_spread_mae": 9.27,
    "nested_spread_mae": 9.27,
    "total_mae": 13.46,
    "ridge_only_total_mae": 13.46,
    "nested_total_mae": 13.46,
    "total_reg_mae": 12.85,
    "total_final_bias": 0.461,
    "total_reg_bias": 0.026,
    "winner_acc": 0.7181,
    "log_loss": 0.5283,
    "brier_score": 0.1799
  },
  "cv_folds": [
    {
      "fold": 1,
      "regime": "S2026 Early",
      "start_date": "2025-11-13",
      "end_date": "2025-12-16",
      "n_train": 5111,
      "n_val": 1162,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 9.72,
      "nested_spread_mae": 9.72,
      "ridge_total_mae": 13.37,
      "nested_total_mae": 13.37
    },
    {
      "fold": 2,
      "regime": "S2026 Early",
      "start_date": "2025-12-17",
      "end_date": "2026-01-22",
      "n_train": 6273,
      "n_val": 1492,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 9.06,
      "nested_spread_mae": 9.06,
      "ridge_total_mae": 13.74,
      "nested_total_mae": 13.74
    },
    {
      "fold": 3,
      "regime": "S2026 Late",
      "start_date": "2026-01-23",
      "end_date": "2026-02-09",
      "n_train": 7765,
      "n_val": 860,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 8.89,
      "nested_spread_mae": 8.89,
      "ridge_total_mae": 13.59,
      "nested_total_mae": 13.59
    },
    {
      "fold": 4,
      "regime": "S2026 Late",
      "start_date": "2026-02-10",
      "end_date": "2026-02-26",
      "n_train": 8625,
      "n_val": 810,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 8.61,
      "nested_spread_mae": 8.61,
      "ridge_total_mae": 13.3,
      "nested_total_mae": 13.3
    },
    {
      "fold": 5,
      "regime": "S2026 Late",
      "start_date": "2026-02-27",
      "end_date": "2026-03-15",
      "n_train": 9435,
      "n_val": 684,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 9.01,
      "nested_spread_mae": 9.01,
      "ridge_total_mae": 13.28,
      "nested_total_mae": 13.28
    },
    {
      "fold": 6,
      "regime": "S2026 Late",
      "start_date": "2026-03-17",
      "end_date": "2026-04-06",
      "n_train": 10119,
      "n_val": 105,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 9.51,
      "nested_spread_mae": 9.51,
      "ridge_total_mae": 11.89,
      "nested_total_mae": 11.89
    },
    {
      "fold": 7,
      "regime": "S2027 Active",
      "start_date": "2026-11-12",
      "end_date": "2026-12-28",
      "n_train": 10224,
      "n_val": 1613,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 9.77,
      "nested_spread_mae": 9.77,
      "ridge_total_mae": 13.45,
      "nested_total_mae": 13.45
    }
  ],
  "ridge_alpha_grid": {
    "min_alpha": 3.1622776601683795,
    "max_alpha": 31622.776601683792,
    "n_grid": 49,
    "sample_alphas": [
      3.1623,
      14.678,
      68.1292,
      316.2278,
      1467.7993,
      6812.9207,
      31622.7766
    ],
    "margin": 3.1623,
    "total": 3.1623
  }
}
```

## Forward Projections & Graded Logs (`data/historical_projections.csv`)
Total logged rows: 785 (showing latest 60)
```csv
game_date,model_version,game_state,away_team_name,home_team_name,proj_home_margin,proj_total_pts,book_spread,book_total,odds_provider,lines_captured,spread_pick_side,spread_pick_line,spread_edge_pts,spread_cover_prob,spread_edge_pct,is_sweet_spot,total_pick_side,total_pick_line,total_edge_pts,total_cover_prob,total_edge_pct,ml_pick_side,ml_pick_odds,ml_edge_pct,ml_model_prob,actual_away_pts,actual_home_pts,spread_result,spread_units,spread_cover_margin,total_result,total_units,total_cover_margin,ml_result,ml_units,ml_win_margin,spread_clv,total_clv,ml_clv,graded
2026-12-22,5.2-production,post,Providence,Villanova,-0.08,141.9,-1.5,144.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,64.0,73.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Stonehill,Boston College,21.37,133.79,-23.5,132.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,55.0,57.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,C Michigan,Arkansas,25.92,155.03,-29.5,156.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,57.0,88.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Wright St,Miami OH,2.25,154.91,-4.5,161.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,61.0,70.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Furman,ETSU,3.03,146.56,-1.5,146.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,84.0,86.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Samford,Chattanooga,1.92,152.54,-3.5,149.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,78.0,74.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,FDU,Indiana,35.47,150.97,-34.5,149.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,61.0,92.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Saint Joseph's,Penn State,1.11,147.29,1.5,147.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,66.0,55.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,South Florida,Charleston,-5.33,170.91,2.5,172.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,86.0,81.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Bryant,George Mason,19.12,132.62,-18.5,133.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,63.0,77.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Morgan St,VCU,34.08,149.93,-35.5,156.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,71.0,100.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Longwood,Georgia Tech,6.72,164.33,-10.5,164.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,74.0,84.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Elon,Radford,-1.48,141.96,-1.5,145.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,73.0,77.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Marist,Cincinnati,27.63,133.35,-29.5,133.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,55.0,73.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,S Illinois,Drake,0.27,147.39,-4.5,148.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,70.0,79.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Temple,Princeton,2.85,148.37,-1.5,146.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,78.0,67.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Santa Barbara,Fresno St,-9.65,147.0,4.5,144.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,56.0,68.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,UC San Diego,San José St,14.15,149.89,-7.5,150.5,Draft Kings,True,HOME,-7.5,6.52,58.6,5.8,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,67.0,83.0,WIN,0.8929,8.5,,,,,,,0.0,,,True
2026-12-22,5.2-production,post,Mercer,Tennessee Tech,14.18,178.22,-13.5,180.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,86.0,95.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Canisius,DePaul,30.78,141.52,-35.5,140.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,44.0,81.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,UMBC,Grand Canyon,22.61,150.31,-28.5,151.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,54.0,94.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Little Rock,Memphis,20.69,162.39,-16.5,163.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,67.0,102.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Hou Christian,TCU,21.1,149.62,-23.5,146.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,79.0,99.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Chicago St,Missouri,22.19,140.89,-28.5,142.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,48.0,71.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,St Thomas,Stanford,6.49,143.31,-9.5,142.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,59.0,72.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Purdue FW,Wisconsin,25.42,144.28,-25.5,142.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,40.0,71.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Oklahoma,SMU,4.3,147.95,-3.5,145.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,51.0,73.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Creighton,Xavier,2.97,159.08,-4.5,160.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,65.0,71.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Lehigh,Auburn,29.66,147.78,-29.5,148.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,59.0,90.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Harvard,Saint Mary's,24.25,141.73,-17.5,140.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,72.0,87.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,La Salle,BYU,25.03,158.47,-27.5,160.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,49.0,78.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Southern Utah,Utah,11.72,142.22,-15.5,147.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,UNDER,148.5,6.45,56.4,4.3,PASS,,0.0,,58.0,68.0,,,,WIN,0.9174,22.5,,,,,1.0,,True
2026-12-22,5.2-production,post,Evansville,Valparaiso,12.97,148.63,-10.5,149.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,75.0,82.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,UC Davis,Seattle U,18.8,141.93,-16.5,141.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,71.0,85.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Pacific,Sacramento St,1.6,143.51,1.5,146.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,83.0,75.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Cal Poly,UNLV,11.72,158.3,-11.5,168.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,89.0,92.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,N Dakota St,CSU Northridge,7.06,167.98,-5.5,165.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,74.0,90.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Washington St,E Washington,-6.55,146.62,4.5,148.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,65.0,59.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,W Michigan,USC,20.69,147.34,-22.5,149.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,62.0,82.0,,,,,,,,,,,,,True
2026-12-22,5.2-production,post,Alabama St,Hawai'i,21.02,140.56,-22.5,135.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,67.0,79.0,,,,,,,,,,,,,True
2026-12-23,5.2-production,post,NJIT,Wagner,4.34,130.34,-3.5,130.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,69.0,71.0,,,,,,,,,,,,,True
2026-12-23,5.2-production,post,Ohio,Robert Morris,-8.45,144.67,6.5,148.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,92.0,74.0,,,,,,,,,,,,,True
2026-12-23,5.2-production,post,Georgetown,UConn,19.41,153.21,-13.5,144.5,Draft Kings,True,HOME,-13.5,5.91,57.9,4.2,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,63.0,87.0,WIN,0.8621,10.5,,,,,,,0.0,,,True
2026-12-23,5.2-production,post,New Mexico,Boise St,1.62,162.78,3.5,162.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,73.0,61.0,,,,,,,,,,,,,True
2026-12-23,5.2-production,post,Santa Clara,Oregon St,4.46,166.96,-2.5,167.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,100.0,85.0,,,,,,,,,,,,,True
2026-12-23,5.2-production,post,Marquette,Butler,-12.09,144.94,8.5,145.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,80.0,77.0,,,,,,,,,,,,,True
2026-12-23,5.2-production,post,SE Louisiana,Dayton,14.21,141.89,-16.5,142.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,54.0,71.0,,,,,,,,,,,,,True
2026-12-23,5.2-production,post,St John's,Seton Hall,-4.14,143.09,7.5,140.5,DraftKings,True,HOME,8.5,4.32,56.6,4.2,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,75.0,68.0,WIN,0.9091,1.5,,,,,,,1.0,,,True
2026-12-23,5.2-production,post,Idaho,Arizona St,18.47,146.05,-21.5,145.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,60.0,72.0,,,,,,,,,,,,,True
2026-12-28,5.2-production,post,Charleston So,Old Dominion,15.49,144.59,-12.5,145.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,83.0,84.0,,,,,,,,,,,,,True
2026-12-28,5.2-production,post,Gardner-Webb,Kentucky,26.35,144.53,-29.5,146.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,60.0,73.0,,,,,,,,,,,,,True
2026-12-28,5.2-production,post,Jackson St,Ole Miss,33.57,142.27,-33.5,140.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,49.0,94.0,,,,,,,,,,,,,True
2026-12-28,5.2-production,post,Campbell,Mississippi St,14.2,152.01,-18.5,152.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,67.0,89.0,,,,,,,,,,,,,True
2026-12-28,5.2-production,post,Stetson,C Arkansas,17.28,152.36,-13.5,156.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,77.0,79.0,,,,,,,,,,,,,True
2026-12-28,5.2-production,post,Miss Valley St,Texas Tech,29.43,134.03,-37.5,133.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,55.0,93.0,,,,,,,,,,,,,True
2026-12-28,5.2-production,post,UL Monroe,Oklahoma,23.23,142.25,-27.5,143.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,60.0,69.0,,,,,,,,,,,,,True
2026-12-28,5.2-production,post,Washington St,LSU,19.84,149.22,-19.5,151.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,63.0,86.0,,,,,,,,,,,,,True
2026-12-28,5.2-production,post,West Florida,Tarleton St,6.34,139.74,-7.5,138.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,70.0,77.0,,,,,,,,,,,,,True
2026-12-28,5.2-production,post,Incarnate Word,Arizona,36.32,154.98,-36.5,152.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,61.0,91.0,,,,,,,,,,,,,True
2026-12-28,5.2-production,in,Cornell,Washington,15.98,159.94,-16.5,162.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,34.0,59.0,,,,,,,,,,,,,False
```
