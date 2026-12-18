# Audit Part 4 — Dashboard UI, CV Metadata & Graded CSV
Generated: Dec 17, 2026 7:41 PM CST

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


def _format_matchup_cell(row: dict[str, Any]) -> str:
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

    return f"**{away} {sep} {home}**{neutral_tag} *({tag})*"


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
    tier = "💎" if edge >= 8.0 else "🔥"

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
        icon = "🐶 " if (ml_odds_val is not None and pd.notna(ml_odds_val) and float(ml_odds_val) > 0) else "⚔️ "
        cell = f"{icon}**{ml_team} ({ml_odds_str})** • `+{ml_edge:.1f}%` 💰"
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


def _build_top_edges_lines(upcoming_active_df: pd.DataFrame) -> list[str]:
    """Build NBA-style Best Spread, Best Total, and Best Moneyline Value lines."""
    best_spread_txt = "— No qualifying Spread edges remaining today."
    best_total_txt = "— No qualifying Total edges remaining today."
    best_ml_txt = "— No qualifying +EV ML edges remaining today."

    if upcoming_active_df.empty:
        return [
            f"- ⭐ **Best Spread:** {best_spread_txt}",
            f"- 💎 **Best Total:** {best_total_txt}",
            f"- 💰 **Best Moneyline Value:** {best_ml_txt}",
        ]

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
        tier = "💎" if edge >= 8.0 else "🔥"
        matchup = f"{r['away_team_name']}/{r['home_team_name']}"
        best_total_txt = f"**{matchup} {t_side} {line:.1f}** ({juice}) • {signed} pts ({edge_pct:+.1f}% Edge) {tier}"

    ml_rows = upcoming_active_df[upcoming_active_df["ml_pick_side"] != "PASS"]
    if not ml_rows.empty:
        r = ml_rows.sort_values("ml_edge_pct", ascending=False).iloc[0]
        odds_str = _fmt_odds(r.get("ml_pick_odds"))
        ml_edge = float(r.get("ml_edge_pct") or 0.0)
        best_ml_txt = f"**{r['ml_pick_team']} ({odds_str})** (+{ml_edge:.1f}% Edge)"

    return [
        f"- ⭐ **Best Spread:** {best_spread_txt}",
        f"- 💎 **Best Total:** {best_total_txt}",
        f"- 💰 **Best Moneyline Value:** {best_ml_txt}",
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
    if not pred_df.empty:
        for r in pred_df[["home_team_id", "home_team_name", "away_team_id", "away_team_name"]].to_dict(
            orient="records"
        ):
            team_name_map[str(r["home_team_id"])] = str(r["home_team_name"])
            team_name_map[str(r["away_team_id"])] = str(r["away_team_name"])

    lines: list[str] = []

    # 1. Header Banner
    lines.append("# 🏀 NCAA D-I Basketball Quantitative Dashboard")
    status_tag = f"⚠️ **ALERT:** {pipeline_alert}" if pipeline_alert else "🟢 **LIVE**"
    lines.append(
        f"{status_tag} &nbsp;|&nbsp; **{long_date}** &nbsp;|&nbsp; **Updated:** {updated_time} &nbsp;|&nbsp; "
        f"**Slate:** {total_games} Games ({len(upcoming_active_df)} Active)"
    )
    lines.append("")
    lines.append(
        f"*Real 2026–27 ESPN Box Scores • {arch_lbl} (`{model_ver}`) • "
        "Shot-Quality & 3P-Luck SOS • Heteroscedastic σ*"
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
    lines.extend(_build_top_edges_lines(upcoming_active_df))
    lines.append("")

    # 4. Today's Action Board
    lines.append("### 🎯 Today's Action Board (Upcoming Active Plays)")
    lines.append("")
    if upcoming_active_df.empty:
        lines.append("_No unstarted qualifying plays remaining right now. Check Live & Finished or Full Math drawers below._")
    else:
        lines.append("| Matchup (CT) | Spread Play (Juice) | Total Play (Juice) | Winner & Book ML |")
        lines.append("| :--- | :--- | :--- | :---: |")
        for row in upcoming_active_df.to_dict(orient="records"):
            lines.append(
                f"| {_format_matchup_cell(row)} "
                f"| {_format_spread_cell(row)} "
                f"| {_format_total_cell(row)} "
                f"| {_format_winner_ml_cell(row)} |"
            )
    lines.append("")
    lines.append(
        f"> **Legend:** ⭐ Sweet Spot ({config.SWEET_SPOT_EDGE_MIN:.1f}–{config.SWEET_SPOT_EDGE_MAX:.1f}, ≤{config.SWEET_SPOT_MAX_BOOK_SPREAD:.0f}) • "
        f"🎯 Value Spread ({config.SPREAD_EDGE_THRESHOLD:.1f}+, cap {config.SPREAD_MAX_SANE_EDGE:.1f}) • "
        f"💎 Diamond Total (8.0+) • 🔥 Strong Total ({config.TOTAL_EDGE_THRESHOLD:.1f}–7.9) • "
        "🛡️ Dog Pts • ⚔️ Fav Pts • 🔺 Over • 🔻 Under • 💰 +EV ML • `—` Pass"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # 5. Live & Finished Today Drawer
    n_lf_active = int((live_finished_df["has_active_pick"] == True).sum()) if not live_finished_df.empty else 0  # noqa: E712
    lines.append("<details>")
    lines.append(
        f"<summary><b>🔴 Live & Finished Today ({len(live_finished_df)} Games • {n_lf_active} Active Plays)</b></summary>"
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

    # 7. Active Injuries & Rotation Watch Drawer
    inj_count = int(len(inj_df)) if inj_df is not None and not inj_df.empty else 0
    lines.append("<details>")
    lines.append(f"<summary><b>🚨 Active Injuries & Rotation Watch ({inj_count} Listed)</b></summary>")
    lines.append("")
    if inj_df is None or inj_df.empty:
        lines.append("_No active Out/Doubtful injuries or rotation DNP watches affecting today's D-I slate._")
    else:
        lines.append("| Team / Player | Status | Model Impact & 14d Stats |")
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
            stats_14d = f"{float(r.get('mpg_14d') or 0.0):.1f}m / {float(r.get('ppg_14d') or 0.0):.1f}p"
            lines.append(
                f"| **{t_name}** — {r.get('athlete_name', 'Player')} "
                f"| {r.get('status_clean', '')} "
                f"| {tag} ({stats_14d}) |"
            )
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
        "Synced dashboard to %s and %s (%d upcoming active, %d live/final).",
        config.README_FILE,
        config.SIGNALS_REPORT_FILE,
        len(upcoming_active_df),
        len(live_finished_df),
    )
    return markdown_text
```

## Model Metadata & Regime-Pure Nested Walk-Forward CV (`models/model_meta.pkl`)
```json
{
  "schema_rev": 9,
  "model_version": "4.5-production",
  "n_train_games": 11543,
  "latest_game_date": "2026-12-17",
  "trained_at_ct": "Dec 17, 2026 7:41 PM CST",
  "margin_feature_cols": [
    "kenpom_margin",
    "maturity_x_kenpom",
    "anch_ortg_diff",
    "anch_drtg_diff",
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
    "tot_kenpom_sum",
    "maturity_x_tot_dev",
    "tot_exp_pace",
    "tot_pace_spread",
    "maturity_x_pace_dev",
    "tot_ortg_mean",
    "tot_drtg_mean",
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
  "spread_resid_mean": -0.2523,
  "spread_resid_mean_home": -0.2523,
  "spread_resid_mean_neutral": 0.0,
  "spread_resid_mean_global": -0.2777,
  "spread_resid_std": 11.7311,
  "spread_rmse_raw": 11.7303,
  "spread_sigma": 11.7311,
  "spread_sigma_model": {
    "intercept": 10.88039,
    "coef": [
      1.10424,
      0.77445,
      0.62033,
      0.54487,
      -0.00942
    ],
    "lo": 9.0,
    "hi": 15.5
  },
  "total_resid_mean": 0.5604,
  "total_resid_std": 17.0326,
  "total_rmse_raw": 17.0313,
  "total_sigma": 17.0326,
  "total_sigma_model": {
    "intercept": 17.14919,
    "coef": [
      -0.01509,
      0.74469,
      0.33767,
      -0.52372,
      -0.12993
    ],
    "lo": 12.0,
    "hi": 20.5
  },
  "cv_metrics": {
    "n_oos_games": 6432,
    "val_start_date": "2025-11-13",
    "val_end_date": "2026-12-17",
    "spread_mae": 9.28,
    "ridge_only_spread_mae": 9.28,
    "nested_spread_mae": 9.28,
    "total_mae": 13.47,
    "ridge_only_total_mae": 13.47,
    "nested_total_mae": 13.47,
    "winner_acc": 0.7161,
    "log_loss": 0.5329,
    "brier_score": 0.1816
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
      "ridge_spread_mae": 9.86,
      "nested_spread_mae": 9.86,
      "ridge_total_mae": 13.42,
      "nested_total_mae": 13.42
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
      "ridge_spread_mae": 9.09,
      "nested_spread_mae": 9.09,
      "ridge_total_mae": 13.77,
      "nested_total_mae": 13.77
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
      "ridge_spread_mae": 8.84,
      "nested_spread_mae": 8.84,
      "ridge_total_mae": 13.62,
      "nested_total_mae": 13.62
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
      "ridge_spread_mae": 8.59,
      "nested_spread_mae": 8.59,
      "ridge_total_mae": 13.29,
      "nested_total_mae": 13.29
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
      "ridge_total_mae": 13.24,
      "nested_total_mae": 13.24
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
      "ridge_spread_mae": 9.7,
      "nested_spread_mae": 9.7,
      "ridge_total_mae": 11.97,
      "nested_total_mae": 11.97
    },
    {
      "fold": 7,
      "regime": "S2027 Active",
      "start_date": "2026-11-12",
      "end_date": "2026-12-17",
      "n_train": 10224,
      "n_val": 1319,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 9.81,
      "nested_spread_mae": 9.81,
      "ridge_total_mae": 13.41,
      "nested_total_mae": 13.41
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
    "total": 38.3119
  }
}
```

## Forward Projections & Graded Logs (`data/historical_projections.csv`)
Total logged rows: 494 (showing latest 60)
```csv
game_date,model_version,game_state,away_team_name,home_team_name,proj_home_margin,proj_total_pts,book_spread,book_total,odds_provider,lines_captured,spread_pick_side,spread_pick_line,spread_edge_pts,spread_cover_prob,spread_edge_pct,is_sweet_spot,total_pick_side,total_pick_line,total_edge_pts,total_cover_prob,total_edge_pct,ml_pick_side,ml_pick_odds,ml_edge_pct,ml_model_prob,actual_away_pts,actual_home_pts,spread_result,spread_units,spread_cover_margin,total_result,total_units,total_cover_margin,ml_result,ml_units,ml_win_margin,spread_clv,total_clv,ml_clv,graded
2026-12-15,4.1-production,post,Mercer,New Mexico,16.46,161.22,-21.5,163.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,77.0,92.0,,,,,,,,,,,,,True
2026-12-15,4.1-production,post,Austin Peay,Seattle U,17.05,146.01,-14.5,144.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,61.0,81.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,West Georgia,Georgia,26.78,160.31,-28.5,163.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,71.0,90.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Norfolk St,Columbia,17.8,144.36,-11.5,144.5,DraftKings,True,HOME,-11.5,6.3,59.5,8.5,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,77.0,89.0,WIN,0.9615,0.5,,,,,,,0.0,,,True
2026-12-16,4.1-production,post,Sacred Heart,Georgetown,20.97,162.15,-21.5,160.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,79.0,97.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Akron,Buffalo,-3.78,141.24,4.5,143.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,85.0,73.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,UT Martin,Penn State,6.38,146.51,-9.5,148.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,67.0,85.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Dartmouth,Temple,7.61,153.84,-10.5,148.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,OVER,148.5,5.34,55.5,3.4,PASS,,0.0,,66.0,81.0,,,,LOSS,-1.0,-1.5,,,,,0.0,,True
2026-12-16,4.1-production,post,Saint Peter's,Rutgers,24.54,136.86,-21.5,135.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,67.0,85.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,SC Upstate,Butler,21.28,154.88,-22.5,152.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,48.0,88.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Alabama,South Florida,0.58,177.24,8.5,176.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,102.0,91.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Jacksonville,Florida St,24.6,158.6,-22.5,155.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,71.0,84.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Canisius,Syracuse,32.76,145.32,-33.5,142.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,47.0,104.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Ohio,Ball State,-6.98,149.08,4.5,152.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,83.0,78.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Miami OH,Bowling Green,0.42,155.72,1.5,156.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,86.0,83.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,UAlbany,St Bonaventure,21.72,145.25,-18.5,145.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,60.0,77.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Charleston So,North Florida,2.22,164.05,-2.5,165.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,86.0,91.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Coastal,GA Southern,6.08,156.0,-2.5,155.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,HOME,-137.0,4.99,62.8,90.0,77.0,,,,,,,LOSS,-1.0,-13.0,,,0.0,True
2026-12-16,4.1-production,post,Georgia St,James Madison,9.63,151.5,-7.5,149.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,66.0,71.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Old Dominion,Marshall,3.89,140.51,-2.5,138.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,75.0,88.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,MD Eastern,Saint Joseph's,28.31,135.97,-26.5,131.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,41.0,77.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Longwood,Elon,7.17,155.75,-5.5,156.5,DraftKings,True,HOME,-1.5,5.67,58.2,5.4,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,85.0,90.0,WIN,0.8929,3.5,,,,,,,4.0,,,True
2026-12-16,4.1-production,post,Alcorn St,Miami,41.75,161.58,-47.5,159.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,56.0,119.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,FIU,UCF,18.45,170.69,-16.5,169.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,85.0,76.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,N Arizona,West Virginia,29.64,136.44,-29.5,133.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,65.0,82.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,UNC Asheville,Queens,8.66,159.46,-8.5,164.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,58.0,76.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Stetson,Wright St,24.48,146.0,-17.5,152.5,DraftKings,True,HOME,-17.5,6.98,60.4,9.7,False,UNDER,151.5,5.5,56.1,3.0,PASS,,0.0,,79.0,94.0,LOSS,-1.0,-2.5,LOSS,-1.0,-21.5,,,,0.0,-1.0,,True
2026-12-16,4.1-production,post,Alabama St,West Florida,10.22,142.74,-4.5,138.5,DraftKings,True,HOME,-4.5,5.72,58.6,7.6,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,58.0,57.0,LOSS,-1.0,-5.5,,,,,,,0.0,,,True
2026-12-16,4.1-production,post,Oakland,Toledo,10.68,151.33,-5.5,156.5,DraftKings,True,HOME,-5.5,5.18,58.2,7.0,True,UNDER,156.5,5.17,55.6,2.5,PASS,,0.0,,83.0,84.0,LOSS,-1.0,-4.5,LOSS,-1.0,-10.5,,,,0.0,0.0,,True
2026-12-16,4.1-production,post,Lipscomb,Western KY,19.65,161.26,-15.5,161.5,DraftKings,True,HOME,-14.5,5.15,57.2,5.8,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,81.0,97.0,WIN,0.9434,1.5,,,,,,,1.0,,,True
2026-12-16,4.1-production,post,SC State,Chattanooga,10.6,146.23,-12.5,145.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,63.0,74.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Morehead St,Tennessee,22.35,141.73,-31.5,143.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,41.0,82.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,South Alabama,Arkansas St,4.91,158.01,-7.5,159.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,53.0,83.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,UL Monroe,Louisiana,9.36,135.9,-10.5,133.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,58.0,56.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Oral Roberts,Oklahoma St,25.51,154.67,-24.5,158.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,64.0,79.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Mercyhurst,Northwestern,14.14,136.34,-15.5,134.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,67.0,75.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Bellarmine,S Indiana,-1.58,134.84,2.5,137.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,67.0,74.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Winthrop,North Texas,12.76,158.22,-13.5,157.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,67.0,74.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Texas Southern,Minnesota,25.87,149.77,-29.5,144.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,OVER,144.5,5.27,55.7,2.7,PASS,,0.0,,55.0,72.0,,,,LOSS,-1.0,-17.5,,,,,0.0,,True
2026-12-16,4.1-production,post,San Francisco,Texas St,13.27,135.88,-8.5,137.5,DraftKings,True,HOME,-8.5,4.77,57.7,5.1,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,64.0,52.0,LOSS,-1.0,-20.5,,,,,,,0.0,,,True
2026-12-16,4.1-production,post,Louisiana Tech,Troy,-3.4,137.92,3.5,134.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,OVER,131.5,6.42,56.9,3.2,PASS,,0.0,,73.0,70.0,,,,WIN,0.8621,11.5,,,,,3.0,,True
2026-12-16,4.1-production,post,Portland,Utah,7.99,147.23,-11.5,151.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,68.0,75.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Long Island,Louisville,28.7,152.5,-34.5,148.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,57.0,73.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Utah Valley,Boise St,16.23,163.17,-16.5,162.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,53.0,87.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Memphis,Texas,14.59,156.54,-15.5,159.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,76.0,88.0,,,,,,,,,,,,,True
2026-12-16,4.1-production,post,Southern,Oregon,24.4,153.2,-26.5,154.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,85.0,100.0,,,,,,,,,,,,,True
2026-12-17,4.5-production,post,Illinois St,Murray St,12.03,149.71,-8.5,153.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,69.0,95.0,,,,,,,,,,,,,True
2026-12-17,4.5-production,in,Holy Cross,Texas A&M,39.04,164.24,-43.5,164.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,55.0,68.0,,,,,,,,,,,,,False
2026-12-17,4.5-production,in,Mount St Marys,Nebraska,33.78,147.41,-34.5,143.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,44.0,96.0,,,,,,,,,,,,,False
2026-12-17,4.5-production,in,Manhattan,Wagner,-1.75,136.35,-2.5,136.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,53.0,59.0,,,,,,,,,,,,,False
2026-12-17,4.5-production,in,Coppin St,Liberty,22.73,136.78,-20.5,135.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,57.0,78.0,,,,,,,,,,,,,False
2026-12-17,4.5-production,in,MTSU,UAB,5.88,148.1,-5.5,149.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,54.0,39.0,,,,,,,,,,,,,False
2026-12-17,4.5-production,in,Grambling,Duke,27.77,148.13,-35.5,147.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,21.0,27.0,,,,,,,,,,,,,False
2026-12-17,4.5-production,in,NC A&T,Howard,-0.5,144.73,-7.5,143.5,Draft Kings,True,AWAY,6.5,6.84,60.5,8.2,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,26.0,27.0,,,,,,,,,,,,,False
2026-12-17,4.5-production,in,Green Bay,North Dakota,1.94,151.64,1.5,151.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,24.0,21.0,,,,,,,,,,,,,False
2026-12-17,4.5-production,in,Nicholls,Hou Christian,14.44,146.88,-9.5,143.5,Draft Kings,True,HOME,-8.5,6.46,59.5,7.1,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,4.0,11.0,,,,,,,,,,,,,False
2026-12-17,4.5-production,pre,Jackson St,Oklahoma,23.11,142.75,-24.5,140.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-17,4.5-production,pre,Idaho St,UC Davis,4.06,148.24,-5.5,147.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-17,4.5-production,pre,Bethune,Iowa,20.59,140.71,-24.5,140.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-17,4.5-production,pre,Cleveland St,Oregon St,24.05,157.41,-22.5,154.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
```
