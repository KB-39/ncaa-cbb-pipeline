# Audit Part 4 — Dashboard UI, CV Metadata & Graded CSV
Generated: Dec 13, 2026 10:55 PM CST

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
        tier = "💎" if edge >= 7.0 else "🔥"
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

    # 1. Header Banner (NBA Style)
    lines.append("# 🏀 NCAA D-I Basketball Quantitative Dashboard")
    status_tag = f"⚠️ **ALERT:** {pipeline_alert}" if pipeline_alert else "🟢 **LIVE**"
    lines.append(
        f"{status_tag} &nbsp;|&nbsp; **{long_date}** &nbsp;|&nbsp; **Updated:** {updated_time} &nbsp;|&nbsp; "
        f"**Slate:** {total_games} Games ({len(upcoming_active_df)} Active)"
    )
    lines.append("")
    lines.append(
        f"*Real 2026–27 ESPN Box Scores • Anti-Symmetric RidgeCV (`{model_ver}`) • "
        "Iterative KenPom & Four Factors SOS • Heteroscedastic σ*"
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

    # 4. Today's Action Board (4-column horizontal NBA style; Upcoming Active Plays)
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
        f"💎 Diamond Total (7.0+) • 🔥 Strong Total ({config.TOTAL_EDGE_THRESHOLD:.1f}–6.9) • "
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

    # 6. Previous Slate Results Drawer (NBA Table Format)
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

    # 8. Full Model Math, Projections & Real Book Odds Drawer (All Games)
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
  "schema_rev": 4,
  "model_version": "4.1-production",
  "n_train_games": 11426,
  "latest_game_date": "2026-12-13",
  "trained_at_ct": "Dec 13, 2026 1:49 PM CST",
  "margin_feature_cols": [
    "kenpom_margin",
    "maturity_x_kenpom",
    "anch_ortg_diff",
    "anch_drtg_diff",
    "efg_diff",
    "opp_efg_diff",
    "tov_diff",
    "opp_tov_diff",
    "oreb_diff",
    "ftr_diff",
    "ft_pct_diff",
    "is_home_court",
    "rest_diff",
    "b2b_diff"
  ],
  "total_feature_cols": [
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
    "tot_ft_pct_mean",
    "home_is_b2b",
    "away_is_b2b",
    "is_home_court",
    "sample_maturity"
  ],
  "margin_ridge_weight": 1.0,
  "total_ridge_weight": 1.0,
  "spread_resid_mean": -0.2434,
  "spread_resid_mean_home": -0.2434,
  "spread_resid_mean_neutral": 0.0,
  "spread_resid_mean_global": -0.2587,
  "spread_resid_std": 11.7597,
  "spread_rmse_raw": 11.7589,
  "spread_sigma": 11.7597,
  "spread_sigma_model": {
    "intercept": 10.94052,
    "coef": [
      1.22198,
      0.7434,
      0.61769,
      0.48462
    ],
    "lo": 9.0,
    "hi": 15.5
  },
  "total_resid_mean": 0.5397,
  "total_resid_std": 17.0294,
  "total_rmse_raw": 17.0281,
  "total_sigma": 17.0294,
  "total_sigma_model": {
    "intercept": 17.18396,
    "coef": [
      -0.11557,
      0.75586,
      0.23977,
      -0.46204
    ],
    "lo": 12.0,
    "hi": 20.5
  },
  "cv_metrics": {
    "n_oos_games": 6315,
    "val_start_date": "2025-11-13",
    "val_end_date": "2026-12-13",
    "spread_mae": 9.29,
    "ridge_only_spread_mae": 9.29,
    "nested_spread_mae": 9.29,
    "total_mae": 13.48,
    "ridge_only_total_mae": 13.47,
    "nested_total_mae": 13.47,
    "winner_acc": 0.712,
    "log_loss": 0.5373,
    "brier_score": 0.1833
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
      "ridge_spread_mae": 9.91,
      "nested_spread_mae": 9.91,
      "ridge_total_mae": 13.4,
      "nested_total_mae": 13.4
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
      "ridge_spread_mae": 9.11,
      "nested_spread_mae": 9.11,
      "ridge_total_mae": 13.85,
      "nested_total_mae": 13.85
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
      "ridge_spread_mae": 8.82,
      "nested_spread_mae": 8.82,
      "ridge_total_mae": 13.68,
      "nested_total_mae": 13.68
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
      "ridge_spread_mae": 8.6,
      "nested_spread_mae": 8.6,
      "ridge_total_mae": 13.32,
      "nested_total_mae": 13.32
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
      "ridge_spread_mae": 9.0,
      "nested_spread_mae": 9.0,
      "ridge_total_mae": 13.21,
      "nested_total_mae": 13.21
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
      "ridge_spread_mae": 9.76,
      "nested_spread_mae": 9.76,
      "ridge_total_mae": 12.03,
      "nested_total_mae": 12.03
    },
    {
      "fold": 7,
      "regime": "S2027 Active",
      "start_date": "2026-11-12",
      "end_date": "2026-12-13",
      "n_train": 10224,
      "n_val": 1202,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 9.84,
      "nested_spread_mae": 9.84,
      "ridge_total_mae": 13.32,
      "nested_total_mae": 13.32
    }
  ],
  "ridge_alpha_grid": {
    "min_alpha": 10.0,
    "max_alpha": 31622.776601683792,
    "n_grid": 45,
    "sample_alphas": [
      10.0,
      43.2876,
      187.3817,
      811.1308,
      3511.1917,
      15199.1108
    ],
    "margin": 10.0,
    "total": 51.9887
  }
}
```

## Forward Projections & Graded Logs (`data/historical_projections.csv`)
Total logged rows: 390 (showing latest 60)
```csv
game_date,model_version,game_state,away_team_name,home_team_name,proj_home_margin,proj_total_pts,book_spread,book_total,odds_provider,lines_captured,spread_pick_side,spread_pick_line,spread_edge_pts,spread_cover_prob,spread_edge_pct,is_sweet_spot,total_pick_side,total_pick_line,total_edge_pts,total_cover_prob,total_edge_pct,ml_pick_side,ml_pick_odds,ml_edge_pct,ml_model_prob,actual_away_pts,actual_home_pts,spread_result,spread_units,spread_cover_margin,total_result,total_units,total_cover_margin,ml_result,ml_units,ml_win_margin,spread_clv,total_clv,ml_clv,graded
2026-12-12,4.1-production,post,Mercyhurst,Syracuse,24.03,140.51,-23.5,133.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,OVER,134.5,6.19,56.8,3.1,PASS,,0.0,,51.0,91.0,,,,WIN,0.8621,7.5,,,,,-1.0,,True
2026-12-12,4.1-production,post,Utah Valley,Pacific,2.44,141.76,-3.5,139.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,57.0,77.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,UNC Wilmington,GA Southern,-7.0,162.9,6.5,163.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,78.0,68.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,ETSU,Jax State,-0.74,135.46,1.5,134.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,72.0,75.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Miami,Texas,-0.55,153.18,-1.5,153.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,80.0,85.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Montana,Cal Poly,5.27,149.4,-5.5,153.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,61.0,60.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Idaho,S Dakota St,6.99,149.71,-4.5,144.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,OVER,144.5,5.35,55.7,3.3,PASS,,0.0,,87.0,94.0,,,,WIN,0.9091,36.5,,,,,0.0,,True
2026-12-12,4.1-production,post,FIU,Xavier,19.37,166.91,-24.5,167.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,73.0,92.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Elon,Richmond,5.02,149.08,-8.5,146.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,68.0,87.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Mississippi St,Marquette,8.31,143.69,-8.5,144.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,59.0,73.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,DePaul,Saint Louis,-3.08,154.4,-2.5,147.5,DraftKings,True,AWAY,2.5,6.48,59.1,6.0,True,OVER,147.5,6.28,56.4,4.0,PASS,,0.0,,84.0,86.0,WIN,0.885,0.5,WIN,0.9091,22.5,,,,0.0,0.0,,True
2026-12-12,4.1-production,post,Saint Mary's,New Mexico,2.02,157.48,-6.5,153.5,DraftKings,True,AWAY,6.5,4.48,56.5,3.9,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,91.0,92.0,WIN,0.9009,5.5,,,,,,,0.0,,,True
2026-12-12,4.1-production,post,UMass,Kent State,5.63,144.13,-5.5,147.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,71.0,75.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,South Florida,Dayton,-4.39,154.9,-2.5,154.5,DraftKings,True,AWAY,2.5,7.09,60.2,6.7,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,81.0,77.0,WIN,0.8696,6.5,,,,,,,0.0,,,True
2026-12-12,4.1-production,post,UAB,Western KY,8.79,157.09,-7.5,156.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,68.0,89.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Colgate,Iona,-2.6,132.82,1.5,131.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,48.0,69.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Missouri,Nebraska,4.1,151.04,-5.5,149.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,75.0,83.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Siena,UAlbany,-14.41,169.22,10.5,172.5,DraftKings,True,AWAY,-10.5,6.02,58.6,5.6,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,104.0,72.0,WIN,0.885,21.5,,,,,,,0.0,,,True
2026-12-12,4.1-production,post,Samford,Presbyterian,-1.71,151.47,-1.5,149.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,57.0,73.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Canisius,Duquesne,24.13,137.28,-22.5,136.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,67.0,85.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Kansas,UConn,-0.36,152.32,-4.5,148.5,DraftKings,True,AWAY,3.5,4.34,56.4,5.0,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,77.0,84.0,LOSS,-1.0,-3.5,,,,,,,-1.0,,,True
2026-12-12,4.1-production,post,S Illinois,Little Rock,-7.36,156.68,3.5,153.5,DraftKings,True,AWAY,-3.5,3.96,56.0,2.5,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,99.0,93.0,WIN,0.8696,2.5,,,,,,,0.0,,,True
2026-12-12,4.1-production,post,IU Indy,Loyola Chicago,10.56,151.91,-13.5,152.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,66.0,69.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Yale,Santa Barbara,11.98,132.96,-7.5,134.5,DraftKings,True,HOME,-7.5,5.46,58.1,5.5,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,51.0,60.0,WIN,0.9009,1.5,,,,,,,0.0,,,True
2026-12-12,4.1-production,post,C Arkansas,Colorado,11.63,146.03,-11.5,148.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,72.0,70.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Southern Utah,San José St,15.01,147.23,-13.5,149.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,71.0,82.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Gonzaga,Creighton,-2.3,160.96,-1.5,160.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,69.0,73.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Sam Houston,Nevada,10.76,156.3,-15.5,153.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,64.0,79.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,North Dakota,CSU Northridge,7.34,163.56,-10.5,166.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,72.0,82.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,Winthrop,Utah State,34.61,169.14,-32.5,174.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,UNDER,174.5,5.36,55.7,3.4,PASS,,0.0,,72.0,127.0,,,,LOSS,-1.0,-24.5,,,,,0.0,,True
2026-12-12,4.1-production,post,Santa Clara,Murray St,4.5,164.94,-3.5,167.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,65.0,83.0,,,,,,,,,,,,,True
2026-12-12,4.1-production,post,SE Louisiana,Hawai'i,9.9,140.74,-11.5,136.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,55.0,81.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,W Carolina,Virginia,23.82,150.66,-27.5,148.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,54.0,92.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,Alcorn St,FGCU,19.43,157.7,-20.5,152.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,OVER,152.5,5.14,55.4,3.0,PASS,,0.0,,76.0,87.0,,,,WIN,0.9091,10.5,,,,,0.0,,True
2026-12-13,4.1-production,post,East Carolina,App State,7.41,141.53,-5.5,139.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,62.0,89.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,Radford,Virginia Tech,17.87,143.83,-19.5,144.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,48.0,86.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,Navy,West Florida,7.75,138.49,-4.5,134.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,76.0,73.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,Alabama A&M,Georgia,22.85,149.45,-29.5,151.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,56.0,92.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,American,MD Eastern,-11.79,132.6,13.5,130.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,75.0,42.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,USC,Texas Tech,3.2,143.52,-5.5,144.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,69.0,63.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,Monmouth,Robert Morris,-3.99,137.27,1.5,136.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,57.0,76.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,Abilene Chrstn,Utah,5.97,141.88,-12.5,141.5,DraftKings,True,AWAY,12.5,6.58,59.6,5.9,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,96.0,100.0,WIN,0.8621,8.5,,,,,,,0.0,,,True
2026-12-13,4.1-production,post,Coppin St,West Virginia,36.27,134.23,-38.5,129.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,47.0,89.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,LSU N Orleans,Grambling,8.96,151.62,-5.5,147.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,OVER,146.5,5.17,55.4,3.9,PASS,,0.0,,80.0,81.0,,,,WIN,0.9434,14.5,,,,,1.0,,True
2026-12-13,4.1-production,post,LSU,Houston,11.8,144.54,-10.5,145.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,76.0,63.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,E Washington,Portland,4.49,151.64,-3.5,157.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,UNDER,157.5,5.86,56.1,3.7,PASS,,0.0,,89.0,72.0,,,,LOSS,-1.0,-3.5,,,,,0.0,,True
2026-12-13,4.1-production,post,Northeastern,Vermont,2.41,147.69,-3.5,146.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,76.0,69.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,Lipscomb,E Kentucky,2.72,157.32,1.5,159.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,103.0,105.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,Alabama St,Auburn,34.23,146.25,-36.5,142.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,44.0,88.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,Drexel,NJIT,-3.95,140.99,3.5,134.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,OVER,133.5,7.68,58.1,5.7,PASS,,0.0,,62.0,50.0,,,,LOSS,-1.0,-21.5,,,,,1.0,,True
2026-12-13,4.1-production,post,Texas St,North Texas,-8.35,134.35,3.5,135.5,DraftKings,True,AWAY,-3.5,4.81,57.9,6.4,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,83.0,73.0,WIN,0.9434,6.5,,,,,,,0.0,,,True
2026-12-13,4.1-production,post,Le Moyne,Fairfield,10.7,143.26,-6.5,141.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,63.0,75.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,Pepperdine,Sacramento St,-3.49,151.07,3.5,154.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,76.0,63.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,C Connecticut,Loyola MD,-4.38,129.55,2.5,131.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,AWAY,-120.0,4.66,59.2,53.0,69.0,,,,,,,LOSS,-1.0,-16.0,,,3.26,True
2026-12-13,4.1-production,post,N Dakota St,Illinois St,12.35,147.63,-13.5,147.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,73.0,94.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,UT Arlington,Arkansas,19.57,154.34,-24.5,156.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,71.0,101.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,NC Central,Iowa State,31.05,135.73,-38.5,136.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,42.0,93.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,W Illinois,Iowa,26.52,132.14,-31.5,132.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,49.0,76.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,LMU,McNeese,3.94,146.0,-4.5,145.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,56.0,75.0,,,,,,,,,,,,,True
2026-12-13,4.1-production,post,UCLA,Washington,-12.07,148.63,9.5,145.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,91.0,78.0,,,,,,,,,,,,,True
```
