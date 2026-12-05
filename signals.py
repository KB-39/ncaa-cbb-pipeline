"""Mobile-first vertical dashboard renderer for README.md & reports/cbb_signals.md."""

from __future__ import annotations

import logging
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


def _format_matchup_cell(row: dict[str, Any]) -> str:
    away = str(row["away_team_name"])
    home = str(row["home_team_name"])
    sep = "vs" if bool(row.get("is_neutral", False)) else "@"
    neutral_tag = " (N)" if bool(row.get("is_neutral", False)) else ""
    state = str(row.get("game_state", "pre")).lower()

    if state == "post" and pd.notna(row.get("home_pts")) and pd.notna(row.get("away_pts")):
        time_tag = f"Final {int(row['away_pts'])}-{int(row['home_pts'])}"
    elif state == "in" and pd.notna(row.get("home_pts")) and pd.notna(row.get("away_pts")):
        time_tag = f"Live {int(row['away_pts'])}-{int(row['home_pts'])}"
    else:
        time_tag = str(row.get("tipoff_ct") or "TBD")

    proj_sc = f"{float(row['proj_away_pts']):.0f}-{float(row['proj_home_pts']):.0f}"
    return f"**{away}** {sep} **{home}**{neutral_tag}<br><sub>{time_tag} · Proj {proj_sc}</sub>"


def _format_vertical_active_plays(row: dict[str, Any]) -> str:
    """Stack active Spread, Total, and +EV ML picks vertically for zero horizontal scroll."""
    parts: list[str] = []

    s_side = str(row.get("spread_pick_side") or "PASS")
    if s_side != "PASS":
        team = str(row.get("spread_pick_team") or "")
        line = _fmt_spread(row.get("spread_pick_line"))
        juice = _fmt_odds(row.get("spread_pick_juice")) or str(config.DEFAULT_JUICE)
        edge = float(row.get("spread_edge_pts") or 0.0)
        proj_sp = float(row.get("proj_spread") or 0.0)
        team_mod = _fmt_spread(proj_sp if s_side == "HOME" else -proj_sp)
        star = "⭐ " if bool(row.get("is_sweet_spot", False)) else ""
        parts.append(
            f"{star}**{team} {line}** ({juice})<br><sub>Mod {team_mod} · +{edge:.1f} pt</sub>"
        )

    t_side = str(row.get("total_pick_side") or "PASS")
    if t_side != "PASS":
        line = float(row.get("total_pick_line") or 0.0)
        juice = _fmt_odds(row.get("total_pick_juice")) or str(config.DEFAULT_JUICE)
        edge = float(row.get("total_edge_pts") or 0.0)
        proj_tot = float(row.get("proj_total_pts") or 0.0)
        icon = "🔥 " if t_side == "OVER" else "❄️ "
        parts.append(
            f"{icon}**{t_side} {line:.1f}** ({juice})<br><sub>Mod {proj_tot:.1f} · +{edge:.1f} pt</sub>"
        )

    ml_side = str(row.get("ml_pick_side") or "PASS")
    if ml_side != "PASS":
        ml_team = str(row.get("ml_pick_team") or "")
        ml_odds = _fmt_odds(row.get("ml_pick_odds"))
        ml_edge = float(row.get("ml_edge_pct") or 0.0)
        ml_prob = float(
            row.get("ml_model_prob")
            or (row.get("home_win_prob") if ml_side == "HOME" else row.get("away_win_prob"))
            or 50.0
        )
        parts.append(
            f"💰 **{ml_team} {ml_odds}** (+EV)<br><sub>{ml_prob:.0f}% win · +{ml_edge:.1f}% EV</sub>"
        )

    return "<br>".join(parts) if parts else "—"


def _build_top_edges_spotlight(active_df: pd.DataFrame) -> list[str]:
    """Return up to 3 crisp single-line spotlight edges for Today's Top Edges."""
    if active_df.empty:
        return ["- No qualifying model edges on today's slate yet."]

    candidates: list[tuple[float, str, str]] = []
    for row in active_df.to_dict(orient="records"):
        gid = str(row["game_id"])
        matchup = f"{row['away_team_name']} {'vs' if row['is_neutral'] else '@'} {row['home_team_name']}"

        s_side = str(row.get("spread_pick_side") or "PASS")
        if s_side != "PASS":
            edge = float(row["spread_edge_pts"])
            sweet = "⭐ Sweet Spot" if bool(row.get("is_sweet_spot")) else "Spread"
            juice = _fmt_odds(row.get("spread_pick_juice")) or str(config.DEFAULT_JUICE)
            line = _fmt_spread(row.get("spread_pick_line"))
            proj_sp = float(row["proj_spread"])
            team_model_line = proj_sp if s_side == "HOME" else -proj_sp
            txt = (
                f"- **{sweet}:** **{row['spread_pick_team']} {line}** ({juice}) "
                f"in *{matchup}* — Model `{_fmt_spread(team_model_line)}` vs `{line}` (**+{edge:.1f} pts**)"
            )
            candidates.append((edge + (1.5 if bool(row.get("is_sweet_spot")) else 0.0), gid, txt))

        t_side = str(row.get("total_pick_side") or "PASS")
        if t_side != "PASS":
            edge = float(row["total_edge_pts"])
            icon = "🔥" if t_side == "OVER" else "❄️"
            juice = _fmt_odds(row.get("total_pick_juice")) or str(config.DEFAULT_JUICE)
            txt = (
                f"- **{icon} Total:** **{t_side} {float(row['total_pick_line']):.1f}** ({juice}) "
                f"in *{matchup}* — Model `{float(row['proj_total_pts']):.1f}` vs `{float(row['book_total']):.1f}` (**+{edge:.1f} pts**)"
            )
            candidates.append((edge * 0.85, gid, txt))

        if row.get("ml_pick_side") != "PASS":
            edge_pct = float(row["ml_edge_pct"])
            ml_odds = _fmt_odds(row.get("ml_pick_odds"))
            prob = float(row.get("ml_model_prob") or 50.0)
            txt = (
                f"- **💰 +EV ML:** **{row['ml_pick_team']} {ml_odds}** "
                f"in *{matchup}* — Model **{prob:.1f}%** (**+{edge_pct:.1f}% EV**)"
            )
            candidates.append((edge_pct * 0.55, gid, txt))

    candidates.sort(key=lambda x: x[0], reverse=True)

    chosen: list[str] = []
    seen_games: set[str] = set()
    for _, gid, txt in candidates:
        if gid not in seen_games:
            chosen.append(txt)
            seen_games.add(gid)
        if len(chosen) == 3:
            return chosen

    for _, _, txt in candidates:
        if txt not in chosen:
            chosen.append(txt)
        if len(chosen) == 3:
            break
    return chosen


def _format_prev_result_badge(res: Any, units: Any) -> str:
    r = str(res or "")
    if r not in ("WIN", "LOSS", "PUSH"):
        return ""
    u = float(units) if units is not None and not pd.isna(units) else 0.0
    icon = "✅" if r == "WIN" else ("❌" if r == "LOSS" else "➖")
    return f"{icon} {u:+.2f}u"


def render_dashboard(
    pred_df: pd.DataFrame,
    log_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    slate_date_et: str,
) -> str:
    """Build vertical mobile-first dashboard synced to README.md and reports/cbb_signals.md."""
    config.ensure_directories()
    now_ct = get_central_now_str()
    perf = compute_live_performance_summary(log_df)

    meta: dict[str, Any] = {}
    if config.MODEL_META_FILE.exists():
        try:
            meta = joblib.load(config.MODEL_META_FILE)
        except Exception:
            meta = {}
    cv = meta.get("cv_metrics") or {}

    total_games = int(len(pred_df)) if not pred_df.empty else 0
    active_df = (
        pred_df[pred_df["has_active_pick"] == True]  # noqa: E712
        .sort_values(["tipoff_utc", "max_edge_score", "game_id"], ascending=[True, False, True])
        .copy()
        if not pred_df.empty
        else pd.DataFrame()
    )
    pass_df = (
        pred_df[pred_df["has_active_pick"] != True].copy()  # noqa: E712
        if not pred_df.empty
        else pd.DataFrame()
    )

    spread_plays_df = (
        active_df[active_df["spread_pick_side"] != "PASS"]
        .sort_values(["is_sweet_spot", "spread_edge_pts", "tipoff_utc"], ascending=[False, False, True])
        .copy()
        if not active_df.empty
        else pd.DataFrame()
    )
    total_plays_df = (
        active_df[active_df["total_pick_side"] != "PASS"]
        .sort_values(["total_edge_pts", "tipoff_utc"], ascending=[False, True])
        .copy()
        if not active_df.empty
        else pd.DataFrame()
    )
    ml_plays_df = (
        active_df[active_df["ml_pick_side"] != "PASS"]
        .sort_values(["ml_edge_pct", "tipoff_utc"], ascending=[False, True])
        .copy()
        if not active_df.empty
        else pd.DataFrame()
    )

    team_name_map: dict[str, str] = {}
    if not pred_df.empty:
        for r in pred_df[["home_team_id", "home_team_name", "away_team_id", "away_team_name"]].to_dict(
            orient="records"
        ):
            team_name_map[str(r["home_team_id"])] = str(r["home_team_name"])
            team_name_map[str(r["away_team_id"])] = str(r["away_team_name"])

    lines: list[str] = []

    # 1. Header & Status
    lines.append("# 🏀 NCAA D-I Basketball Quantitative Signals")
    lines.append(
        f"🟢 **Live** · `{slate_date_et}` (ET) · {now_ct}<br>"
        f"<sub>**D-I Slate:** {total_games} games ({len(active_df)} active)</sub>"
    )
    lines.append("")

    # 2. Live Performance & P&L (Compact 3-column mobile fit)
    lines.append("## 📊 Live Performance & P&L")
    lines.append("")
    lines.append("| Bucket | W-L-P | Net (ROI) |")
    lines.append("| :--- | :---: | :---: |")
    for label, key in (
        ("⭐ Sweet Spot", "sweet_spot"),
        ("All Spreads", "all_spreads"),
        ("Totals", "totals"),
        ("💰 +EV MLs", "moneylines"),
    ):
        b = perf[key]
        rec_str = f"{b['record']} ({b['win_pct']})" if b["win_pct"] != "—" else b["record"]
        net_str = f"{b['units']} ({b['roi']})" if b["roi"] != "—" else b["units"]
        lines.append(f"| {label} | {rec_str} | {net_str} |")
    lines.append("")

    live_s_mae = f"{perf['live_spread_mae']:.2f}" if perf["live_spread_mae"] is not None else "—"
    live_t_mae = f"{perf['live_total_mae']:.2f}" if perf["live_total_mae"] is not None else "—"
    cv_s_mae = f"{cv['spread_mae']:.2f}" if "spread_mae" in cv else "—"
    cv_t_mae = f"{cv['total_mae']:.2f}" if "total_mae" in cv else "—"
    cv_win = f"{cv['winner_acc'] * 100.0:.1f}%" if "winner_acc" in cv else "—"
    n_train = meta.get("n_train_games", 0)
    lines.append(
        f"<sub>**Calibration:** Live MAE `{live_s_mae}` / `{live_t_mae}` ({perf['n_graded_games']}g) · "
        f"OOS MAE `{cv_s_mae}` / `{cv_t_mae}` · SU `{cv_win}` (`{n_train:,}` games)</sub>"
    )
    lines.append("")

    # 3. 3-Line Today's Top Edges Spotlight
    lines.append("## 🎯 Today's Top Edges")
    lines.extend(_build_top_edges_spotlight(active_df))
    lines.append("")

    # 4. Vertical 2-Column Action Board (Chronological CT, zero horizontal scroll)
    lines.append("## ⚡ Today's Action Board")
    lines.append(
        f"<sub>**Chronological CT:** {len(active_df)} Active ({len(spread_plays_df)} Spread · "
        f"{len(total_plays_df)} Total · {len(ml_plays_df)} ML) · {len(pass_df)} Pass</sub>"
    )
    lines.append("")
    if active_df.empty:
        lines.append(
            "_No games meet the active Spread (>=3.5 pts), Total (>=4.5 pts), or +EV ML (>=6.0%, >=48% prob, >=-300) thresholds._"
        )
    else:
        lines.append("| Matchup (CT) | Active Plays & Model |")
        lines.append("| :--- | :--- |")
        for row in active_df.to_dict(orient="records"):
            lines.append(
                f"| {_format_matchup_cell(row)} | {_format_vertical_active_plays(row)} |"
            )
    lines.append("")

    # 4B. Option A Compact 2-Column Category Drawers
    lines.append("<details>")
    lines.append(f"<summary>🎯 Spread Plays Only ({len(spread_plays_df)} plays · By Edge)</summary>")
    lines.append("")
    if spread_plays_df.empty:
        lines.append("_No active Spread plays on today's slate._")
    else:
        lines.append("| Matchup (CT) | Spread Play & Edge |")
        lines.append("| :--- | :--- |")
        for row in spread_plays_df.to_dict(orient="records"):
            side = str(row["spread_pick_side"])
            team = str(row["spread_pick_team"])
            line = _fmt_spread(row["spread_pick_line"])
            juice = _fmt_odds(row["spread_pick_juice"]) or str(config.DEFAULT_JUICE)
            edge = float(row["spread_edge_pts"])
            proj_sp = float(row["proj_spread"])
            team_mod = _fmt_spread(proj_sp if side == "HOME" else -proj_sp)
            star = "⭐ " if bool(row.get("is_sweet_spot", False)) else ""
            lines.append(
                f"| {_format_matchup_cell(row)} | {star}**{team} {line}** ({juice})<br><sub>Mod {team_mod} vs {line} · **+{edge:.1f} pt**</sub> |"
            )
    lines.append("")
    lines.append("</details>")
    lines.append("")

    lines.append("<details>")
    lines.append(f"<summary>🔥❄️ Total Plays Only ({len(total_plays_df)} plays · By Edge)</summary>")
    lines.append("")
    if total_plays_df.empty:
        lines.append("_No active Total plays on today's slate._")
    else:
        lines.append("| Matchup (CT) | Total Play & Edge |")
        lines.append("| :--- | :--- |")
        for row in total_plays_df.to_dict(orient="records"):
            side = str(row["total_pick_side"])
            line = float(row["total_pick_line"])
            juice = _fmt_odds(row["total_pick_juice"]) or str(config.DEFAULT_JUICE)
            edge = float(row["total_edge_pts"])
            proj_tot = float(row["proj_total_pts"])
            icon = "🔥 " if side == "OVER" else "❄️ "
            lines.append(
                f"| {_format_matchup_cell(row)} | {icon}**{side} {line:.1f}** ({juice})<br><sub>Mod {proj_tot:.1f} vs {line:.1f} · **+{edge:.1f} pt**</sub> |"
            )
    lines.append("")
    lines.append("</details>")
    lines.append("")

    lines.append("<details>")
    lines.append(f"<summary>💰 +EV Moneyline Plays Only ({len(ml_plays_df)} plays · By EV)</summary>")
    lines.append("")
    if ml_plays_df.empty:
        lines.append("_No active +EV Moneyline plays on today's slate._")
    else:
        lines.append("| Matchup (CT) | ML Play & Edge |")
        lines.append("| :--- | :--- |")
        for row in ml_plays_df.to_dict(orient="records"):
            ml_team = str(row["ml_pick_team"])
            ml_odds = _fmt_odds(row["ml_pick_odds"])
            prob = float(row.get("ml_model_prob") or 50.0)
            edge_pct = float(row["ml_edge_pct"])
            lines.append(
                f"| {_format_matchup_cell(row)} | 💰 **{ml_team} {ml_odds}**<br><sub>{prob:.1f}% win · **+{edge_pct:.1f}% EV**</sub> |"
            )
    lines.append("")
    lines.append("</details>")
    lines.append("")

    # 5. Previous Slate Results (Compact 2-column vertical cards)
    prev_date, prev_df = get_previous_slate_results(log_df, slate_date_et)
    lines.append("## 📋 Previous Slate Results")
    if prev_date is None or prev_df.empty:
        lines.append("_Awaiting first completed forward-logged slate for automated grading._")
    else:
        lines.append(f"<sub>**Graded Date (ET):** `{prev_date}`</sub>")
        lines.append("")
        lines.append("| Matchup & Score | Graded Plays |")
        lines.append("| :--- | :--- |")
        for row in prev_df.to_dict(orient="records"):
            matchup = f"**{row['away_team_name']}** {'vs' if row.get('is_neutral') else '@'} **{row['home_team_name']}**"
            score = (
                f"Final {int(row['actual_away_pts'])}-{int(row['actual_home_pts'])}"
                if pd.notna(row.get("actual_home_pts")) and pd.notna(row.get("actual_away_pts"))
                else "Pending"
            )
            badges: list[str] = []
            sb = _format_prev_result_badge(row.get("spread_result"), row.get("spread_units"))
            if sb:
                badges.append(f"{row['spread_pick_team']} {_fmt_spread(row['spread_pick_line'])} {sb}")
            tb = _format_prev_result_badge(row.get("total_result"), row.get("total_units"))
            if tb:
                badges.append(f"{row['total_pick_side']} {float(row['total_pick_line']):.1f} {tb}")
            mb = _format_prev_result_badge(row.get("ml_result"), row.get("ml_units"))
            if mb:
                badges.append(f"{row['ml_pick_team']} {_fmt_odds(row['ml_pick_odds'])} {mb}")
            play_txt = "<br>".join(badges) if badges else "Pass"
            lines.append(f"| {matchup}<br><sub>{score}</sub> | {play_txt} |")
    lines.append("")

    # 6. Collapsible Bottom Drawers (Compact 3-column mobile fit)
    lines.append("<details>")
    lines.append(f"<summary>Remaining Pass / Off-Board Games ({len(pass_df)} games)</summary>")
    lines.append("")
    if pass_df.empty:
        lines.append("_No remaining Pass or Off-Board games on today's slate._")
    else:
        pass_sorted = pass_df.sort_values(["tipoff_utc", "game_id"])
        lines.append("| Matchup (CT) | Spread | Total / ML |")
        lines.append("| :--- | :---: | :---: |")
        for row in pass_sorted.to_dict(orient="records"):
            b_tot = f"{float(row['book_total']):.1f}" if pd.notna(row.get("book_total")) else "—"
            p_tot = f"{float(row['proj_total_pts']):.1f}"
            a_ml = _fmt_odds(row.get("away_ml")) or "—"
            h_ml = _fmt_odds(row.get("home_ml")) or "—"
            lines.append(
                f"| {_format_matchup_cell(row)} "
                f"| Mod {_fmt_spread(row.get('proj_spread'))}<br><sub>Bk {_fmt_spread(row.get('book_spread'))}</sub> "
                f"| Mod {p_tot} / Bk {b_tot}<br><sub>{a_ml} / {h_ml}</sub> |"
            )
    lines.append("")
    lines.append("</details>")
    lines.append("")

    inj_count = int(len(inj_df)) if inj_df is not None and not inj_df.empty else 0
    lines.append("<details>")
    lines.append(f"<summary>Injury Report & Ghost-Player Filter ({inj_count} listed)</summary>")
    lines.append("")
    if inj_df is None or inj_df.empty:
        lines.append("_No active Out/Doubtful injury reports affecting today's D-I slate._")
    else:
        lines.append("| Team / Player | Status | 14d & Impact |")
        lines.append("| :--- | :---: | :---: |")
        for r in inj_df.sort_values(["is_ghost", "impact_pts"], ascending=[True, False]).to_dict(
            orient="records"
        ):
            t_id = str(r["team_id"])
            t_name = team_name_map.get(t_id, t_id)
            tag = (
                "Ghost (0m/14d · 0.0)"
                if r.get("is_ghost")
                else f"-{float(r.get('impact_pts') or 0.0):.2f} pts"
            )
            stats_14d = f"{float(r.get('mpg_14d') or 0.0):.1f}m / {float(r.get('ppg_14d') or 0.0):.1f}p"
            lines.append(
                f"| **{t_name}**<br><sub>{r.get('athlete_name', 'Player')}</sub> "
                f"| {r.get('status_clean', '')} "
                f"| {tag}<br><sub>{stats_14d}</sub> |"
            )
    lines.append("")
    lines.append("</details>")
    lines.append("")

    lines.append("<details>")
    lines.append(f"<summary>Full Math, Model Projections & Book Odds ({total_games} games)</summary>")
    lines.append("")
    if pred_df.empty:
        lines.append("_No D-I games scheduled today._")
    else:
        all_sorted = pred_df.sort_values(["tipoff_utc", "game_id"])
        lines.append("| Matchup (CT) | Spread (Mod/Bk) | Total & Win% |")
        lines.append("| :--- | :---: | :---: |")
        for row in all_sorted.to_dict(orient="records"):
            b_tot = f"{float(row['book_total']):.1f}" if pd.notna(row.get("book_total")) else "—"
            a_ml = _fmt_odds(row.get("away_ml")) or "—"
            h_ml = _fmt_odds(row.get("home_ml")) or "—"
            h_wp = float(row.get("home_win_prob") or 50.0)
            lines.append(
                f"| {_format_matchup_cell(row)} "
                f"| Mod {_fmt_spread(row.get('proj_spread'))}<br><sub>Bk {_fmt_spread(row.get('book_spread'))}</sub> "
                f"| Mod {float(row['proj_total_pts']):.1f} / Bk {b_tot}<br><sub>Home {h_wp:.0f}% · {a_ml}/{h_ml}</sub> |"
            )
    lines.append("")
    lines.append("</details>")

    markdown_text = "\n".join(lines).strip() + "\n"
    config.SIGNALS_REPORT_FILE.write_text(markdown_text, encoding="utf-8")
    config.README_FILE.write_text(markdown_text, encoding="utf-8")
    logger.info(
        "Synced dashboard to %s and %s (%d active plays, %d pass/off-board).",
        config.README_FILE,
        config.SIGNALS_REPORT_FILE,
        len(active_df),
        len(pass_df),
    )
    return markdown_text
