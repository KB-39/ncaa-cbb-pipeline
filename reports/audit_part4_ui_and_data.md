# Audit Part 4 — Dashboard UI, CV Metadata & Graded CSV
Generated: Dec 11, 2026 4:17 PM CST

### File: `signals.py`
```python
"""Zero-clutter vertical mobile cockpit renderer with Cover %, Legend & Cover Margins."""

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


def _format_graded_badge(
    res: Any,
    units: Any,
    margin: Any = None,
    clv: Any = None,
    is_ml: bool = False,
) -> str:
    """Format outcome badge with exact cover margin (bad beat vs easy cover)."""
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
                f" Won by {int(abs(m_val))}"
                if m_val > 0
                else (f" Lost by {int(abs(m_val))}" if m_val < 0 else " Tied")
            )
        else:
            margin_str = f" {m_val:+.1f} pt"

    clv_str = ""
    if clv is not None and not pd.isna(clv):
        c_val = float(clv)
        c_suf = "%" if is_ml else "p"
        clv_str = f" · CLV {c_val:+.2f}{c_suf}"

    return f"{icon}{margin_str} ({u:+.2f}u{clv_str})"


def _format_vertical_active_plays(
    row: dict[str, Any],
    graded_info: dict[str, Any] | None = None,
) -> str:
    """Stack active Spread, Total, and +EV ML picks vertically with Cover % & Edge %."""
    parts: list[str] = []

    def _grade_tag(res_key: str, u_key: str, m_key: str, clv_key: str, is_ml: bool = False) -> str:
        if not graded_info or not graded_info.get("graded"):
            return ""
        return " " + _format_graded_badge(
            graded_info.get(res_key),
            graded_info.get(u_key),
            margin=graded_info.get(m_key),
            clv=graded_info.get(clv_key),
            is_ml=is_ml,
        )

    s_side = str(row.get("spread_pick_side") or "PASS")
    if s_side != "PASS":
        team = str(row.get("spread_pick_team") or "")
        line = _fmt_spread(row.get("spread_pick_line"))
        juice = _fmt_odds(row.get("spread_pick_juice")) or str(config.DEFAULT_JUICE)
        edge = float(row.get("spread_edge_pts") or 0.0)
        proj_sp = float(row.get("proj_spread") or 0.0)
        team_mod = _fmt_spread(proj_sp if s_side == "HOME" else -proj_sp)
        star = "⭐ " if bool(row.get("is_sweet_spot", False)) else "🎯 "
        gtag = _grade_tag("spread_result", "spread_units", "spread_cover_margin", "spread_clv", is_ml=False)

        cov_p = row.get("spread_cover_prob")
        edge_pct = row.get("spread_edge_pct")
        pct_tag = ""
        if pd.notna(cov_p) and pd.notna(edge_pct) and float(cov_p) > 0.0:
            pct_tag = f" · {float(cov_p):.0f}% cov ({float(edge_pct):+.1f}% Edge)"

        parts.append(
            f"{star}**{team} {line}** ({juice}){gtag}<br><sub>Mod {team_mod} · +{edge:.1f} pt{pct_tag}</sub>"
        )

    t_side = str(row.get("total_pick_side") or "PASS")
    if t_side != "PASS":
        line = float(row.get("total_pick_line") or 0.0)
        juice = _fmt_odds(row.get("total_pick_juice")) or str(config.DEFAULT_JUICE)
        edge = float(row.get("total_edge_pts") or 0.0)
        proj_tot = float(row.get("proj_total_pts") or 0.0)
        icon = "🔥 " if t_side == "OVER" else "❄️ "
        gtag = _grade_tag("total_result", "total_units", "total_cover_margin", "total_clv", is_ml=False)

        cov_p = row.get("total_cover_prob")
        edge_pct = row.get("total_edge_pct")
        pct_tag = ""
        if pd.notna(cov_p) and pd.notna(edge_pct) and float(cov_p) > 0.0:
            pct_tag = f" · {float(cov_p):.0f}% cov ({float(edge_pct):+.1f}% Edge)"

        parts.append(
            f"{icon}**{t_side} {line:.1f}** ({juice}){gtag}<br><sub>Mod {proj_tot:.1f} · +{edge:.1f} pt{pct_tag}</sub>"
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
        gtag = _grade_tag("ml_result", "ml_units", "ml_win_margin", "ml_clv", is_ml=True)
        parts.append(
            f"💰 **{ml_team} {ml_odds}** (+EV){gtag}<br><sub>{ml_prob:.0f}% blended · +{ml_edge:.1f}% Edge</sub>"
        )

    return "<br>".join(parts) if parts else "Pass"


def _build_top_edges_spotlight(upcoming_active_df: pd.DataFrame) -> list[str]:
    """Return up to 3 crisp single-line spotlight edges with unified Edge %."""
    if upcoming_active_df.empty:
        return ["- No unstarted qualifying edges remaining today."]

    candidates: list[tuple[float, str, str]] = []
    for row in upcoming_active_df.to_dict(orient="records"):
        gid = str(row["game_id"])
        matchup = f"{row['away_team_name']} {'vs' if row['is_neutral'] else '@'} {row['home_team_name']}"
        tip = str(row.get("tipoff_ct") or "TBD")

        s_side = str(row.get("spread_pick_side") or "PASS")
        if s_side != "PASS":
            edge = float(row["spread_edge_pts"])
            sweet = "⭐ Sweet Spot" if bool(row.get("is_sweet_spot")) else "Spread"
            juice = _fmt_odds(row.get("spread_pick_juice")) or str(config.DEFAULT_JUICE)
            line = _fmt_spread(row.get("spread_pick_line"))
            proj_sp = float(row["proj_spread"])
            team_model_line = proj_sp if s_side == "HOME" else -proj_sp
            pct_s = f" ({float(row['spread_edge_pct']):+.1f}% Edge)" if pd.notna(row.get("spread_edge_pct")) else ""
            txt = (
                f"- **{sweet}:** **{row['spread_pick_team']} {line}** ({juice}) · *{matchup}* ({tip}) "
                f"— Mod `{_fmt_spread(team_model_line)}` vs `{line}` (**+{edge:.1f} pt**{pct_s})"
            )
            candidates.append((edge + (1.5 if bool(row.get("is_sweet_spot")) else 0.0), gid, txt))

        t_side = str(row.get("total_pick_side") or "PASS")
        if t_side != "PASS":
            edge = float(row["total_edge_pts"])
            icon = "🔥" if t_side == "OVER" else "❄️"
            juice = _fmt_odds(row.get("total_pick_juice")) or str(config.DEFAULT_JUICE)
            pct_s = f" ({float(row['total_edge_pct']):+.1f}% Edge)" if pd.notna(row.get("total_edge_pct")) else ""
            txt = (
                f"- **{icon} Total:** **{t_side} {float(row['total_pick_line']):.1f}** ({juice}) · *{matchup}* ({tip}) "
                f"— Mod `{float(row['proj_total_pts']):.1f}` vs `{float(row['book_total']):.1f}` (**+{edge:.1f} pt**{pct_s})"
            )
            candidates.append((edge * 0.85, gid, txt))

        if row.get("ml_pick_side") != "PASS":
            edge_pct = float(row["ml_edge_pct"])
            ml_odds = _fmt_odds(row.get("ml_pick_odds"))
            prob = float(row.get("ml_model_prob") or 50.0)
            txt = (
                f"- **💰 +EV ML:** **{row['ml_pick_team']} {ml_odds}** · *{matchup}* ({tip}) "
                f"— Blended **{prob:.1f}%** (**+{edge_pct:.1f}% Edge**)"
            )
            candidates.append((edge_pct * 0.65, gid, txt))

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


def _summarize_prev_day(prev_df: pd.DataFrame) -> str:
    if prev_df.empty:
        return "0-0 · +0.00u"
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
    rec = f"{wins}-{losses}-{pushes}" if pushes else f"{wins}-{losses}"
    return f"{rec} · {net_u:+.2f}u"


def render_dashboard(
    pred_df: pd.DataFrame,
    log_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    slate_date_et: str,
    pipeline_alert: str | None = None,
) -> str:
    """Build zero-clutter mobile cockpit synced to README.md and reports/cbb_signals.md."""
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
        upcoming_pass_df = (
            pred_df[is_pre & (~is_active)]
            .sort_values(["tipoff_utc", "game_id"])
            .copy()
        )
    else:
        upcoming_active_df = pd.DataFrame()
        live_finished_df = pd.DataFrame()
        upcoming_pass_df = pd.DataFrame()

    n_sp = int((upcoming_active_df["spread_pick_side"] != "PASS").sum()) if not upcoming_active_df.empty else 0
    n_tot = int((upcoming_active_df["total_pick_side"] != "PASS").sum()) if not upcoming_active_df.empty else 0
    n_ml = int((upcoming_active_df["ml_pick_side"] != "PASS").sum()) if not upcoming_active_df.empty else 0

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
    status_tag = f"⚠️ **Alert:** {pipeline_alert}" if pipeline_alert else "🟢 **Live**"
    lines.append(
        f"{status_tag} · `{slate_date_et}` (ET) · {now_ct}<br>"
        f"<sub>**Slate:** {total_games} games · **{len(upcoming_active_df)} Upcoming Plays** · {len(live_finished_df)} Live/Final</sub>"
    )
    lines.append("")

    # 2. Compact Live Performance, P&L & Real CLV Table
    lines.append("## 📊 Live Performance & P&L")
    lines.append("")
    lines.append("| Bucket | W-L-P | Net (ROI) | Avg CLV |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for label, key in (
        ("⭐ Sweet Spot", "sweet_spot"),
        ("All Spreads", "all_spreads"),
        ("Totals", "totals"),
        ("💰 +EV MLs", "moneylines"),
    ):
        b = perf[key]
        rec_str = f"{b['record']} ({b['win_pct']})" if b["win_pct"] != "—" else b["record"]
        net_str = f"{b['units']} ({b['roi']})" if b["roi"] != "—" else b["units"]
        lines.append(f"| {label} | {rec_str} | {net_str} | {b.get('avg_clv', '—')} |")
    lines.append("")

    live_s_mae = f"{perf['live_spread_mae']:.2f}" if perf["live_spread_mae"] is not None else "—"
    live_t_mae = f"{perf['live_total_mae']:.2f}" if perf["live_total_mae"] is not None else "—"
    cv_s_mae = f"{cv['spread_mae']:.2f}" if "spread_mae" in cv else "—"
    cv_t_mae = f"{cv['total_mae']:.2f}" if "total_mae" in cv else "—"
    cv_win = f"{cv['winner_acc'] * 100.0:.1f}%" if "winner_acc" in cv else "—"
    n_train = meta.get("n_train_games", 0)
    lines.append(
        f"<sub>**Calibration ({meta.get('model_version', config.MODEL_VERSION)}):** Live MAE `{live_s_mae}` / `{live_t_mae}` "
        f"({perf['n_graded_games']}g) · OOS MAE `{cv_s_mae}` / `{cv_t_mae}` · SU `{cv_win}` (`{n_train:,}` games)</sub>"
    )
    lines.append("")

    # 2B. System Glossary & Icon Legend Drawer
    lines.append("<details>")
    lines.append("<summary>📖 System Glossary & Icon Legend</summary>")
    lines.append("")
    lines.append("| Icon / Term | Definition & Qualification Rule |")
    lines.append("| :--- | :--- |")
    lines.append("| ⭐ **Sweet Spot** | Spread edge 3.2–6.5 pts on book lines ≤ 14.0 with ≥ +1.5% juice-adjusted edge. |")
    lines.append("| 🎯 **Value Spread** | Standard spread edge ≥ 3.2 pts (0.30 × heteroscedastic σ) & ≥ +1.5% edge. |")
    lines.append("| 🔥 **OVER** / ❄️ **UNDER** | Dedicated totals edge ≥ 5.0 pts (0.30 × heteroscedastic σ) & ≥ +1.5% edge. |")
    lines.append("| 💰 **+EV ML** | +EV Moneyline with ≥ 50.0% blended win prob, odds ≥ -165, and ≥ +4.5% edge (de-correlated). |")
    lines.append("| **Cover %** | Market-blended probability of covering the current sportsbook line. |")
    lines.append("| **Edge %** | Percentage advantage above the book's break-even implied probability (e.g. 52.4% at -110). |")
    lines.append("| **Avg CLV** | Closing Line Value: line movement in our favor between locked trigger line and pre-tip closing line. |")
    lines.append("| **Cover Margin** | Actual point margin by which a bet covered (+) or missed (-) the locked line. |")
    lines.append("| **Mod vs Bk** | Model Projected Margin or Total vs. Sportsbook line. |")
    lines.append("| **Proj Score** | Projected 40-minute score (Away - Home). |")
    lines.append("| **Recent DNP** | Key rotation player (≥20m / ≥8p) who sat out the team's last non-blowout-win game. |")
    lines.append("")
    lines.append("</details>")
    lines.append("")

    # 3. Top 3 Upcoming Plays
    lines.append("## 🎯 Top Upcoming Edges")
    lines.extend(_build_top_edges_spotlight(upcoming_active_df))
    lines.append("")

    # 4. Upcoming Action Board (pre-game only — zero clutter)
    lines.append("## ⚡ Upcoming Action Board")
    lines.append(
        f"<sub>**Unstarted Plays Only (Chronological CT):** {len(upcoming_active_df)} Games "
        f"({n_sp} Spread · {n_tot} Total · {n_ml} +EV ML)</sub>"
    )
    lines.append("")
    if upcoming_active_df.empty:
        lines.append("_No unstarted qualifying plays remaining right now. Check Live & Finished drawer below._")
    else:
        lines.append("| Matchup (CT) | Active Plays & Model |")
        lines.append("| :--- | :--- |")
        for row in upcoming_active_df.to_dict(orient="records"):
            lines.append(
                f"| {_format_matchup_cell(row)} | {_format_vertical_active_plays(row)} |"
            )
    lines.append("")

    # 5. Clean Collapsible Drawers
    n_lf_active = int((live_finished_df["has_active_pick"] == True).sum()) if not live_finished_df.empty else 0  # noqa: E712
    lines.append("<details>")
    lines.append(
        f"<summary>🔴 Live & Finished Today ({len(live_finished_df)} games · {n_lf_active} active)</summary>"
    )
    lines.append("")
    if live_finished_df.empty:
        lines.append("_No games have tipped off yet today._")
    else:
        lines.append("| Matchup & Score | Plays / Status |")
        lines.append("| :--- | :--- |")
        for row in live_finished_df.to_dict(orient="records"):
            gid = str(row["game_id"])
            g_info = log_by_gid.get(gid)
            if bool(row.get("has_active_pick", False)):
                status_cell = _format_vertical_active_plays(row, graded_info=g_info)
            else:
                b_sp = _fmt_spread(row.get("book_spread"))
                p_sp = _fmt_spread(row.get("proj_spread"))
                b_tot = f"{float(row['book_total']):.1f}" if pd.notna(row.get("book_total")) else "—"
                status_cell = f"Pass<br><sub>Sp {p_sp}/{b_sp} · Tot {float(row['proj_total_pts']):.1f}/{b_tot}</sub>"
            lines.append(f"| {_format_matchup_cell(row)} | {status_cell} |")
    lines.append("")
    lines.append("</details>")
    lines.append("")

    prev_date, prev_df = get_previous_slate_results(log_df, slate_date_et)
    lines.append("<details>")
    if prev_date is None or prev_df.empty:
        lines.append("<summary>📋 Yesterday's Graded Slate (Pending)</summary>")
        lines.append("")
        lines.append("_Awaiting first completed prior-day slate for automated grading._")
    else:
        prev_summary = _summarize_prev_day(prev_df)
        lines.append(f"<summary>📋 Yesterday's Graded Slate ({prev_date} · {prev_summary})</summary>")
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
            sb = _format_graded_badge(
                row.get("spread_result"),
                row.get("spread_units"),
                margin=row.get("spread_cover_margin"),
                clv=row.get("spread_clv"),
                is_ml=False,
            )
            if sb:
                badges.append(f"{row['spread_pick_team']} {_fmt_spread(row['spread_pick_line'])} {sb}")
            tb = _format_graded_badge(
                row.get("total_result"),
                row.get("total_units"),
                margin=row.get("total_cover_margin"),
                clv=row.get("total_clv"),
                is_ml=False,
            )
            if tb:
                badges.append(f"{row['total_pick_side']} {float(row['total_pick_line']):.1f} {tb}")
            mb = _format_graded_badge(
                row.get("ml_result"),
                row.get("ml_units"),
                margin=row.get("ml_win_margin"),
                clv=row.get("ml_clv"),
                is_ml=True,
            )
            if mb:
                badges.append(f"{row['ml_pick_team']} {_fmt_odds(row['ml_pick_odds'])} {mb}")
            play_txt = "<br>".join(badges) if badges else "Pass"
            lines.append(f"| {matchup}<br><sub>{score}</sub> | {play_txt} |")
    lines.append("")
    lines.append("</details>")
    lines.append("")

    inj_count = int(len(inj_df)) if inj_df is not None and not inj_df.empty else 0
    lines.append("<details>")
    lines.append(f"<summary>🏥 Injury Report & Ghost Filter ({inj_count} listed)</summary>")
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
                "Ghost / Cleared (0.0)"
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
    lines.append(f"<summary>📐 Upcoming Pass & Full Math ({len(upcoming_pass_df)} pass · {total_games} total)</summary>")
    lines.append("")
    if upcoming_pass_df.empty:
        lines.append("_No remaining upcoming Pass / Off-Board games today._")
    else:
        lines.append("| Matchup (CT) | Spread (Mod/Bk) | Total & ML |")
        lines.append("| :--- | :---: | :---: |")
        for row in upcoming_pass_df.to_dict(orient="records"):
            b_tot = f"{float(row['book_total']):.1f}" if pd.notna(row.get("book_total")) else "—"
            a_ml = _fmt_odds(row.get("away_ml")) or "—"
            h_ml = _fmt_odds(row.get("home_ml")) or "—"
            h_wp = float(row.get("home_win_prob") or 50.0)
            fnote = f" · {row['filter_note']}" if row.get("filter_note") else ""
            lines.append(
                f"| {_format_matchup_cell(row)} "
                f"| Mod {_fmt_spread(row.get('proj_spread'))}<br><sub>Bk {_fmt_spread(row.get('book_spread'))}{fnote}</sub> "
                f"| Mod {float(row['proj_total_pts']):.1f} / Bk {b_tot}<br><sub>Home {h_wp:.0f}% · {a_ml}/{h_ml}</sub> |"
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
  "schema_rev": 3,
  "model_version": "4.0-production",
  "n_train_games": 11320,
  "latest_game_date": "2026-12-11",
  "trained_at_ct": "Dec 11, 2026 4:07 PM CST",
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
  "spread_resid_mean": -0.2314,
  "spread_resid_mean_home": -0.2314,
  "spread_resid_mean_neutral": 0.0,
  "spread_resid_mean_global": -0.2461,
  "spread_resid_std": 11.8304,
  "spread_rmse_raw": 11.8295,
  "spread_sigma": 11.8304,
  "spread_sigma_model": {
    "intercept": 11.01601,
    "coef": [
      1.31474,
      0.76651,
      0.56863,
      0.45263
    ],
    "lo": 9.0,
    "hi": 15.5
  },
  "total_resid_mean": 0.5599,
  "total_resid_std": 17.0325,
  "total_rmse_raw": 17.0312,
  "total_sigma": 17.0325,
  "total_sigma_model": {
    "intercept": 17.16785,
    "coef": [
      -0.12813,
      0.77405,
      0.22667,
      -0.36058
    ],
    "lo": 12.0,
    "hi": 20.5
  },
  "cv_metrics": {
    "n_oos_games": 6209,
    "val_start_date": "2025-11-13",
    "val_end_date": "2026-12-11",
    "spread_mae": 9.33,
    "ridge_only_spread_mae": 9.33,
    "nested_spread_mae": 9.33,
    "total_mae": 13.49,
    "ridge_only_total_mae": 13.48,
    "nested_total_mae": 13.48,
    "winner_acc": 0.7095,
    "log_loss": 0.5403,
    "brier_score": 0.1843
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
      "ridge_spread_mae": 9.98,
      "nested_spread_mae": 9.98,
      "ridge_total_mae": 13.41,
      "nested_total_mae": 13.41
    },
    {
      "fold": 2,
      "regime": "S2026 Early",
      "start_date": "2025-12-17",
      "end_date": "2026-01-22",
      "n_train": 6273,
      "n_val": 1492,
      "inner_w_m": 0.55,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 9.14,
      "nested_spread_mae": 9.14,
      "ridge_total_mae": 13.86,
      "nested_total_mae": 13.86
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
      "ridge_spread_mae": 8.61,
      "nested_spread_mae": 8.61,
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
      "ridge_spread_mae": 8.97,
      "nested_spread_mae": 8.97,
      "ridge_total_mae": 13.22,
      "nested_total_mae": 13.22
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
      "ridge_spread_mae": 9.95,
      "nested_spread_mae": 9.95,
      "ridge_total_mae": 12.03,
      "nested_total_mae": 12.03
    },
    {
      "fold": 7,
      "regime": "S2027 Active",
      "start_date": "2026-11-12",
      "end_date": "2026-12-11",
      "n_train": 10224,
      "n_val": 1096,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 9.98,
      "nested_spread_mae": 9.98,
      "ridge_total_mae": 13.29,
      "nested_total_mae": 13.29
    }
  ],
  "ridge_alpha_grid": {
    "min_alpha": 3.1622776601683795,
    "max_alpha": 31622.776601683792,
    "n_grid": 45,
    "sample_alphas": [
      3.1623,
      16.8761,
      90.0628,
      480.6381,
      2565.0209,
      13688.7451
    ],
    "margin": 3.1623,
    "total": 38.986
  }
}
```

## Forward Projections & Graded Logs (`data/historical_projections.csv`)
Total logged rows: 271 (showing latest 60)
```csv
game_date,model_version,game_state,away_team_name,home_team_name,proj_home_margin,proj_total_pts,book_spread,book_total,odds_provider,lines_captured,spread_pick_side,spread_pick_line,spread_edge_pts,spread_cover_prob,spread_edge_pct,is_sweet_spot,total_pick_side,total_pick_line,total_edge_pts,total_cover_prob,total_edge_pct,ml_pick_side,ml_pick_odds,ml_edge_pct,ml_model_prob,actual_away_pts,actual_home_pts,spread_result,spread_units,spread_cover_margin,total_result,total_units,total_cover_margin,ml_result,ml_units,ml_win_margin,spread_clv,total_clv,ml_clv,graded
2026-12-09,3.4-verified,post,Michigan,Rutgers,4.77,163.68,5.5,163.5,DraftKings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,73.0,83.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,Purdue FW,Xavier,24.39,155.24,-28.5,154.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,55.0,95.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,W Michigan,UMass,0.68,139.6,-2.5,144.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,74.0,77.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,E Michigan,Toledo,3.45,142.48,-2.5,146.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,67.0,80.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,Kent State,C Michigan,1.05,151.02,3.5,149.5,Draft Kings,True,HOME,3.5,4.55,55.7,4.7,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,86.0,71.0,LOSS,-1.0,-11.5,,,,,,,1.0,,,True
2026-12-09,3.4-verified,post,American,G Washington,15.86,147.08,-14.5,145.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,67.0,88.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,St Bonaventure,Siena,-2.23,164.59,1.5,163.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,90.0,92.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,Coastal,East Carolina,8.12,149.44,-5.5,146.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,59.0,53.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,Jacksonville,South Florida,21.19,157.99,-17.5,154.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,82.0,85.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,The Citadel,Georgia Tech,11.24,156.27,-14.5,154.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,62.0,71.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,NJIT,New Haven,4.96,135.01,-1.5,131.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,HOME,-110.0,5.31,57.7,63.0,60.0,,,,,,,LOSS,-1.0,-3.0,,,-1.11,True
2026-12-09,3.4-verified,post,James Madison,NC A&T,-0.07,144.67,4.5,147.5,Draft Kings,True,HOME,4.5,4.43,55.5,3.6,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,78.0,65.0,LOSS,-1.0,-8.5,,,,,,,1.0,,,True
2026-12-09,3.4-verified,post,North Dakota,SIUE,-0.04,140.7,-2.5,141.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,62.0,72.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,Kennesaw St,Georgia St,1.33,153.74,1.5,152.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,75.0,73.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,New Hampshire,Marquette,25.88,134.35,-33.5,136.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,45.0,96.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,Campbell,Davidson,13.78,141.48,-11.5,143.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,70.0,80.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,UT Arlington,SF Austin,8.12,154.74,-7.5,150.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,79.0,90.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,UT Martin,North Alabama,-4.85,150.31,5.5,144.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,OVER,144.5,5.81,55.5,3.5,PASS,,0.0,,83.0,67.0,,,,WIN,0.9259,5.5,,,,,0.0,,True
2026-12-09,3.4-verified,post,Queens,Baylor,21.08,158.39,-23.5,166.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,UNDER,166.5,8.11,58.4,5.4,PASS,,0.0,,60.0,85.0,,,,WIN,0.885,21.5,,,,,0.0,,True
2026-12-09,3.4-verified,post,SE Missouri,S Illinois,14.11,158.63,-10.5,155.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,55.0,77.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,AR-Pine Bluff,Murray St,46.92,159.54,-46.5,162.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,67.0,103.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,Robert Morris,Duquesne,-14.19,132.99,9.5,132.5,Draft Kings,True,AWAY,-9.5,4.69,57.4,3.9,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,43.0,66.0,WIN,0.8696,13.5,,,,,,,0.0,,,True
2026-12-09,3.4-verified,post,Michigan St,Maryland,-3.48,146.8,3.5,143.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,76.0,66.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,Northeastern,Boston College,15.1,144.08,-14.5,141.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,58.0,80.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,CSU Northridge,Fresno St,2.78,164.25,-2.5,165.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,75.0,89.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,CA Baptist,Utah,10.43,136.48,-13.5,136.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,80.0,77.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,Incarnate Word,Gonzaga,30.98,149.3,-35.5,150.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,55.0,88.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,Prairie View,Pepperdine,12.15,143.4,-18.5,144.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,68.0,75.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,LMU,Nevada,14.64,147.74,-13.5,149.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,68.0,78.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,New Mexico St,Saint Mary's,20.58,149.55,-17.5,145.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,73.0,77.0,,,,,,,,,,,,,True
2026-12-09,3.4-verified,post,Utah State,BYU,-1.02,164.24,-5.5,163.5,Draft Kings,True,AWAY,5.5,6.52,60.1,5.9,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,95.0,82.0,WIN,0.8475,18.5,,,,,,,0.0,,,True
2026-12-10,3.4-verified,post,Lamar,Portland,-6.93,157.81,1.5,161.5,DraftKings,True,AWAY,-1.5,5.43,58.4,9.8,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,79.0,88.0,LOSS,-1.0,-10.5,,,,,,,0.0,,,True
2026-12-10,3.4-verified,post,Iowa State,Iowa,2.54,136.34,1.5,133.5,Draft Kings,True,HOME,1.5,4.04,55.1,3.0,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,73.0,61.0,LOSS,-1.0,-10.5,,,,,,,0.0,,,True
2026-12-10,3.4-verified,post,Bryant,Fordham,14.17,142.96,-13.5,139.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,60.0,77.0,,,,,,,,,,,,,True
2026-12-10,3.4-verified,post,William & Mary,Delaware,0.62,153.16,1.5,155.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,69.0,84.0,,,,,,,,,,,,,True
2026-12-10,3.4-verified,post,MD Eastern,Virginia Tech,29.94,136.82,-33.5,132.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,51.0,83.0,,,,,,,,,,,,,True
2026-12-10,3.4-verified,post,Vermont,Merrimack,3.88,130.06,-4.5,126.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,84.0,74.0,,,,,,,,,,,,,True
2026-12-10,3.4-verified,post,Mount St Marys,Coppin St,3.79,137.8,1.5,135.5,Draft Kings,True,HOME,1.5,5.29,56.9,1.7,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,60.0,63.0,WIN,0.813,4.5,,,,,,,0.0,,,True
2026-12-10,3.4-verified,post,Long Beach St,Illinois St,9.45,141.87,-13.5,139.5,Draft Kings,True,AWAY,13.5,4.05,56.5,5.5,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,54.0,78.0,LOSS,-1.0,-10.5,,,,,,,1.0,,,True
2026-12-10,3.4-verified,post,Southern Miss,McNeese,10.89,154.87,-12.5,150.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,68.0,83.0,,,,,,,,,,,,,True
2026-12-10,3.4-verified,post,Air Force,Austin Peay,6.3,164.5,-7.5,168.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,68.0,76.0,,,,,,,,,,,,,True
2026-12-10,3.4-verified,post,UNC Asheville,St Thomas,8.61,151.42,-10.5,151.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,75.0,82.0,,,,,,,,,,,,,True
2026-12-10,3.4-verified,post,Nicholls,Rice,16.39,149.39,-12.5,147.5,Draft Kings,True,HOME,-12.5,3.89,54.9,3.2,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,59.0,88.0,WIN,0.9346,16.5,,,,,,,1.0,,,True
2026-12-10,3.4-verified,post,Loyola Chicago,Howard,-1.51,145.59,1.5,146.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,71.0,61.0,,,,,,,,,,,,,True
2026-12-10,3.4-verified,post,Fullerton,Idaho St,-0.74,166.38,-1.5,166.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,81.0,51.0,,,,,,,,,,,,,True
2026-12-10,3.4-verified,post,SE Louisiana,California,19.19,144.6,-19.5,143.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,62.0,77.0,,,,,,,,,,,,,True
2026-12-11,3.4-verified,post,Denver,UTSA,-0.82,145.07,-1.5,145.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,81.0,73.0,,,,,,,,,,,,,True
2026-12-11,4.0-production,pre,Tennessee St,W Illinois,-8.25,143.53,11.5,145.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-11,4.0-production,pre,Army,Columbia,15.63,139.42,-10.5,139.5,Draft Kings,True,HOME,-9.5,5.36,57.3,4.7,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-11,4.0-production,pre,UNC Greensboro,NC State,23.02,149.2,-23.5,148.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-11,4.0-production,pre,SC State,N Kentucky,3.26,146.9,-8.5,145.5,Draft Kings,True,AWAY,9.5,5.0,57.4,5.5,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-11,4.0-production,pre,NC Central,Drake,12.84,135.96,-17.5,138.5,Draft Kings,True,AWAY,17.5,4.44,56.6,3.7,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-11,4.0-production,pre,Tennessee,Purdue,-1.36,135.21,2.5,137.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-11,4.0-production,pre,Grand Canyon,Memphis,2.47,162.77,-1.5,160.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-11,4.0-production,pre,Wyoming,Colorado St,-8.58,147.84,1.5,149.5,Draft Kings,True,AWAY,-1.5,6.85,60.0,10.2,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-11,4.0-production,pre,Wichita St,Kansas St,-14.61,157.98,6.5,154.5,Draft Kings,True,AWAY,-7.5,8.1,61.7,8.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-11,4.0-production,pre,Prairie View,San Diego,19.72,138.63,-18.5,136.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-11,4.0-production,pre,Lamar,Oregon St,11.78,163.5,-14.5,167.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-11,4.0-production,pre,Montana St,San Diego St,15.33,148.67,-13.5,146.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-11,4.0-production,pre,Northern Iowa,UC Irvine,14.61,148.99,-11.5,146.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
```
